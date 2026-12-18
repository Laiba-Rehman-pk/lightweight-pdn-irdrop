"""
Upgrade B: ~17M-Parameter Cell-Aware PDNNet (Matches Paper's ~17.1M Scale + Cell-PDN Connectivity)
  1. Parses standard cell placements (COMPONENTS) from all 21 place-DEF archives into
     cell_density_all.npy (10242, 1, 256, 256) float16 (~2-3 min on 16 CPU cores; auto-skips if saved).
  2. Trains ~17M-param Dual-Branch model (c=96 U-Net + 3D-CNN + 64x64 Cell+Rail SparsePDNGridGNN)
     using BS=4 with grad_accum=2 (effective BS=8, fits 16 GB RTX 5080 VRAM in bf16 AMP).
  3. Evaluates on all 3,164 test chips at BOTH 256x256 AND native (H, W) resolution.
Run:
  .\venv\Scripts\python.exe 06_upgradeB_cell_pdnnet_17m.py --seed 0
"""
import argparse
import gzip
import os
import re
import tarfile
import time
import datetime
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import roc_auc_score

# === MATCHES YOUR RTX 5080 PC PATH ===
BASE_DIR = r"U:\Laiba\CircuitNet_Local"
PDEF_DIR = os.path.join(BASE_DIR, "place-DEF")
DECOMP_IR = os.path.join(BASE_DIR, "decompressed", "IR_drop")
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "train_log_upgradeB_17m.txt")

SIZE = 256
NUM_WORKERS = min(16, max(1, (os.cpu_count() or 8) - 4))
EPOCHS = 40
BATCH_SIZE = 4        # Effective BS = 8 with GRAD_ACCUM = 2 (safe for 16 GB VRAM at ~17M params)
GRAD_ACCUM = 2
LR = 8e-4
WD = 1e-4

DIE_RE = re.compile(r"DIEAREA\s*\(\s*(\d+)\s+(\d+)\s*\)\s*\(\s*(\d+)\s+(\d+)\s*\)")
COMP_PT_RE = re.compile(r"\+\s*(?:PLACED|FIXED)\s*\(\s*(\d+)\s+(\d+)\s*\)")


def log(s):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def _parse_cells_archive(args):
    arc_path, idx_map = args
    results = []
    with tarfile.open(arc_path, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            stem = os.path.basename(m.name).removesuffix(".def.gz").removesuffix(".def")
            if stem not in idx_map:
                continue
            x0 = y0 = W_def = H_def = None
            in_comp = False
            grid = np.zeros((SIZE, SIZE), dtype=np.float32)
            with gzip.GzipFile(fileobj=tf.extractfile(m)) as gz:
                for bline in gz:
                    ln = bline.decode("utf-8", errors="ignore")
                    s = ln.strip()
                    if x0 is None and s.startswith("DIEAREA"):
                        dm = DIE_RE.search(s)
                        if dm:
                            x0, y0, x1, y1 = map(int, dm.groups())
                            W_def, H_def = x1 - x0, y1 - y0
                    elif s.startswith("COMPONENTS"):
                        in_comp = True
                    elif in_comp and s == "END COMPONENTS":
                        break
                    elif in_comp and ("PLACED" in ln or "FIXED" in ln):
                        cm = COMP_PT_RE.search(ln)
                        if cm and W_def:
                            cx, cy = int(cm.group(1)), int(cm.group(2))
                            col = int(np.clip((cx - x0) / W_def * (SIZE - 1), 0, SIZE - 1))
                            row = (SIZE - 1) - int(np.clip((cy - y0) / H_def * (SIZE - 1), 0, SIZE - 1))
                            grid[row, col] += 1.0
            mx = grid.max()
            if mx > 0:
                grid /= mx
            results.append((idx_map[stem], grid.astype(np.float16)))
    return os.path.basename(arc_path), results


def build_cell_density(names):
    out_path = os.path.join(PROC_DIR, "cell_density_all.npy")
    if os.path.exists(out_path):
        log("[Skip] cell_density_all.npy already exists.")
        return np.load(out_path)
    idx_map = {n.removesuffix(".npy"): i for i, n in enumerate(names)}
    parcs = sorted(f for f in os.listdir(PDEF_DIR) if f.endswith(".tar.gz"))
    out = np.zeros((len(names), 1, SIZE, SIZE), dtype=np.float16)
    tasks = [(os.path.join(PDEF_DIR, f), idx_map) for f in parcs]
    log(f"Extracting COMPONENTS cell density from {len(parcs)} place-DEF archives ({NUM_WORKERS} cores)...")
    t0 = time.time()
    hits = 0
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        for done_i, (fname, res) in enumerate(ex.map(_parse_cells_archive, tasks), start=1):
            for idx, gr in res:
                out[idx, 0] = gr
            hits += len(res)
            log(f"  [{done_i}/{len(parcs)}] {fname}: +{len(res)} (total {hits}/{len(names)}, {time.time()-t0:.0f}s)")
    np.save(out_path, out)
    log(f"Saved cell_density_all.npy ({hits}/{len(names)})")
    return out


class CellAwareDataset(Dataset):
    def __init__(self, x4, y, pt_mmap, rails, cells, offset=0):
        self.x4, self.y, self.pt, self.rails, self.cells = x4, y, pt_mmap, rails, cells
        self.offset = offset

    def __len__(self):
        return len(self.x4)

    def __getitem__(self, i):
        g = self.offset + i
        x4 = np.array(self.x4[i], dtype=np.float32)
        r_raw = self.rails[g]
        r0 = (r_raw[0] > 0).astype(np.float32)
        r1 = (r_raw[1] > 0).astype(np.float32)
        cd = np.array(self.cells[g, 0], dtype=np.float32)
        pdn_cell = np.stack([r0, r1, cd], axis=0)
        pt = np.array(self.pt[g], dtype=np.float32)
        y = np.array(self.y[i], dtype=np.float32)
        return (
            torch.from_numpy(x4),
            torch.from_numpy(pdn_cell),
            torch.from_numpy(pt),
            torch.from_numpy(y),
        )


def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
    )


class CellRailPDNGNN(nn.Module):
    """64x64 Sparse GNN modeling both M5-M9 rail edges and cell-to-PDN load density."""
    def __init__(self, in_dim=14, hid=96, G=64):
        super().__init__()
        self.G = G
        src, dst = [], []
        for r in range(G):
            for c in range(G):
                u = r * G + c
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < G and 0 <= nc < G:
                        src.append(u); dst.append(nr * G + nc)
        self.register_buffer("src", torch.tensor(src, dtype=torch.long))
        self.register_buffer("dst", torch.tensor(dst, dtype=torch.long))
        self.w1_self = nn.Linear(in_dim, hid)
        self.w1_nbr = nn.Linear(in_dim, hid)
        self.ln1 = nn.LayerNorm(hid)
        self.w2_nbr = nn.Linear(hid, hid)
        self.ln2 = nn.LayerNorm(hid)
        self.proj = nn.Conv2d(hid, 48, 1)

    def _agg(self, h, w_e, deg):
        B, N, Fdim = h.shape
        msg = h[:, self.src, :] * w_e
        out = torch.zeros_like(h)
        idx = self.dst.view(1, -1, 1).expand(B, -1, Fdim)
        out.scatter_add_(1, idx, msg)
        return out / deg

    def forward(self, x7):
        B, G = x7.shape[0], self.G
        N = G * G
        k = 256 // G
        x_avg = F.avg_pool2d(x7, k)
        x_max = F.max_pool2d(x7, k)
        nf = torch.cat([x_avg, x_max], 1).flatten(2).transpose(1, 2)

        rail = x_max[:, 4:6].amax(dim=1).view(B, N)
        cell = x_avg[:, 6].view(B, N)
        w_e = (0.20 + 0.60 * (rail[:, self.src] * rail[:, self.dst]) + 0.20 * cell[:, self.src]).unsqueeze(-1)
        deg = torch.ones((B, N, 1), device=x7.device, dtype=x7.dtype)
        deg.scatter_add_(1, self.dst.view(1, -1, 1).expand(B, -1, 1), w_e)

        h1 = F.relu(self.ln1(self.w1_self(nf) + self.w1_nbr(self._agg(nf, w_e, deg))))
        h2 = F.relu(self.ln2(h1 + self.w2_nbr(self._agg(h1, w_e, deg))))
        f = h2.transpose(1, 2).view(B, -1, G, G)
        f = F.interpolate(f, size=(256, 256), mode="bilinear", align_corners=False)
        return self.proj(f)


class PDNNet17MCellAware(nn.Module):
    def __init__(self, c=96):
        super().__init__()
        self.temp3d = nn.Sequential(
            nn.Conv3d(1, 12, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(12), nn.ReLU(True),
            nn.Conv3d(12, 24, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(24), nn.ReLU(True),
        )
        # 4 power + 3 (M5-6, M7-9, cell_density) + 24 temporal = 31 ch
        self.e1 = conv_block(31, c)
        self.e2 = conv_block(c, 2 * c)
        self.e3 = conv_block(2 * c, 4 * c)
        self.e4 = conv_block(4 * c, 8 * c)
        self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2); self.d3 = conv_block(8 * c, 4 * c)
        self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2); self.d2 = conv_block(4 * c, 2 * c)
        self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2);     self.d1 = conv_block(2 * c, c)
        self.gnn = CellRailPDNGNN(in_dim=14, hid=96, G=64)
        self.fuse = nn.Sequential(
            nn.Conv2d(c + 48, 96, 1), nn.ReLU(True), nn.Conv2d(96, 1, 1)
        )

    def forward(self, x4, pdn_cell, pt):
        x7 = torch.cat([x4, pdn_cell], dim=1)
        t_feat = self.temp3d(pt.unsqueeze(1)).mean(dim=2)
        x_in = torch.cat([x7, t_feat], dim=1)
        a = self.e1(x_in)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.e4(F.max_pool2d(c, 2))
        c = self.d3(torch.cat([self.u3(d), c], 1))
        b = self.d2(torch.cat([self.u2(c), b], 1))
        f_cnn = self.d1(torch.cat([self.u1(b), a], 1))
        f_gnn = self.gnn(x7)
        return self.fuse(torch.cat([f_cnn, f_gnn], 1))


def dice_loss(p, y, eps=1e-6):
    inter = (p * y).sum((1, 2, 3))
    den = (p * p).sum((1, 2, 3)) + (y * y).sum((1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (den + eps)).mean()


def nmae_fn(yt, yp):
    return float((np.abs(yt - yp).mean(1) / (yt.max(1) - yt.min(1))).mean())


def pearson_fn(yt, yp):
    yt0 = yt.astype(np.float64) - yt.mean(1, keepdims=True)
    yp0 = yp.astype(np.float64) - yp.mean(1, keepdims=True)
    return float(((yt0 * yp0).sum(1) / (np.sqrt((yt0**2).sum(1) * (yp0**2).sum(1)) + 1e-12)).mean())


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    preds = []
    for x4, pc, pt, _ in loader:
        x4, pc, pt = x4.to(dev, non_blocking=True), pc.to(dev, non_blocking=True), pt.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x4, pc, pt)
        preds.append(out.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed = args.seed

    assert torch.cuda.is_available(), "CUDA GPU not detected!"
    dev = "cuda"
    txt = open(os.path.join(PROC_DIR, "names_full.txt")).read()
    tr_t, te_t = txt.split("\n---\n")
    tr_names, te_names = tr_t.strip().split("\n"), te_t.strip().split("\n")
    CELLS = build_cell_density(tr_names + te_names)

    X4_tr = np.load(os.path.join(PROC_DIR, "X4_tr.npy"))
    Y_tr = np.load(os.path.join(PROC_DIR, "Y_tr.npy"))
    X4_te = np.load(os.path.join(PROC_DIR, "X4_te.npy"))
    Y_te = np.load(os.path.join(PROC_DIR, "Y_te.npy"))
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"), mmap_mode="r")
    RAILS = np.load(os.path.join(PROC_DIR, "def_rails_all.npy"))

    tr_ds = CellAwareDataset(X4_tr, Y_tr, PT, RAILS, CELLS, offset=0)
    te_ds = CellAwareDataset(X4_te, Y_te, PT, RAILS, CELLS, offset=len(X4_tr))
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    torch.manual_seed(seed)
    model = PDNNet17MCellAware(c=96).to(dev)
    tot_p = sum(p.numel() for p in model.parameters())
    gnn_p = sum(p.numel() for p in model.gnn.parameters())
    log(f"Upgrade B PDNNet17MCellAware s={seed} | total={tot_p:,} | GNN={gnn_p:,}")

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    yt = Y_te.reshape(len(Y_te), -1).astype(np.float32)

    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss, t0 = 0.0, time.time()
        for step, (x4, pc, pt, y) in enumerate(tr_loader):
            x4, pc, pt, y = x4.to(dev), pc.to(dev), pt.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x4, pc, pt)
            loss = (F.l1_loss(out.float(), y) + dice_loss(out.float(), y)) / GRAD_ACCUM
            loss.backward()
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(tr_loader):
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot_loss += loss.item() * GRAD_ACCUM * len(x4)
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0 or (ep + 1) == EPOCHS:
            P = evaluate(model, te_loader, dev)
            yp = P.reshape(len(P), -1).astype(np.float32)
            log(f"s={seed} ep {ep+1}/{EPOCHS} loss={tot_loss/len(tr_ds):.4f} "
                f"NMAE={nmae_fn(yt,yp):.4f} Pear={pearson_fn(yt,yp):.4f} ({time.time()-t0:.0f}s)")
        else:
            log(f"s={seed} ep {ep+1}/{EPOCHS} loss={tot_loss/len(tr_ds):.4f} ({time.time()-t0:.0f}s)")

    ckpt = os.path.join(OUT_DIR, f"upgradeB_17m_s{seed}.pt")
    torch.save(model.state_dict(), ckpt)

    P = evaluate(model, te_loader, dev)
    yp = P.reshape(len(P), -1).astype(np.float32)
    sse = ((yt - yp) ** 2).sum(1)
    r2 = float((1.0 - sse / ((yt - yt.mean(1, keepdims=True)) ** 2).sum(1)).mean())
    psnr = float((10.0 * np.log10(yt.max(1) ** 2 / (sse / yt.shape[1]))).mean())
    ss = float(np.mean([
        ssim(yt[k].reshape(256, 256), yp[k].reshape(256, 256),
             data_range=float(yt[k].max() - yt[k].min()))
        for k in range(len(yt))
    ]))
    span = np.log10(50.0) + 6.0
    lt, lp = 10.0 ** (yt * span - 6.0), 10.0 ** (yp * span - 6.0)
    th, ph = lt >= 0.7 * lt.max(1, keepdims=True), lp >= 0.7 * lt.max(1, keepdims=True)
    auc = float(roc_auc_score(th[:, ::8].ravel(), yp[:, ::8].ravel()))
    log(f"FINAL UpgradeB 17M (256x256) s={seed} | NMAE={nmae_fn(yt,yp):.4f} Pear={pearson_fn(yt,yp):.4f} "
        f"R2={r2:.3f} PSNR={psnr:.2f}dB SSIM={ss:.3f} AUC={auc:.3f}")

    # Native (H, W) resolution NMAE check
    nat_nmaes = []
    for k, name in enumerate(te_names):
        a = np.clip(np.squeeze(np.load(os.path.join(DECOMP_IR, name))), 1e-6, 50.0)
        gt = ((np.log10(a) + 6.0) / span).astype(np.float32)
        pr = cv2.resize(P[k, 0], (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        rng = float(gt.max() - gt.min())
        if rng > 1e-12:
            nat_nmaes.append(float(np.abs(gt - pr).mean() / rng))
    log(f"FINAL UpgradeB 17M @ NATIVE (H,W) s={seed} | Native NMAE={np.mean(nat_nmaes):.4f}")


if __name__ == "__main__":
    main()
