"""
Upgrade B (Anti-Overfitting Fixed): ~17M Cell+Rail-Aware FiLM PDNNet
Fixes all 4 causes of overfitting/degradation seen in 06 (NMAE 0.0328, SSIM 0.636):
  1. GroupNorm instead of BatchNorm (eliminates BS=4 running-stat mismatch on unseen CPUs)
  2. Physics-safe D4 augmentation (random flips + 90-deg rotations = 8x effective layouts)
  3. Bottleneck Dropout2d(0.15) + weight_decay=5e-4 + bounded Multi-Scale FiLM gating
  4. Gentler LR=3e-4 with 2-epoch warmup + CosineAnnealingLR + Dual-Scale Peak Loss
Reuses existing processed files (including cell_density_all.npy from 06 — zero re-parsing!).
Run:
  .\\venv\\Scripts\\python.exe 07_upgradeB_17m_fixed.py --seed 0
"""
import argparse
import os
import time
import datetime
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import roc_auc_score

BASE_DIR = r"U:\Laiba\CircuitNet_Local"
DECOMP_IR = os.path.join(BASE_DIR, "decompressed", "IR_drop")
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "train_log_upgradeB_17m_fixed.txt")

EPOCHS = 40
BATCH_SIZE = 4
GRAD_ACCUM = 2   # Effective BS = 8
LR = 3e-4
WD = 5e-4


def log(s):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


class CellRailAugDataset(Dataset):
    """4 power + 4 PDN/Cell maps (M5-6, M7-9, rail-distance, cell-density) + 20 power_t + label."""
    def __init__(self, x4, y, pt_mmap, rails, cells, offset=0, augment=False):
        self.x4, self.y, self.pt, self.rails, self.cells = x4, y, pt_mmap, rails, cells
        self.offset = offset
        self.augment = augment

    def __len__(self):
        return len(self.x4)

    def __getitem__(self, i):
        g = self.offset + i
        x4 = np.array(self.x4[i], dtype=np.float32)
        r_raw = self.rails[g]
        r0 = (r_raw[0] > 0).astype(np.float32)
        r1 = (r_raw[1] > 0).astype(np.float32)
        dist = cv2.distanceTransform((r_raw[1] == 0).astype(np.uint8), cv2.DIST_L2, 3)
        dmax = dist.max()
        if dmax > 0:
            dist = dist / dmax
        cd = np.array(self.cells[g, 0], dtype=np.float32)
        pdn4 = np.stack([r0, r1, dist.astype(np.float32), cd], axis=0)
        pt = np.array(self.pt[g], dtype=np.float32)
        y = np.array(self.y[i], dtype=np.float32)

        if self.augment:
            # Physics-safe D4 symmetry: identical flips & 90-deg rotations across all maps
            k_rot = np.random.randint(0, 4)
            if k_rot > 0:
                x4 = np.rot90(x4, k_rot, axes=(1, 2))
                pdn4 = np.rot90(pdn4, k_rot, axes=(1, 2))
                pt = np.rot90(pt, k_rot, axes=(1, 2))
                y = np.rot90(y, k_rot, axes=(1, 2))
            if np.random.rand() < 0.5:
                x4 = np.flip(x4, axis=2)
                pdn4 = np.flip(pdn4, axis=2)
                pt = np.flip(pt, axis=2)
                y = np.flip(y, axis=2)
            x4, pdn4, pt, y = x4.copy(), pdn4.copy(), pt.copy(), y.copy()

        return (
            torch.from_numpy(x4),
            torch.from_numpy(pdn4),
            torch.from_numpy(pt),
            torch.from_numpy(y),
        )


def gn_block(i, o, drop=0.0):
    layers = [
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(True),
    ]
    if drop > 0:
        layers.append(nn.Dropout2d(drop))
    return nn.Sequential(*layers)


class FiLMGate(nn.Module):
    def __init__(self, gnn_ch, cnn_ch):
        super().__init__()
        self.proj = nn.Conv2d(gnn_ch, cnn_ch * 2, 1)

    def forward(self, f_cnn, f_gnn):
        if f_gnn.shape[-2:] != f_cnn.shape[-2:]:
            f_gnn = F.interpolate(f_gnn, size=f_cnn.shape[-2:], mode="bilinear", align_corners=False)
        gamma, beta = self.proj(f_gnn).chunk(2, dim=1)
        return f_cnn * (1.0 + 0.5 * torch.tanh(gamma)) + beta


class CellRailPDNGNN(nn.Module):
    def __init__(self, in_dim=16, hid=96, G=64):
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

    def _agg(self, h, w_e, deg):
        B, N, Fdim = h.shape
        msg = h[:, self.src, :] * w_e
        out = torch.zeros_like(h)
        idx = self.dst.view(1, -1, 1).expand(B, -1, Fdim)
        out.scatter_add_(1, idx, msg)
        return out / deg

    def forward(self, x8):
        B, G = x8.shape[0], self.G
        N = G * G
        k = 256 // G
        x_avg = F.avg_pool2d(x8, k)
        x_max = F.max_pool2d(x8, k)
        nf = torch.cat([x_avg, x_max], 1).flatten(2).transpose(1, 2)  # (B, 4096, 16)

        rail = x_max[:, 4:6].amax(dim=1).view(B, N)
        cell = x_avg[:, 7].view(B, N)
        w_e = (0.20 + 0.60 * (rail[:, self.src] * rail[:, self.dst]) + 0.20 * cell[:, self.src]).unsqueeze(-1)
        deg = torch.ones((B, N, 1), device=x8.device, dtype=x8.dtype)
        deg.scatter_add_(1, self.dst.view(1, -1, 1).expand(B, -1, 1), w_e)

        h1 = F.relu(self.ln1(self.w1_self(nf) + self.w1_nbr(self._agg(nf, w_e, deg))))
        h2 = F.relu(self.ln2(h1 + self.w2_nbr(self._agg(h1, w_e, deg))))
        return h2.transpose(1, 2).view(B, -1, G, G)


class PDNNet17MFixed(nn.Module):
    def __init__(self, c=96):
        super().__init__()
        self.temp3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.GroupNorm(4, 8), nn.ReLU(True),
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.GroupNorm(4, 16), nn.ReLU(True),
        )
        # 4 power + 4 PDN/Cell + 16 temporal = 24 ch
        self.e1 = gn_block(24, c, drop=0.0)
        self.e2 = gn_block(c, 2 * c, drop=0.0)
        self.e3 = gn_block(2 * c, 4 * c, drop=0.10)
        self.e4 = gn_block(4 * c, 8 * c, drop=0.15)
        self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2); self.d3 = gn_block(8 * c, 4 * c, drop=0.10)
        self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2); self.d2 = gn_block(4 * c, 2 * c, drop=0.0)
        self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2);     self.d1 = gn_block(2 * c, c, drop=0.0)

        self.gnn = CellRailPDNGNN(in_dim=16, hid=96, G=64)
        self.film3 = FiLMGate(96, 4 * c)
        self.film2 = FiLMGate(96, 2 * c)
        self.film1 = FiLMGate(96, c)
        self.head = nn.Sequential(nn.Conv2d(c, 48, 1), nn.ReLU(True), nn.Conv2d(48, 1, 1))

    def forward(self, x4, pdn4, pt):
        x8 = torch.cat([x4, pdn4], dim=1)
        t3 = self.temp3d(pt.unsqueeze(1))
        t_feat = 0.5 * t3.mean(dim=2) + 0.5 * t3.amax(dim=2)
        x_in = torch.cat([x8, t_feat], dim=1)

        f_gnn = self.gnn(x8)
        a = self.e1(x_in)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.e4(F.max_pool2d(c, 2))
        c = self.film3(self.d3(torch.cat([self.u3(d), c], 1)), f_gnn)
        b = self.film2(self.d2(torch.cat([self.u2(c), b], 1)), f_gnn)
        a = self.film1(self.d1(torch.cat([self.u1(b), a], 1)), f_gnn)
        return self.head(a)


def dice_loss(p, y, eps=1e-6):
    inter = (p * y).sum((1, 2, 3))
    den = (p * p).sum((1, 2, 3)) + (y * y).sum((1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (den + eps)).mean()


def dual_scale_loss(out, y):
    l1 = F.l1_loss(out, y)
    dl = dice_loss(out, y)
    l_peak = ((1.0 + 3.0 * (y * y)) * (out - y).abs()).mean()
    return 0.5 * l1 + 0.5 * l_peak + dl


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
    for x4, p4, pt, _ in loader:
        x4, p4, pt = x4.to(dev), p4.to(dev), pt.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x4, p4, pt)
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
    te_names = te_t.strip().split("\n")

    X4_tr = np.load(os.path.join(PROC_DIR, "X4_tr.npy"))
    Y_tr = np.load(os.path.join(PROC_DIR, "Y_tr.npy"))
    X4_te = np.load(os.path.join(PROC_DIR, "X4_te.npy"))
    Y_te = np.load(os.path.join(PROC_DIR, "Y_te.npy"))
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"), mmap_mode="r")
    RAILS = np.load(os.path.join(PROC_DIR, "def_rails_all.npy"))
    CELLS = np.load(os.path.join(PROC_DIR, "cell_density_all.npy"))

    tr_ds = CellRailAugDataset(X4_tr, Y_tr, PT, RAILS, CELLS, offset=0, augment=True)
    te_ds = CellRailAugDataset(X4_te, Y_te, PT, RAILS, CELLS, offset=len(X4_tr), augment=False)
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PDNNet17MFixed(c=96).to(dev)
    tot_p = sum(p.numel() for p in model.parameters())
    log(f"UpgradeB-Fixed (GroupNorm+D4Aug+FiLM+Drop) s={seed} | params={tot_p:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    def lr_lambda(ep):
        if ep < 2:
            return (ep + 1) / 2.0
        prog = (ep - 2) / max(1, EPOCHS - 2)
        return 0.5 * (1.0 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    yt = Y_te.reshape(len(Y_te), -1).astype(np.float32)

    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss, t0 = 0.0, time.time()
        for step, (x4, p4, pt, y) in enumerate(tr_loader):
            x4, p4, pt, y = x4.to(dev), p4.to(dev), pt.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x4, p4, pt)
            loss = dual_scale_loss(out.float(), y) / GRAD_ACCUM
            loss.backward()
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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

    ckpt = os.path.join(OUT_DIR, f"upgradeB_17m_fixed_s{seed}.pt")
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
    k1 = int(0.01 * yt.shape[1])
    tt = np.partition(yt, -k1, axis=1)[:, -k1][:, None]
    pt_ = np.partition(yp, -k1, axis=1)[:, -k1][:, None]

    def cls(t, p):
        TP = (t & p).sum(); FP = (~t & p).sum(); FN = (t & ~p).sum()
        pr = TP / max(TP + FP, 1); rc = TP / max(TP + FN, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-12)
        return [round(float(v), 3) for v in (pr, rc, f1)]

    auc = float(roc_auc_score(th[:, ::8].ravel(), yp[:, ::8].ravel()))
    log(f"FINAL 17M-FIXED (256x256) s={seed} | NMAE={nmae_fn(yt,yp):.4f} Pear={pearson_fn(yt,yp):.4f} "
        f"R2={r2:.3f} PSNR={psnr:.2f}dB SSIM={ss:.3f} AUC={auc:.3f}")
    log(f"  256x256 Hotspot={cls(th, ph)} | Top1%={cls(yt>=tt, yp>=pt_)}")

    # Native (H, W) check
    nat_nmaes, nat_pears = [], []
    TP_h = FP_h = FN_h = 0
    for k, name in enumerate(te_names):
        a = np.clip(np.squeeze(np.load(os.path.join(DECOMP_IR, name))), 1e-6, 50.0)
        gt = ((np.log10(a) + 6.0) / span).astype(np.float32)
        pr = cv2.resize(P[k, 0], (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        rng = float(gt.max() - gt.min())
        if rng > 1e-12:
            nat_nmaes.append(float(np.abs(gt - pr).mean() / rng))
        g0, p0 = gt.ravel().astype(np.float64), pr.ravel().astype(np.float64)
        g0 -= g0.mean(); p0 -= p0.mean()
        nat_pears.append(float((g0 * p0).sum() / (np.sqrt((g0**2).sum() * (p0**2).sum()) + 1e-12)))
        lt_n, lp_n = 10.0 ** (gt * span - 6.0), 10.0 ** (pr * span - 6.0)
        t_n, p_n = lt_n >= 0.7 * lt_n.max(), lp_n >= 0.7 * lt_n.max()
        TP_h += int((t_n & p_n).sum()); FP_h += int((~t_n & p_n).sum()); FN_h += int((t_n & ~p_n).sum())
    pr_h = TP_h / max(TP_h + FP_h, 1); rc_h = TP_h / max(TP_h + FN_h, 1)
    f1_h = 2 * pr_h * rc_h / max(pr_h + rc_h, 1e-12)
    log(f"FINAL 17M-FIXED @ NATIVE (H,W) s={seed} | Native NMAE={np.mean(nat_nmaes):.4f} | "
        f"Native Pear={np.mean(nat_pears):.4f} | Native Hotspot F1={f1_h:.3f}")


if __name__ == "__main__":
    main()
