"""
Dr. Fahd Paper Task #2: Fast RAM-Loaded Ablation Suite for Lightweight 1.97M PDN-Aware Model
Loads power_t_all.npy (26.8 GB) straight into your 128 GB RAM + precomputes rail-distance once
so each 40-epoch ablation runs ~3x faster on RTX 5080 (~20-25 min each instead of 65 min!).

Leave-one-out ablations (all compared against Full 1.97M Novelty 04):
  1. no_film      : removes Multi-Scale FiLM gating (uses late concatenation)
  2. no_raildist  : removes Rail-Distance map (keeps M5-M9 rails + FiLM + Peak Loss)
  3. no_peakloss  : removes Peak-Aware Loss (uses plain L1 + Soft-Dice)
  4. no_gnn       : removes 64x64 GNN branch completely (3D-CNN + U-Net + Rails + RailDist)
  5. power_only   : removes ALL DEF Rails, Rail-Distance, & GNN (3D-CNN + U-Net power-only)

Run all 5 ablations automatically (seed 0):
  .\venv\Scripts\python.exe 09_ablation_suite_fast_ram.py --variant all --seed 0
Or run one specific ablation:
  .\venv\Scripts\python.exe 09_ablation_suite_fast_ram.py --variant no_film --seed 0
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
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import roc_auc_score

BASE_DIR = r"U:\Laiba\CircuitNet_Local"
DECOMP_IR = os.path.join(BASE_DIR, "decompressed", "IR_drop")
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "train_log_ablations.txt")

EPOCHS = 40
BATCH_SIZE = 8
LR = 8e-4
WD = 1e-4

VARIANTS = ["no_film", "no_raildist", "no_peakloss", "no_gnn", "power_only"]


def log(s):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
    )


class FiLMGate(nn.Module):
    def __init__(self, gnn_ch, cnn_ch):
        super().__init__()
        self.proj = nn.Conv2d(gnn_ch, cnn_ch * 2, 1)

    def forward(self, f_cnn, f_gnn):
        if f_gnn.shape[-2:] != f_cnn.shape[-2:]:
            f_gnn = F.interpolate(f_gnn, size=f_cnn.shape[-2:], mode="bilinear", align_corners=False)
        gamma, beta = self.proj(f_gnn).chunk(2, dim=1)
        return f_cnn * (1.0 + 0.5 * torch.tanh(gamma)) + beta


class SparsePDNGridGNN(nn.Module):
    def __init__(self, in_dim, hid=64, G=64):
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

    def forward(self, x_spatial):
        B, G = x_spatial.shape[0], self.G
        N, k = G * G, 256 // G
        x_avg = F.avg_pool2d(x_spatial, k)
        x_max = F.max_pool2d(x_spatial, k)
        nf = torch.cat([x_avg, x_max], 1).flatten(2).transpose(1, 2)
        rail = x_max[:, 4:6].amax(dim=1).view(B, N)
        w_e = (0.25 + 0.75 * (rail[:, self.src] * rail[:, self.dst])).unsqueeze(-1)
        deg = torch.ones((B, N, 1), device=x_spatial.device, dtype=x_spatial.dtype)
        deg.scatter_add_(1, self.dst.view(1, -1, 1).expand(B, -1, 1), w_e)
        h1 = F.relu(self.ln1(self.w1_self(nf) + self.w1_nbr(self._agg(nf, w_e, deg))))
        h2 = F.relu(self.ln2(h1 + self.w2_nbr(self._agg(h1, w_e, deg))))
        return h2.transpose(1, 2).view(B, -1, G, G)


class AblationPDNNet(nn.Module):
    def __init__(self, variant, c=32):
        super().__init__()
        self.variant = variant
        self.use_rails = (variant != "power_only")
        self.use_raildist = (variant not in ("no_raildist", "power_only"))
        self.use_gnn = (variant not in ("no_gnn", "power_only"))
        self.use_film = (self.use_gnn and variant != "no_film")

        pdn_ch = (2 if self.use_rails else 0) + (1 if self.use_raildist else 0)
        spatial_ch = 4 + pdn_ch

        self.temp3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(8), nn.ReLU(True),
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(16), nn.ReLU(True),
        )
        self.e1 = conv_block(spatial_ch + 16, c)
        self.e2 = conv_block(c, 2 * c)
        self.e3 = conv_block(2 * c, 4 * c)
        self.e4 = conv_block(4 * c, 8 * c)
        self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2); self.d3 = conv_block(8 * c, 4 * c)
        self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2); self.d2 = conv_block(4 * c, 2 * c)
        self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2);     self.d1 = conv_block(2 * c, c)

        if self.use_gnn:
            self.gnn = SparsePDNGridGNN(in_dim=spatial_ch * 2, hid=64, G=64)
            if self.use_film:
                self.film3 = FiLMGate(64, 4 * c)
                self.film2 = FiLMGate(64, 2 * c)
                self.film1 = FiLMGate(64, c)
                self.head = nn.Sequential(nn.Conv2d(c, 32, 1), nn.ReLU(True), nn.Conv2d(32, 1, 1))
            else:
                self.gnn_proj = nn.Conv2d(64, 32, 1)
                self.head = nn.Sequential(nn.Conv2d(c + 32, 64, 1), nn.ReLU(True), nn.Conv2d(64, 1, 1))
        else:
            self.head = nn.Sequential(nn.Conv2d(c, 32, 1), nn.ReLU(True), nn.Conv2d(32, 1, 1))

    def forward(self, x4, pdn3, pt):
        if self.use_rails and self.use_raildist:
            xs = torch.cat([x4, pdn3], dim=1)
        elif self.use_rails:
            xs = torch.cat([x4, pdn3[:, :2]], dim=1)
        else:
            xs = x4

        t3 = self.temp3d(pt.unsqueeze(1))
        t_feat = 0.5 * t3.mean(dim=2) + 0.5 * t3.amax(dim=2)
        x_in = torch.cat([xs, t_feat], dim=1)

        a = self.e1(x_in)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.e4(F.max_pool2d(c, 2))

        if self.use_gnn:
            f_gnn = self.gnn(xs)
            if self.use_film:
                c = self.film3(self.d3(torch.cat([self.u3(d), c], 1)), f_gnn)
                b = self.film2(self.d2(torch.cat([self.u2(c), b], 1)), f_gnn)
                a = self.film1(self.d1(torch.cat([self.u1(b), a], 1)), f_gnn)
                return self.head(a)
            else:
                c = self.d3(torch.cat([self.u3(d), c], 1))
                b = self.d2(torch.cat([self.u2(c), b], 1))
                a = self.d1(torch.cat([self.u1(b), a], 1))
                fg = F.interpolate(f_gnn, size=(256, 256), mode="bilinear", align_corners=False)
                return self.head(torch.cat([a, self.gnn_proj(fg)], 1))
        else:
            c = self.d3(torch.cat([self.u3(d), c], 1))
            b = self.d2(torch.cat([self.u2(c), b], 1))
            a = self.d1(torch.cat([self.u1(b), a], 1))
            return self.head(a)


def dice_loss(p, y, eps=1e-6):
    inter = (p * y).sum((1, 2, 3))
    den = (p * p).sum((1, 2, 3)) + (y * y).sum((1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (den + eps)).mean()


def compute_loss(out, y, use_peak):
    l1 = F.l1_loss(out, y)
    dl = dice_loss(out, y)
    if not use_peak:
        return l1 + dl
    l_peak = ((1.0 + 3.0 * (y * y)) * (out - y).abs()).mean()
    return 0.5 * l1 + 0.5 * l_peak + dl


def nmae_fn(yt, yp):
    return float((np.abs(yt - yp).mean(1) / (yt.max(1) - yt.min(1))).mean())


def pearson_fn(yt, yp):
    yt0 = yt.astype(np.float64) - yt.mean(1, keepdims=True)
    yp0 = yp.astype(np.float64) - yp.mean(1, keepdims=True)
    return float(((yt0 * yp0).sum(1) / (np.sqrt((yt0**2).sum(1) * (yp0**2).sum(1)) + 1e-12)).mean())


@torch.no_grad()
def predict_ram(model, X4, PDN3, PT, offset, dev):
    model.eval()
    preds = []
    N = len(X4)
    for i in range(0, N, 16):
        e = min(i + 16, N)
        x4 = torch.from_numpy(X4[i:e]).to(dev).float()
        p3 = torch.from_numpy(PDN3[offset+i:offset+e]).to(dev).float()
        pt = torch.from_numpy(PT[offset+i:offset+e]).to(dev).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x4, p3, pt)
        preds.append(out.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def precompute_pdn3_ram(rails):
    cache = os.path.join(PROC_DIR, "pdn3_with_dist_f16.npy")
    if os.path.exists(cache):
        log("[RAM] Loading cached pdn3_with_dist_f16.npy...")
        return np.load(cache)
    N = len(rails)
    log(f"[RAM] Precomputing rail-distance maps for {N} chips (runs once, ~10s)...")
    pdn3 = np.empty((N, 3, 256, 256), dtype=np.float16)
    for i in range(N):
        r0 = (rails[i, 0] > 0).astype(np.float16)
        r1 = (rails[i, 1] > 0).astype(np.float16)
        dist = cv2.distanceTransform((rails[i, 1] == 0).astype(np.uint8), cv2.DIST_L2, 3)
        dm = dist.max()
        if dm > 0:
            dist = dist / dm
        pdn3[i, 0] = r0
        pdn3[i, 1] = r1
        pdn3[i, 2] = dist.astype(np.float16)
    np.save(cache, pdn3)
    return pdn3


def run_variant(variant, seed, X4_tr, Y_tr, X4_te, Y_te, PDN3, PT, te_names, dev):
    ckpt = os.path.join(OUT_DIR, f"ablation_{variant}_s{seed}.pt")
    if os.path.exists(ckpt):
        log(f"[Skip] {ckpt} already exists.")
        return

    NTR = len(X4_tr)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AblationPDNNet(variant, c=32).to(dev)
    tot_p = sum(p.numel() for p in model.parameters())
    use_peak = (variant != "no_peakloss")
    log(f"\nSTART ABLATION [{variant}] s={seed} | params={tot_p:,} | peak_loss={use_peak}")

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    yt = Y_te.reshape(len(Y_te), -1).astype(np.float32)

    for ep in range(EPOCHS):
        model.train()
        perm = np.random.permutation(NTR)
        tot_loss, t0 = 0.0, time.time()
        for i in range(0, NTR, BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            x4 = torch.from_numpy(X4_tr[idx]).to(dev, non_blocking=True).float()
            p3 = torch.from_numpy(PDN3[idx]).to(dev, non_blocking=True).float()
            pt = torch.from_numpy(PT[idx]).to(dev, non_blocking=True).float()
            y = torch.from_numpy(Y_tr[idx]).to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x4, p3, pt)
            loss = compute_loss(out.float(), y, use_peak)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
        sched.step()
        if (ep + 1) in (1, 10, 20, 30, 40):
            P = predict_ram(model, X4_te, PDN3, PT, NTR, dev)
            yp = P.reshape(len(P), -1).astype(np.float32)
            log(f"[{variant} s={seed}] ep {ep+1}/{EPOCHS} loss={tot_loss/NTR:.4f} "
                f"NMAE={nmae_fn(yt,yp):.4f} Pear={pearson_fn(yt,yp):.4f} ({time.time()-t0:.0f}s)")

    torch.save(model.state_dict(), ckpt)
    P = predict_ram(model, X4_te, PDN3, PT, NTR, dev)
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

    def f1_only(t, p):
        TP = (t & p).sum(); FP = (~t & p).sum(); FN = (t & ~p).sum()
        pr = TP / max(TP + FP, 1); rc = TP / max(TP + FN, 1)
        return round(float(2 * pr * rc / max(pr + rc, 1e-12)), 3)

    auc = float(roc_auc_score(th[:, ::8].ravel(), yp[:, ::8].ravel()))
    log(f"FINAL ABLATION [{variant}] s={seed} (256x256) | NMAE={nmae_fn(yt,yp):.4f} Pear={pearson_fn(yt,yp):.4f} "
        f"R2={r2:.3f} PSNR={psnr:.2f}dB SSIM={ss:.3f} AUC={auc:.3f} | HotF1={f1_only(th,ph)} Top1F1={f1_only(yt>=tt, yp>=pt_)}")

    # Native (H, W) evaluation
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
        ltn, lpn = 10.0 ** (gt * span - 6.0), 10.0 ** (pr * span - 6.0)
        tn, pn = ltn >= 0.7 * ltn.max(), lpn >= 0.7 * ltn.max()
        TP_h += int((tn & pn).sum()); FP_h += int((~tn & pn).sum()); FN_h += int((tn & ~pn).sum())
    pr_h = TP_h / max(TP_h + FP_h, 1); rc_h = TP_h / max(TP_h + FN_h, 1)
    f1_h = 2 * pr_h * rc_h / max(pr_h + rc_h, 1e-12)
    log(f"FINAL ABLATION [{variant}] s={seed} @ NATIVE (H,W) | NativeNMAE={np.mean(nat_nmaes):.4f} "
        f"NativePear={np.mean(nat_pears):.4f} NativeHotF1={f1_h:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="all", choices=["all"] + VARIANTS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU not detected!"
    dev = "cuda"
    log(f"=== FAST RAM ABLATION SUITE ({torch.cuda.get_device_name(0)}) ===")

    txt = open(os.path.join(PROC_DIR, "names_full.txt")).read()
    te_names = txt.split("\n---\n")[1].strip().split("\n")

    t0 = time.time()
    X4_tr = np.load(os.path.join(PROC_DIR, "X4_tr.npy"))
    Y_tr = np.load(os.path.join(PROC_DIR, "Y_tr.npy"))
    X4_te = np.load(os.path.join(PROC_DIR, "X4_te.npy"))
    Y_te = np.load(os.path.join(PROC_DIR, "Y_te.npy"))
    RAILS = np.load(os.path.join(PROC_DIR, "def_rails_all.npy"))
    PDN3 = precompute_pdn3_ram(RAILS)
    del RAILS
    log("[RAM] Loading power_t_all.npy (26.8 GB) into 128 GB RAM for 3x faster training...")
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"))
    log(f"[RAM] All arrays loaded in {time.time()-t0:.1f}s!")

    to_run = VARIANTS if args.variant == "all" else [args.variant]
    for v in to_run:
        run_variant(v, args.seed, X4_tr, Y_tr, X4_te, Y_te, PDN3, PT, te_names, dev)
    log("=== ABLATION SUITE COMPLETE ===")


if __name__ == "__main__":
    main()
