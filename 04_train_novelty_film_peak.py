"""
Full-Scale Novelty Model (Windows + RTX 5080 16GB + 128GB RAM)
Novelty over PDNNet & our baseline (03_train_full_pdnnet.py):
  1. Physical Rail-Distance Map (effective resistance proxy via distanceTransform from M7-M9 rails)
  2. Multi-Scale GNN-to-CNN FiLM Gating (64x64 SparsePDNGridGNN modulates U-Net decoder at 64, 128, 256)
  3. Dual-Scale Peak-Aware Loss (log10 L1 + Soft-Dice + peak-weighted hotspot loss)
Run:
  python 04_train_novelty_film_peak.py --seed 0
"""
import argparse
import os
import time
import datetime
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr, kendalltau
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import roc_auc_score

BASE_DIR = r"C:\CircuitNet_Local"
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "train_log_novelty_film_peak.txt")

EPOCHS = 40
BATCH_SIZE = 8
LR = 8e-4
WD = 1e-4


def log(s):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


class CircuitNetNoveltyDataset(Dataset):
    """Returns 4 power maps, 3 PDN maps (M5-6, M7-9, rail-distance proxy), 20 power_t slices, and label."""
    def __init__(self, x4, y, pt_mmap, rails, offset=0):
        self.x4 = x4
        self.y = y
        self.pt = pt_mmap
        self.rails = rails
        self.offset = offset

    def __len__(self):
        return len(self.x4)

    def __getitem__(self, i):
        g = self.offset + i
        x4 = np.array(self.x4[i], dtype=np.float32)
        r_raw = self.rails[g]  # (2, 256, 256) uint8 {0, 255}
        r0 = (r_raw[0] > 0).astype(np.float32)
        r1 = (r_raw[1] > 0).astype(np.float32)
        # Distance to nearest M7-M9 top-level power rail (normalized [0, 1])
        inv_r1 = (r_raw[1] == 0).astype(np.uint8)
        dist = cv2.distanceTransform(inv_r1, cv2.DIST_L2, 3)
        dmax = dist.max()
        if dmax > 0:
            dist = dist / dmax
        pdn3 = np.stack([r0, r1, dist.astype(np.float32)], axis=0)
        pt = np.array(self.pt[g], dtype=np.float32)
        y = np.array(self.y[i], dtype=np.float32)
        return (
            torch.from_numpy(x4),
            torch.from_numpy(pdn3),
            torch.from_numpy(pt),
            torch.from_numpy(y),
        )


def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
    )


class FiLMGate(nn.Module):
    """Modulates CNN decoder feature map using GNN spatial embedding."""
    def __init__(self, gnn_ch, cnn_ch):
        super().__init__()
        self.proj = nn.Conv2d(gnn_ch, cnn_ch * 2, 1)

    def forward(self, f_cnn, f_gnn):
        if f_gnn.shape[-2:] != f_cnn.shape[-2:]:
            f_gnn = F.interpolate(f_gnn, size=f_cnn.shape[-2:], mode="bilinear", align_corners=False)
        gb = self.proj(f_gnn)
        gamma, beta = gb.chunk(2, dim=1)
        return f_cnn * (1.0 + 0.5 * torch.tanh(gamma)) + beta


class SparsePDNGridGNN(nn.Module):
    """64x64 (4,096-node) Rail-Weighted GNN outputting multi-scale modulation embeddings."""
    def __init__(self, in_dim=14, hid=64, G=64):
        super().__init__()
        self.G = G
        src, dst = [], []
        for r in range(G):
            for c in range(G):
                u = r * G + c
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < G and 0 <= nc < G:
                        src.append(u)
                        dst.append(nr * G + nc)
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

    def forward(self, x7):
        B = x7.shape[0]
        G, N = self.G, self.G * self.G
        k = 256 // G  # 4
        x_avg = F.avg_pool2d(x7, k)
        x_max = F.max_pool2d(x7, k)
        nf = torch.cat([x_avg, x_max], 1).flatten(2).transpose(1, 2)  # (B, 4096, 14)

        rail = x_max[:, 4:6].amax(dim=1).view(B, N)
        w_e = (0.25 + 0.75 * (rail[:, self.src] * rail[:, self.dst])).unsqueeze(-1)
        deg = torch.ones((B, N, 1), device=x7.device, dtype=x7.dtype)
        deg.scatter_add_(1, self.dst.view(1, -1, 1).expand(B, -1, 1), w_e)

        h1 = F.relu(self.ln1(self.w1_self(nf) + self.w1_nbr(self._agg(nf, w_e, deg))))
        h2 = F.relu(self.ln2(h1 + self.w2_nbr(self._agg(h1, w_e, deg))))
        return h2.transpose(1, 2).view(B, -1, G, G)  # (B, 64, 64, 64)


class NoveltyFiLMPDNNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.temp3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(8), nn.ReLU(True),
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(16), nn.ReLU(True),
        )
        # 4 power + 3 PDN (M5-6, M7-9, rail-dist) + 16 temporal = 23 ch
        self.e1 = conv_block(23, c)
        self.e2 = conv_block(c, 2 * c)
        self.e3 = conv_block(2 * c, 4 * c)
        self.e4 = conv_block(4 * c, 8 * c)
        self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2); self.d3 = conv_block(8 * c, 4 * c)
        self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2); self.d2 = conv_block(4 * c, 2 * c)
        self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2);     self.d1 = conv_block(2 * c, c)

        self.gnn = SparsePDNGridGNN(in_dim=14, hid=64, G=64)
        self.film3 = FiLMGate(64, 4 * c)  # 64x64
        self.film2 = FiLMGate(64, 2 * c)  # 128x128
        self.film1 = FiLMGate(64, c)      # 256x256

        self.head = nn.Sequential(
            nn.Conv2d(c, 32, 1), nn.ReLU(True), nn.Conv2d(32, 1, 1)
        )

    def forward(self, x4, pdn3, pt):
        x7 = torch.cat([x4, pdn3], dim=1)
        # Max + mean temporal pooling to preserve sudden switching spikes
        t3 = self.temp3d(pt.unsqueeze(1))
        t_feat = 0.5 * t3.mean(dim=2) + 0.5 * t3.amax(dim=2)
        x_in = torch.cat([x7, t_feat], dim=1)

        f_gnn = self.gnn(x7)  # (B, 64, 64, 64)

        a = self.e1(x_in)                     # 256
        b = self.e2(F.max_pool2d(a, 2))       # 128
        c = self.e3(F.max_pool2d(b, 2))       # 64
        d = self.e4(F.max_pool2d(c, 2))       # 32

        c = self.film3(self.d3(torch.cat([self.u3(d), c], 1)), f_gnn)
        b = self.film2(self.d2(torch.cat([self.u2(c), b], 1)), f_gnn)
        a = self.film1(self.d1(torch.cat([self.u1(b), a], 1)), f_gnn)
        return self.head(a)


def dice_loss(p, y, eps=1e-6):
    inter = (p * y).sum((1, 2, 3))
    den = (p * p).sum((1, 2, 3)) + (y * y).sum((1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (den + eps)).mean()


def dual_scale_loss(out, y):
    # Standard log10 L1 + Soft-Dice + Peak-Weighted L1 on high-IR-drop regions
    l1 = F.l1_loss(out, y)
    dl = dice_loss(out, y)
    w_peak = 1.0 + 3.0 * (y * y)
    l_peak = (w_peak * (out - y).abs()).mean()
    return 0.5 * l1 + 0.5 * l_peak + dl


def nmae_fn(yt, yp):
    return float((np.abs(yt - yp).mean(1) / (yt.max(1) - yt.min(1))).mean())


def pearson_fn(yt, yp):
    yt0 = yt.astype(np.float64) - yt.mean(1, keepdims=True)
    yp0 = yp.astype(np.float64) - yp.mean(1, keepdims=True)
    return float(((yt0 * yp0).sum(1) / (np.sqrt((yt0 ** 2).sum(1) * (yp0 ** 2).sum(1)) + 1e-12)).mean())


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    preds = []
    for x4, pdn3, pt, _ in loader:
        x4 = x4.to(dev, non_blocking=True)
        pdn3 = pdn3.to(dev, non_blocking=True)
        pt = pt.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x4, pdn3, pt)
        preds.append(out.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed = args.seed

    assert torch.cuda.is_available(), "CUDA GPU not detected!"
    dev = "cuda"
    log(f"GPU: {torch.cuda.get_device_name(0)} | Novelty FiLM+RailDist+PeakLoss seed={seed}")

    X4_tr = np.load(os.path.join(PROC_DIR, "X4_tr.npy"))
    Y_tr = np.load(os.path.join(PROC_DIR, "Y_tr.npy"))
    X4_te = np.load(os.path.join(PROC_DIR, "X4_te.npy"))
    Y_te = np.load(os.path.join(PROC_DIR, "Y_te.npy"))
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"), mmap_mode="r")
    RAILS = np.load(os.path.join(PROC_DIR, "def_rails_all.npy"))

    tr_ds = CircuitNetNoveltyDataset(X4_tr, Y_tr, PT, RAILS, offset=0)
    te_ds = CircuitNetNoveltyDataset(X4_te, Y_te, PT, RAILS, offset=len(X4_tr))
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=6, pin_memory=True, persistent_workers=True)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    torch.manual_seed(seed)
    model = NoveltyFiLMPDNNet(c=32).to(dev)
    tot_p = sum(p.numel() for p in model.parameters())
    log(f"NoveltyFiLMPDNNet params: {tot_p:,} | train={len(tr_ds)} | test={len(te_ds)}")

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    yt = Y_te.reshape(len(Y_te), -1).astype(np.float32)

    for ep in range(EPOCHS):
        model.train()
        tot_loss, t0 = 0.0, time.time()
        for x4, pdn3, pt, y in tr_loader:
            x4 = x4.to(dev, non_blocking=True)
            pdn3 = pdn3.to(dev, non_blocking=True)
            pt = pt.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x4, pdn3, pt)
            loss = dual_scale_loss(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(x4)
        sched.step()

        if (ep + 1) % 5 == 0 or ep == 0 or (ep + 1) == EPOCHS:
            P = evaluate(model, te_loader, dev)
            yp = P.reshape(len(P), -1).astype(np.float32)
            log(f"s={seed} ep {ep+1}/{EPOCHS} loss={tot_loss/len(tr_ds):.4f} "
                f"NMAE={nmae_fn(yt, yp):.4f} Pear={pearson_fn(yt, yp):.4f} ({time.time()-t0:.0f}s)")
        else:
            log(f"s={seed} ep {ep+1}/{EPOCHS} loss={tot_loss/len(tr_ds):.4f} ({time.time()-t0:.0f}s)")

    ckpt = os.path.join(OUT_DIR, f"novelty_film_peak_s{seed}.pt")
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
    sp = float(np.nanmean([spearmanr(yt[k, ::8], yp[k, ::8])[0] for k in range(400)]))
    kd = float(np.nanmean([kendalltau(yt[k, ::64], yp[k, ::64])[0] for k in range(400)]))

    span = np.log10(50.0) + 6.0
    lin = lambda a: 10.0 ** (a * span - 6.0)
    lt, lp = lin(yt), lin(yp)
    thr = 0.7 * lt.max(1, keepdims=True)
    true_h, pred_h = lt >= thr, lp >= thr
    k1 = int(0.01 * yt.shape[1])
    tt = np.partition(yt, -k1, axis=1)[:, -k1][:, None]
    pt_ = np.partition(yp, -k1, axis=1)[:, -k1][:, None]

    def cls(t, p):
        TP = (t & p).sum(); FP = (~t & p).sum(); FN = (t & ~p).sum()
        pr = TP / max(TP + FP, 1); rc = TP / max(TP + FN, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-12)
        return [round(float(v), 3) for v in (pr, rc, f1)]

    auc = float(roc_auc_score(true_h[:, ::8].ravel(), yp[:, ::8].ravel()))
    log(f"FINAL NOVELTY s={seed} | NMAE={nmae_fn(yt,yp):.4f} Pear={pearson_fn(yt,yp):.4f} "
        f"R2={r2:.3f} PSNR={psnr:.2f}dB SSIM={ss:.3f} AUC={auc:.3f}")
    log(f"Spearman={sp:.3f} | Kendall={kd:.3f} | Hotspot={cls(true_h, pred_h)} | Top1%={cls(yt>=tt, yp>=pt_)}")

    if seed == 0:
        fig, ax = plt.subplots(3, 4, figsize=(16, 11))
        for k in range(4):
            ax[0, k].imshow(Y_te[k, 0], cmap="jet", vmin=0, vmax=1); ax[0, k].set_title(f"Truth #{k}")
            ax[1, k].imshow(P[k, 0], cmap="jet", vmin=0, vmax=1);    ax[1, k].set_title("Novelty FiLM+Peak Pred")
            ax[2, k].imshow(np.abs(Y_te[k, 0] - P[k, 0]), cmap="jet", vmin=0, vmax=0.4); ax[2, k].set_title("Abs Error")
            for r in range(3):
                ax[r, k].axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "novelty_film_peak_predictions.png"), dpi=180)
        plt.close(fig)
        log("Saved checkpoint & novelty_film_peak_predictions.png")


if __name__ == "__main__":
    main()
