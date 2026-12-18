r"""
Phase 2B (Option 1): Physics-Informed Anisotropic Conductance (1/R) Lightweight PDNNet @ Native (H, W)
Trains directly on untouched native (H, W) IR-drop & power maps using REAL 28nm metal-layer
conductance (G_x, G_y, M8-M9 trunks, M5-M7 stripes, Via junctions) from 13_parse_def_conductance.py.

Key VLSI Physics Novelty:
  - Anisotropic Conductance-Weighted 64x64 Grid GNN (3-hop Kirchhoff-inspired message passing):
      * Horizontal graph edges weighted by physical horizontal metal conductance G_x = W / R_sheet
      * Vertical   graph edges weighted by physical vertical   metal conductance G_y = W / R_sheet
  - Multi-scale Bounded FiLM Gating + Max+Mean 3D Temporal Pooling + Peak-Aware Loss
  - Still ~1.98M params (8.6x smaller than 17.1M PDNNet!)

Run on RTX 5080 PC:
  Single seed (~1 hr):
    .\venv\Scripts\python.exe 14_train_conductance_native.py --seeds 0
  All 3 seeds for Deliverable 3 mean+/-std (~3 hrs):
    .\venv\Scripts\python.exe 14_train_conductance_native.py --seeds 0 1 2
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
DECOMP_DIR = os.path.join(BASE_DIR, "decompressed")
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "train_log_conductance_native.txt")

EPOCHS = 35
GRAD_ACCUM = 8
LR = 6e-4
WD = 1e-4
SPAN = np.log10(50.0) + 6.0


def log(s):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_native_4ch_and_y(name):
    y_raw = np.clip(np.squeeze(np.load(os.path.join(DECOMP_DIR, "IR_drop", name))), 1e-6, 50.0)
    H, W = y_raw.shape
    y = ((np.log10(y_raw) + 6.0) / SPAN).astype(np.float32)

    x4 = np.empty((4, H, W), dtype=np.float32)
    for c, feat in enumerate(["power_i", "power_s", "power_sca", "power_all"]):
        a = np.squeeze(np.load(os.path.join(DECOMP_DIR, feat, name))).astype(np.float32)
        if a.shape != (H, W):
            a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
        mn, mx = a.min(), a.max()
        x4[c] = a if mx <= mn else (a - mn) / (mx - mn)
    return x4, y[None, :, :]


def gn_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(True),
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


class AnisotropicConductanceGNN(nn.Module):
    """
    3-hop Anisotropic Conductance-Weighted 64x64 Grid GNN:
      - Horizontal edges weighted by physical horizontal conductance G_x (ch 0 of cond)
      - Vertical   edges weighted by physical vertical   conductance G_y (ch 1 of cond)
    Models Kirchhoff's Current Law voltage propagation across the 28nm metal mesh.
    """
    def __init__(self, in_dim, hid=64, G=64):
        super().__init__()
        self.G = G
        src, dst, is_h = [], [], []
        for r in range(G):
            for c in range(G):
                u = r * G + c
                if c + 1 < G:
                    v = r * G + (c + 1)
                    src += [u, v]; dst += [v, u]; is_h += [1, 1]
                if r + 1 < G:
                    v = (r + 1) * G + c
                    src += [u, v]; dst += [v, u]; is_h += [0, 0]
        self.register_buffer("src", torch.tensor(src, dtype=torch.long))
        self.register_buffer("dst", torch.tensor(dst, dtype=torch.long))
        self.register_buffer("is_h", torch.tensor(is_h, dtype=torch.bool))

        self.in_lin = nn.Linear(in_dim, hid)
        self.self1 = nn.Linear(hid, hid); self.nbr1 = nn.Linear(hid, hid); self.n1 = nn.LayerNorm(hid)
        self.self2 = nn.Linear(hid, hid); self.nbr2 = nn.Linear(hid, hid); self.n2 = nn.LayerNorm(hid)
        self.self3 = nn.Linear(hid, hid); self.nbr3 = nn.Linear(hid, hid); self.n3 = nn.LayerNorm(hid)

    def _mp(self, h, w_e, w_sum, self_l, nbr_l, norm_l):
        B, N, D = h.shape
        msg = h[:, self.src] * w_e.unsqueeze(-1)
        agg = torch.zeros_like(h)
        agg.scatter_add_(1, self.dst[None, :, None].expand(B, -1, D), msg)
        agg = agg / (w_sum.unsqueeze(-1) + 1e-6)
        return F.relu(norm_l(self_l(h) + nbr_l(agg)))

    def forward(self, xs, cond_5):
        # xs: (B, 9, Hp, Wp), cond_5: (B, 5, Hp, Wp) where ch0=Gx, ch1=Gy
        G = self.G
        B = xs.shape[0]
        m = F.adaptive_avg_pool2d(xs, (G, G))
        x_mx = F.adaptive_max_pool2d(xs, (G, G))
        h = F.relu(self.in_lin(torch.cat([m, x_mx], dim=1).flatten(2).transpose(1, 2)))

        # Anisotropic conductance edge weights from G_x (ch0) and G_y (ch1)
        gx = F.adaptive_max_pool2d(cond_5[:, 0:1], (G, G)).flatten(1)  # (B, N)
        gy = F.adaptive_max_pool2d(cond_5[:, 1:2], (G, G)).flatten(1)  # (B, N)

        # Harmonic/average conductance along each directed edge + small diffusive floor
        g_h = 0.05 + 0.5 * (gx[:, self.src] + gx[:, self.dst])
        g_v = 0.05 + 0.5 * (gy[:, self.src] + gy[:, self.dst])
        w_e = torch.where(self.is_h[None, :], g_h, g_v)

        w_sum = torch.zeros(B, G * G, device=xs.device, dtype=h.dtype)
        w_sum.scatter_add_(1, self.dst[None, :].expand(B, -1), w_e.to(h.dtype))
        w_e = w_e.to(h.dtype)

        h = self._mp(h, w_e, w_sum, self.self1, self.nbr1, self.n1)
        h = self._mp(h, w_e, w_sum, self.self2, self.nbr2, self.n2)
        h = self._mp(h, w_e, w_sum, self.self3, self.nbr3, self.n3)
        return h.transpose(1, 2).reshape(B, -1, G, G)


class ConductanceNativePDNNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        spatial_ch = 4 + 5  # 4 power + 5 physical conductance maps
        self.temp3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.GroupNorm(4, 8), nn.ReLU(True),
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1)),
            nn.GroupNorm(4, 16), nn.ReLU(True),
        )
        self.e1 = gn_block(spatial_ch + 16, c)
        self.e2 = gn_block(c, 2 * c)
        self.e3 = gn_block(2 * c, 4 * c)
        self.e4 = gn_block(4 * c, 8 * c)
        self.u3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2); self.d3 = gn_block(8 * c, 4 * c)
        self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2); self.d2 = gn_block(4 * c, 2 * c)
        self.u1 = nn.ConvTranspose2d(2 * c, c, 2, 2);     self.d1 = gn_block(2 * c, c)

        self.gnn = AnisotropicConductanceGNN(in_dim=spatial_ch * 2, hid=64, G=64)
        self.film3 = FiLMGate(64, 4 * c)
        self.film2 = FiLMGate(64, 2 * c)
        self.film1 = FiLMGate(64, c)
        self.head = nn.Sequential(nn.Conv2d(c, 32, 1), nn.ReLU(True), nn.Conv2d(32, 1, 1))

    def forward(self, x4, cond5_256, pt_256):
        _, _, H, W = x4.shape
        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        Hp, Wp = H + pad_h, W + pad_w

        x4_p = F.pad(x4, (0, pad_w, 0, pad_h), mode="replicate")
        cond_p = F.interpolate(cond5_256, size=(Hp, Wp), mode="bilinear", align_corners=False)
        xs = torch.cat([x4_p, cond_p], dim=1)

        t3 = self.temp3d(pt_256.unsqueeze(1))
        t_feat = 0.5 * t3.mean(dim=2) + 0.5 * t3.amax(dim=2)
        t_feat = F.interpolate(t_feat, size=(Hp, Wp), mode="bilinear", align_corners=False)

        x_in = torch.cat([xs, t_feat], dim=1)
        f_gnn = self.gnn(xs, cond_p)

        a = self.e1(x_in)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.e4(F.max_pool2d(c, 2))

        c = self.film3(self.d3(torch.cat([self.u3(d), c], 1)), f_gnn)
        b = self.film2(self.d2(torch.cat([self.u2(c), b], 1)), f_gnn)
        a = self.film1(self.d1(torch.cat([self.u1(b), a], 1)), f_gnn)
        out = self.head(a)
        return out[:, :, :H, :W]


def compute_peak_loss(pred, target):
    w_peak = 1.0 + 3.0 * (target.clamp(0.0, 1.0) ** 2)
    l1_w = (w_peak * (pred - target).abs()).mean()

    t_flat = target.flatten(1)
    q90 = torch.quantile(t_flat, 0.90, dim=1, keepdim=True)[:, :, None, None]
    q99 = torch.quantile(t_flat, 0.99, dim=1, keepdim=True)[:, :, None, None]

    p90 = torch.sigmoid(20.0 * (pred - q90))
    t90 = (target >= q90).float()
    d90 = 1.0 - (2.0 * (p90 * t90).sum((1, 2, 3)) + 1.0) / (p90.sum((1, 2, 3)) + t90.sum((1, 2, 3)) + 1.0)

    p99 = torch.sigmoid(25.0 * (pred - q99))
    t99 = (target >= q99).float()
    d99 = 1.0 - (2.0 * (p99 * t99).sum((1, 2, 3)) + 1.0) / (p99.sum((1, 2, 3)) + t99.sum((1, 2, 3)) + 1.0)
    return l1_w + 0.04 * d90.mean() + 0.03 * d99.mean()


@torch.no_grad()
def eval_native_full(model, te_names, COND, PT, offset, dev):
    model.eval()
    nmaes, pears, r2s, psnrs, ssims = [], [], [], [], []
    TP_h = FP_h = FN_h = TP_1 = FP_1 = FN_1 = 0
    auc_t, auc_p = [], []

    for k, name in enumerate(te_names):
        x4_np, y_np = load_native_4ch_and_y(name)
        x4 = torch.from_numpy(x4_np[None]).to(dev)
        c5 = torch.from_numpy(COND[offset + k][None]).to(dev).float()
        pt = torch.from_numpy(PT[offset + k][None]).to(dev).float()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr = model(x4, c5, pt)[0, 0].float().cpu().numpy()
        gt = y_np[0]
        gt_f, pr_f = gt.ravel(), pr.ravel()

        rng = float(gt_f.max() - gt_f.min())
        nmaes.append(float(np.abs(gt_f - pr_f).mean() / rng) if rng > 1e-12 else 0.0)
        pears.append(float(np.corrcoef(gt_f, pr_f)[0, 1]) if (gt_f.std() > 1e-12 and pr_f.std() > 1e-12) else 0.0)
        sse = float(((gt_f - pr_f) ** 2).sum())
        sst = float(((gt_f - gt_f.mean()) ** 2).sum())
        r2s.append(1.0 - sse / sst if sst > 1e-12 else 0.0)
        psnrs.append(10.0 * np.log10(max(float(gt_f.max()) ** 2, 1e-12) / max(sse / len(gt_f), 1e-12)))
        if k < 500:
            ssims.append(float(ssim(gt, pr, data_range=max(rng, 1e-6))))

        lt, lp = 10.0 ** (gt_f * SPAN - 6.0), 10.0 ** (pr_f * SPAN - 6.0)
        th, ph = lt >= 0.7 * lt.max(), lp >= 0.7 * lt.max()
        TP_h += int((th & ph).sum()); FP_h += int((~th & ph).sum()); FN_h += int((th & ~ph).sum())
        k1 = max(1, int(0.01 * len(gt_f)))
        t1 = gt_f >= np.partition(gt_f, -k1)[-k1]
        p1 = pr_f >= np.partition(pr_f, -k1)[-k1]
        TP_1 += int((t1 & p1).sum()); FP_1 += int((~t1 & p1).sum()); FN_1 += int((t1 & ~p1).sum())
        if k % 4 == 0:
            auc_t.append(th[::8]); auc_p.append(pr_f[::8])

    def prf(TP, FP, FN):
        pr_ = TP / max(TP + FP, 1); rc_ = TP / max(TP + FN, 1)
        return [round(pr_, 3), round(rc_, 3), round(2 * pr_ * rc_ / max(pr_ + rc_, 1e-12), 3)]

    auc = float(roc_auc_score(np.concatenate(auc_t), np.concatenate(auc_p)))
    return (np.mean(nmaes), np.mean(pears), np.mean(r2s), np.mean(psnrs), np.mean(ssims),
            auc, prf(TP_h, FP_h, FN_h), prf(TP_1, FP_1, FN_1))


def train_one_seed(seed, tr_names, te_names, COND, PT, dev):
    NTR = len(tr_names)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ConductanceNativePDNNet(c=32).to(dev)
    tot_p = sum(p.numel() for p in model.parameters())
    gnn_p = sum(p.numel() for p in model.gnn.parameters())
    log(f"\nSTART CONDUCTANCE-1/R NATIVE s={seed} | params={tot_p:,} (GNN={gnn_p:,}) | train={NTR} | test={len(te_names)}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    for ep in range(EPOCHS):
        model.train()
        perm = np.random.permutation(NTR)
        opt.zero_grad(set_to_none=True)
        tot_loss, t0 = 0.0, time.time()

        for step, idx in enumerate(perm):
            x4_np, y_np = load_native_4ch_and_y(tr_names[idx])
            x4 = torch.from_numpy(x4_np[None]).to(dev)
            c5 = torch.from_numpy(COND[idx][None]).to(dev).float()
            pt = torch.from_numpy(PT[idx][None]).to(dev).float()
            y = torch.from_numpy(y_np[None]).to(dev)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x4, c5, pt)
            loss = compute_peak_loss(out.float(), y) / GRAD_ACCUM
            loss.backward()
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == NTR:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot_loss += loss.item() * GRAD_ACCUM

        sched.step()
        if (ep + 1) in (1, 10, 20, 30, EPOCHS):
            nm, pr, r2, ps, ss, auc, hprf, tprf = eval_native_full(model, te_names, COND, PT, NTR, dev)
            log(f"[COND-1/R s={seed}] ep {ep+1}/{EPOCHS} loss={tot_loss/NTR:.4f} | "
                f"NMAE={nm:.4f} Pear={pr:.4f} R2={r2:.3f} PSNR={ps:.2f}dB SSIM={ss:.3f} AUC={auc:.3f} ({time.time()-t0:.0f}s)")
            log(f"  Native Hotspot={hprf} | Native Top1%={tprf}")
        else:
            log(f"[COND-1/R s={seed}] ep {ep+1}/{EPOCHS} loss={tot_loss/NTR:.4f} ({time.time()-t0:.0f}s)")

    ckpt = os.path.join(OUT_DIR, f"conductance_native_s{seed}.pt")
    torch.save(model.state_dict(), ckpt)
    log(f"Saved: {ckpt}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU not detected!"
    dev = "cuda"
    cond_path = os.path.join(PROC_DIR, "def_conductance_all.npy")
    assert os.path.exists(cond_path), f"Run 13_parse_def_conductance.py first! Missing {cond_path}"

    txt = open(os.path.join(PROC_DIR, "names_full.txt")).read()
    tr_t, te_t = txt.split("\n---\n")
    tr_names, te_names = tr_t.strip().split("\n"), te_t.strip().split("\n")

    log(f"[RAM] Loading def_conductance_all.npy & power_t_all.npy into 128 GB RAM...")
    COND = np.load(cond_path)
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"))

    for s in args.seeds:
        train_one_seed(s, tr_names, te_names, COND, PT, dev)

    log("=== PHASE 2B CONDUCTANCE-1/R NATIVE TRAINING COMPLETE ===")


if __name__ == "__main__":
    main()
