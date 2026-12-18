"""
Dr. Fahd Paper Task #1: True Native-Resolution (H, W) Training & Evaluation
Trains & evaluates directly on raw, unresized (H, W) IR_drop and 4-ch power maps
(zero 256x256 INTER_AREA blurring of ground truth!) using:
  - GroupNorm everywhere (works cleanly at BS=1 with grad_accum=8 for variable HxW)
  - Adaptive 64x64 SparsePDNGridGNN (handles arbitrary native HxW cleanly)
  - Supports BOTH:
      --mode baseline : PDNNet-style late concatenation + L1+Dice (no FiLM, no rail-dist)
      --mode novelty  : Our Lightweight 1.97M FiLM + Rail-Distance + Peak Loss + D4 Aug

Run on RTX 5080 PC:
  .\\venv\\Scripts\\python.exe 10_native_res_train.py --mode novelty --seed 0
  .\\venv\\Scripts\\python.exe 10_native_res_train.py --mode baseline --seed 0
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
LOG_PATH = os.path.join(OUT_DIR, "train_log_native_res.txt")

EPOCHS = 30
GRAD_ACCUM = 8
LR = 5e-4
WD = 1e-4
SPAN = np.log10(50.0) + 6.0


def log(s):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_native_4ch_and_y(name):
    """Loads untouched native (H, W) 4-channel power maps & log10 IR-drop label."""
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
    return x4, y[None, :, :]  # (4, H, W), (1, H, W)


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


class AdaptivePDNGridGNN(nn.Module):
    """Resolution-agnostic 64x64 Sparse Rail-Weighted GNN via adaptive pooling."""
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

    def forward(self, xs):
        B, G = xs.shape[0], self.G
        N = G * G
        x_avg = F.adaptive_avg_pool2d(xs, (G, G))
        x_max = F.adaptive_max_pool2d(xs, (G, G))
        nf = torch.cat([x_avg, x_max], 1).flatten(2).transpose(1, 2)
        rail = x_max[:, 4:6].amax(dim=1).view(B, N)
        w_e = (0.25 + 0.75 * (rail[:, self.src] * rail[:, self.dst])).unsqueeze(-1)
        deg = torch.ones((B, N, 1), device=xs.device, dtype=xs.dtype)
        deg.scatter_add_(1, self.dst.view(1, -1, 1).expand(B, -1, 1), w_e)
        h1 = F.relu(self.ln1(self.w1_self(nf) + self.w1_nbr(self._agg(nf, w_e, deg))))
        h2 = F.relu(self.ln2(h1 + self.w2_nbr(self._agg(h1, w_e, deg))))
        return h2.transpose(1, 2).view(B, -1, G, G)


class NativeResLightweightPDNNet(nn.Module):
    def __init__(self, mode="novelty", c=32):
        super().__init__()
        self.mode = mode
        self.use_novelty = mode.startswith("novelty")
        pdn_ch = 3 if self.use_novelty else 2
        spatial_ch = 4 + pdn_ch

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

        self.gnn = AdaptivePDNGridGNN(in_dim=spatial_ch * 2, hid=64, G=64)
        if self.use_novelty:
            self.film3 = FiLMGate(64, 4 * c)
            self.film2 = FiLMGate(64, 2 * c)
            self.film1 = FiLMGate(64, c)
            self.head = nn.Sequential(nn.Conv2d(c, 32, 1), nn.ReLU(True), nn.Conv2d(32, 1, 1))
        else:
            self.gnn_proj = nn.Conv2d(64, 32, 1)
            self.head = nn.Sequential(nn.Conv2d(c + 32, 64, 1), nn.ReLU(True), nn.Conv2d(64, 1, 1))

    def forward(self, x4, pdn, pt_256):
        _, _, H, W = x4.shape
        # Pad native (H, W) to multiple of 16 for clean 4-level U-Net
        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        Hp, Wp = H + pad_h, W + pad_w

        x4_p = F.pad(x4, (0, pad_w, 0, pad_h), mode="replicate")
        pdn_p = F.interpolate(pdn, size=(Hp, Wp), mode="bilinear", align_corners=False)
        xs = torch.cat([x4_p, pdn_p], dim=1)

        t3 = self.temp3d(pt_256.unsqueeze(1))
        t_feat = (0.5 * t3.mean(dim=2) + 0.5 * t3.amax(dim=2)) if self.use_novelty else t3.mean(dim=2)
        t_feat = F.interpolate(t_feat, size=(Hp, Wp), mode="bilinear", align_corners=False)

        x_in = torch.cat([xs, t_feat], dim=1)
        f_gnn = self.gnn(xs)

        a = self.e1(x_in)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.e4(F.max_pool2d(c, 2))

        if self.use_novelty:
            c = self.film3(self.d3(torch.cat([self.u3(d), c], 1)), f_gnn)
            b = self.film2(self.d2(torch.cat([self.u2(c), b], 1)), f_gnn)
            a = self.film1(self.d1(torch.cat([self.u1(b), a], 1)), f_gnn)
            out = self.head(a)
        else:
            c = self.d3(torch.cat([self.u3(d), c], 1))
            b = self.d2(torch.cat([self.u2(c), b], 1))
            a = self.d1(torch.cat([self.u1(b), a], 1))
            fg = F.interpolate(f_gnn, size=(Hp, Wp), mode="bilinear", align_corners=False)
            out = self.head(torch.cat([a, self.gnn_proj(fg)], 1))

        return out[:, :, :H, :W]


def dice_loss(p, y, eps=1e-6):
    inter = (p * y).sum((1, 2, 3))
    den = (p * p).sum((1, 2, 3)) + (y * y).sum((1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (den + eps)).mean()


def compute_loss(out, y, use_novelty):
    l1 = F.l1_loss(out, y)
    dl = dice_loss(out, y)
    if not use_novelty:
        return l1 + dl
    l_peak = ((1.0 + 3.0 * (y * y)) * (out - y).abs()).mean()
    return 0.5 * l1 + 0.5 * l_peak + dl


@torch.no_grad()
def eval_native_full(model, te_names, PDN, PT, NTR, dev, use_novelty):
    model.eval()
    nmaes, pears, r2s, psnrs, ssims = [], [], [], [], []
    TP_h = FP_h = FN_h = 0
    TP_1 = FP_1 = FN_1 = 0
    auc_t, auc_p = [], []

    for k, name in enumerate(te_names):
        x4_np, y_np = load_native_4ch_and_y(name)
        g = NTR + k
        p_np = PDN[g] if use_novelty else PDN[g, :2]
        x4 = torch.from_numpy(x4_np[None]).to(dev)
        pdn = torch.from_numpy(p_np[None]).to(dev).float()
        pt = torch.from_numpy(PT[g][None]).to(dev).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr = model(x4, pdn, pt).float().cpu().numpy()[0, 0]

        gt = y_np[0]
        gt_f, pr_f = gt.ravel(), pr.ravel()
        rng = float(gt_f.max() - gt_f.min())
        if rng > 1e-12:
            nmaes.append(float(np.abs(gt_f - pr_f).mean() / rng))
        g0, p0 = gt_f.astype(np.float64) - gt_f.mean(), pr_f.astype(np.float64) - pr_f.mean()
        pears.append(float((g0 * p0).sum() / (np.sqrt((g0**2).sum() * (p0**2).sum()) + 1e-12)))
        sse = float(((gt_f - pr_f) ** 2).sum())
        sst = float(((gt_f - gt_f.mean()) ** 2).sum())
        r2s.append(1.0 - sse / max(sst, 1e-12))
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="novelty_clean", choices=["novelty", "novelty_clean", "baseline"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU not detected!"
    dev = "cuda"
    use_novelty = args.mode.startswith("novelty")

    txt = open(os.path.join(PROC_DIR, "names_full.txt")).read()
    tr_t, te_t = txt.split("\n---\n")
    tr_names, te_names = tr_t.strip().split("\n"), te_t.strip().split("\n")
    NTR = len(tr_names)

    # Load PDN3 (cached by 09) or compute if not cached
    pdn_cache = os.path.join(PROC_DIR, "pdn3_with_dist_f16.npy")
    if os.path.exists(pdn_cache):
        PDN = np.load(pdn_cache)
    else:
        rails = np.load(os.path.join(PROC_DIR, "def_rails_all.npy"))
        PDN = np.empty((len(rails), 3, 256, 256), dtype=np.float16)
        for i in range(len(rails)):
            PDN[i, 0] = (rails[i, 0] > 0).astype(np.float16)
            PDN[i, 1] = (rails[i, 1] > 0).astype(np.float16)
            dist = cv2.distanceTransform((rails[i, 1] == 0).astype(np.uint8), cv2.DIST_L2, 3)
            PDN[i, 2] = (dist / max(dist.max(), 1e-8)).astype(np.float16)
        np.save(pdn_cache, PDN)
        del rails

    log("[RAM] Loading power_t_all.npy into 128 GB RAM...")
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = NativeResLightweightPDNNet(mode=args.mode, c=32).to(dev)
    tot_p = sum(p.numel() for p in model.parameters())
    log(f"START NATIVE-RES [{args.mode}] s={args.seed} | params={tot_p:,} | train={NTR} | test={len(te_names)}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    for ep in range(EPOCHS):
        model.train()
        perm = np.random.permutation(NTR)
        opt.zero_grad(set_to_none=True)
        tot_loss, t0 = 0.0, time.time()

        for step, idx in enumerate(perm):
            x4_np, y_np = load_native_4ch_and_y(tr_names[idx])
            p_np = PDN[idx] if use_novelty else PDN[idx, :2]
            pt_np = PT[idx]

            if args.mode == "novelty":
                k_rot = np.random.randint(0, 4)
                if k_rot > 0:
                    x4_np = np.rot90(x4_np, k_rot, axes=(1, 2)).copy()
                    y_np = np.rot90(y_np, k_rot, axes=(1, 2)).copy()
                    p_np = np.rot90(p_np, k_rot, axes=(1, 2)).copy()
                    pt_np = np.rot90(pt_np, k_rot, axes=(1, 2)).copy()
                if np.random.rand() < 0.5:
                    x4_np = np.flip(x4_np, axis=2).copy()
                    y_np = np.flip(y_np, axis=2).copy()
                    p_np = np.flip(p_np, axis=2).copy()
                    pt_np = np.flip(pt_np, axis=2).copy()

            x4 = torch.from_numpy(x4_np[None]).to(dev)
            pdn = torch.from_numpy(p_np[None]).to(dev).float()
            pt = torch.from_numpy(pt_np[None]).to(dev).float()
            y = torch.from_numpy(y_np[None]).to(dev)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x4, pdn, pt)
            loss = compute_loss(out.float(), y, use_novelty) / GRAD_ACCUM
            loss.backward()
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == NTR:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            tot_loss += loss.item() * GRAD_ACCUM

        sched.step()
        if (ep + 1) in (1, 10, 20, 30):
            nm, pr, r2, ps, ss, auc, hprf, tprf = eval_native_full(
                model, te_names, PDN, PT, NTR, dev, use_novelty
            )
            log(f"[NATIVE {args.mode} s={args.seed}] ep {ep+1}/{EPOCHS} loss={tot_loss/NTR:.4f} | "
                f"NMAE={nm:.4f} Pear={pr:.4f} R2={r2:.3f} PSNR={ps:.2f}dB SSIM={ss:.3f} AUC={auc:.3f} ({time.time()-t0:.0f}s)")
            log(f"  Native Hotspot={hprf} | Native Top1%={tprf}")
        else:
            log(f"[NATIVE {args.mode} s={args.seed}] ep {ep+1}/{EPOCHS} loss={tot_loss/NTR:.4f} ({time.time()-t0:.0f}s)")

    ckpt = os.path.join(OUT_DIR, f"native_res_{args.mode}_s{args.seed}.pt")
    torch.save(model.state_dict(), ckpt)
    log(f"Saved: {ckpt}")


if __name__ == "__main__":
    main()
