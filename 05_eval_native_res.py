"""
Native-Resolution Evaluation Check (~2 minutes, no retraining)
Compares 256x256 CircuitNet eval vs. raw unresized native (H, W) ground-truth eval
for both:
  - full_pdnnet_s0.pt (from 03_train_full_pdnnet.py)
  - novelty_film_peak_s0.pt (from 04_train_novelty_film_peak.py)
"""
import os
import sys
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import roc_auc_score

# Ensure sibling scripts can be imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

m03 = import_module("03_train_full_pdnnet")
m04 = import_module("04_train_novelty_film_peak")

# === MATCHES YOUR RTX 5080 PC PATH ===
BASE_DIR = r"U:\Laiba\CircuitNet_Local"
DECOMP_IR = os.path.join(BASE_DIR, "decompressed", "IR_drop")
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
REPORT = os.path.join(OUT_DIR, "native_res_eval.txt")


def log_raw_y(a):
    a = np.clip(np.squeeze(a), 1e-6, 50.0)
    return ((np.log10(a) + 6.0) / (np.log10(50.0) + 6.0)).astype(np.float32)


def eval_at_native(tag, preds_256, te_names):
    t0 = time.time()
    nmaes, pears, r2s, psnrs, ssims = [], [], [], [], []
    span = np.log10(50.0) + 6.0
    TP_h = FP_h = FN_h = 0
    TP_1 = FP_1 = FN_1 = 0
    auc_t, auc_p = [], []

    for k, name in enumerate(te_names):
        raw_gt = log_raw_y(np.load(os.path.join(DECOMP_IR, name)))
        H, W = raw_gt.shape
        pred_hw = cv2.resize(preds_256[k, 0], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        gt_f = raw_gt.ravel()
        pr_f = pred_hw.ravel()
        rng = float(gt_f.max() - gt_f.min())
        if rng > 1e-12:
            nmaes.append(float(np.abs(gt_f - pr_f).mean() / rng))
        g0 = gt_f.astype(np.float64) - gt_f.mean()
        p0 = pr_f.astype(np.float64) - pr_f.mean()
        pears.append(float((g0 * p0).sum() / (np.sqrt((g0**2).sum() * (p0**2).sum()) + 1e-12)))

        sse = float(((gt_f - pr_f) ** 2).sum())
        sst = float(((gt_f - gt_f.mean()) ** 2).sum())
        r2s.append(1.0 - sse / max(sst, 1e-12))
        psnrs.append(10.0 * np.log10(max(float(gt_f.max()) ** 2, 1e-12) / max(sse / len(gt_f), 1e-12)))
        if k < 500:
            ssims.append(float(ssim(raw_gt, pred_hw, data_range=max(rng, 1e-6))))

        lt = 10.0 ** (gt_f * span - 6.0)
        lp = 10.0 ** (pr_f * span - 6.0)
        thr = 0.7 * lt.max()
        th, ph = lt >= thr, lp >= thr
        TP_h += int((th & ph).sum()); FP_h += int((~th & ph).sum()); FN_h += int((th & ~ph).sum())

        k1 = max(1, int(0.01 * len(gt_f)))
        t1 = gt_f >= np.partition(gt_f, -k1)[-k1]
        p1 = pr_f >= np.partition(pr_f, -k1)[-k1]
        TP_1 += int((t1 & p1).sum()); FP_1 += int((~t1 & p1).sum()); FN_1 += int((t1 & ~p1).sum())

        if k % 4 == 0:
            auc_t.append(th[::8])
            auc_p.append(pr_f[::8])

    def prf(TP, FP, FN):
        pr = TP / max(TP + FP, 1)
        rc = TP / max(TP + FN, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-12)
        return [round(pr, 3), round(rc, 3), round(f1, 3)]

    auc = float(roc_auc_score(np.concatenate(auc_t), np.concatenate(auc_p)))
    line1 = (f"[{tag} @ NATIVE (H,W)] NMAE={np.mean(nmaes):.4f} | Pear={np.mean(pears):.4f} | "
             f"R2={np.mean(r2s):.3f} | PSNR={np.mean(psnrs):.2f}dB | SSIM={np.mean(ssims):.3f} | AUC={auc:.3f}")
    line2 = f"  Hotspot P/R/F1 = {prf(TP_h, FP_h, FN_h)} | Top-1% P/R/F1 = {prf(TP_1, FP_1, FN_1)} ({time.time()-t0:.0f}s)"
    print(line1, flush=True)
    print(line2, flush=True)
    with open(REPORT, "a") as f:
        f.write(line1 + "\n" + line2 + "\n")


def main():
    assert torch.cuda.is_available(), "CUDA GPU not detected!"
    dev = "cuda"
    txt = open(os.path.join(PROC_DIR, "names_full.txt")).read()
    tr_t, te_t = txt.split("\n---\n")
    tr_names = tr_t.strip().split("\n")
    te_names = te_t.strip().split("\n")
    NTR = len(tr_names)

    X4_te = np.load(os.path.join(PROC_DIR, "X4_te.npy"))
    Y_te = np.load(os.path.join(PROC_DIR, "Y_te.npy"))
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"), mmap_mode="r")
    RAILS = np.load(os.path.join(PROC_DIR, "def_rails_all.npy"))

    # 1) Full Baseline (03)
    ckpt03 = os.path.join(OUT_DIR, "full_pdnnet_s0.pt")
    if os.path.exists(ckpt03):
        ds03 = m03.CircuitNetFullDataset(X4_te, Y_te, PT, RAILS, offset=NTR)
        ld03 = DataLoader(ds03, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
        net03 = m03.FullDualBranchPDNNet(c=32).to(dev)
        net03.load_state_dict(torch.load(ckpt03, map_location=dev))
        P03 = m03.evaluate(net03, ld03, dev)
        eval_at_native("Full Baseline s0", P03, te_names)

    # 2) Full Novelty (04)
    ckpt04 = os.path.join(OUT_DIR, "novelty_film_peak_s0.pt")
    if os.path.exists(ckpt04):
        ds04 = m04.CircuitNetNoveltyDataset(X4_te, Y_te, PT, RAILS, offset=NTR)
        ld04 = DataLoader(ds04, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
        net04 = m04.NoveltyFiLMPDNNet(c=32).to(dev)
        net04.load_state_dict(torch.load(ckpt04, map_location=dev))
        P04 = m04.evaluate(net04, ld04, dev)
        eval_at_native("Full Novelty s0", P04, te_names)


if __name__ == "__main__":
    main()
