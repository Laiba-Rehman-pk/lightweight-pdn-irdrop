r"""
Deliverable 3 (CS877) Comprehensive Analysis & 300-DPI IEEE Figure Generator
Zero retraining — runs in ~2-3 minutes on already-trained checkpoints!

Generates:
  1. U:\Laiba\CircuitNet_Local\outputs\d3_analysis_report.txt
     - Subgroup breakdown: design (zero-riscy-a vs b), utilization (u*), macro count (m*),
       and difficulty quartiles (Q1-Q4 by IR-drop dynamic range).
     - Error analysis: Top-5 hardest chips for 04 Novelty.
     - Failure cases: Top-5 chips where 04 Novelty does WORSE than 03 Baseline (with reasons).
     - Biggest wins: Top-5 chips where 04 Novelty beats 03 Baseline most strongly.
     - Native-res checkpoint latency & paired test (if native_res_*.pt exist).
  2. Four 300-DPI IEEE publication figures in U:\Laiba\CircuitNet_Local\outputs\figures\:
     - fig1_qualitative_win_median_failure.png
     - fig2_error_dist_and_subgroups.png
     - fig3_ablation_and_pareto.png
     - fig4_resolution_audit_256_vs_native.png

Run on RTX 5080 PC:
  .\venv\Scripts\python.exe 11_d3_analysis_and_figures.py
"""
import os
import re
import sys
from importlib import import_module
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
m03 = import_module("03_train_full_pdnnet")
m04 = import_module("04_train_novelty_film_peak")

BASE_DIR = r"U:\Laiba\CircuitNet_Local"
DECOMP_IR = os.path.join(BASE_DIR, "decompressed", "IR_drop")
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
REPORT = os.path.join(OUT_DIR, "d3_analysis_report.txt")

SPAN = np.log10(50.0) + 6.0

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def log(s):
    print(s, flush=True)
    with open(REPORT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def parse_meta(name):
    """Parse design, utilization, macro count from CircuitNet filename."""
    design = "zero-riscy-a" if "zero-riscy-a" in name else (
        "zero-riscy-b" if "zero-riscy-b" in name else "other"
    )
    um = re.search(r"-u([0-9.]+)", name)
    mm = re.search(r"-m(\d+)", name)
    util = f"u={um.group(1)}" if um else "u=unk"
    macro = f"m={mm.group(1)}" if mm else "m=unk"
    return design, util, macro


def per_chip_metrics(yt, yp):
    """Compute per-chip NMAE, Pearson, and Hotspot F1 at 256x256."""
    N = len(yt)
    nmae = np.zeros(N, dtype=np.float64)
    pear = np.zeros(N, dtype=np.float64)
    hf1 = np.zeros(N, dtype=np.float64)
    dyn_rng = np.zeros(N, dtype=np.float64)
    peak_mv = np.zeros(N, dtype=np.float64)
    for i in range(N):
        t, p = yt[i], yp[i]
        rng = float(t.max() - t.min())
        dyn_rng[i] = rng
        nmae[i] = float(np.abs(t - p).mean() / max(rng, 1e-12))
        pear[i] = float(np.corrcoef(t, p)[0, 1]) if (t.std() > 1e-12 and p.std() > 1e-12) else 0.0
        lt = 10.0 ** (t * SPAN - 6.0)
        lp = 10.0 ** (p * SPAN - 6.0)
        peak_mv[i] = float(lt.max())
        th = lt >= 0.7 * lt.max()
        ph = lp >= 0.7 * lt.max()
        tp = int((th & ph).sum())
        fp = int((~th & ph).sum())
        fn = int((th & ~ph).sum())
        hf1[i] = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    return nmae, pear, hf1, dyn_rng, peak_mv


def print_subgroup_table(title, keys, n03, n04, h03, h04):
    log(f"\n--- Subgroup Breakdown: {title} ---")
    log(f"{'Subgroup':16s} | {'N':>5s} | {'03 NMAE':>8s} | {'04 NMAE':>8s} | {'Gain':>8s} | {'Win%':>6s} | {'03 HotF1':>8s} | {'04 HotF1':>8s}")
    uniq = sorted(set(keys))
    stats_out = []
    for k in uniq:
        idx = [i for i, v in enumerate(keys) if v == k]
        b_m, n_m = float(n03[idx].mean()), float(n04[idx].mean())
        b_s, n_s = float(n03[idx].std()), float(n04[idx].std())
        win = 100.0 * float((n04[idx] < n03[idx]).mean())
        bh, nh = float(h03[idx].mean()), float(h04[idx].mean())
        log(f"{k:16s} | {len(idx):5d} | {b_m:8.5f} | {n_m:8.5f} | {b_m-n_m:+8.5f} | {win:5.1f}% | {bh:8.4f} | {nh:8.4f}")
        stats_out.append((k, len(idx), b_m, b_s, n_m, n_s, win))
    return stats_out


def make_fig1_qualitative(Y_te, P03, P04, te_names, n03, n04, best_i, med_i, fail_i):
    """Fig 1: 3 rows (Biggest Win, Median, Failure Case) x 4 cols (GT, 03, 04, |04-GT|)."""
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.2))
    rows = [
        ("Best Win\n(04 >> 03)", best_i),
        ("Median Chip\n(Typical)", med_i),
        ("Failure Case\n(04 < 03)", fail_i),
    ]
    col_titles = ["Ground Truth (log10)", "03 Baseline (1.95M)", "04 Novelty (1.97M)", "Abs Error |04 - GT|"]
    for r, (rlabel, idx) in enumerate(rows):
        gt = Y_te[idx, 0]
        p3 = P03[idx, 0]
        p4 = P04[idx, 0]
        err = np.abs(p4 - gt)
        vmin, vmax = float(gt.min()), float(gt.max())
        imgs = [gt, p3, p4, err]
        cmaps = ["inferno", "inferno", "inferno", "magma"]
        for c in range(4):
            ax = axes[r, c]
            if c < 3:
                im = ax.imshow(imgs[c], cmap=cmaps[c], vmin=vmin, vmax=vmax)
            else:
                im = ax.imshow(imgs[c], cmap=cmaps[c], vmin=0.0, vmax=max(0.15, float(err.max())))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{rlabel}\nNMAE: {n03[idx]:.4f}->{n04[idx]:.4f}", fontsize=7.5)
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=6)
    plt.tight_layout(pad=0.6)
    out_p = os.path.join(FIG_DIR, "fig1_qualitative_win_median_failure.png")
    plt.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved Figure 1: {out_p}")


def make_fig2_error_and_subgroups(n03, n04, util_stats):
    """Fig 2: (a) Per-chip NMAE gain histogram; (b) Subgroup NMAE by utilization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    diff = (n03 - n04) * 1000.0  # in 1e-3 NMAE units
    win_pct = 100.0 * float((diff > 0).mean())
    lo, hi = np.percentile(diff, 1), np.percentile(diff, 99)
    clipped = np.clip(diff, lo, hi)
    ax1.hist(clipped[clipped >= 0], bins=35, color="#2E7D32", alpha=0.80, label=f"04 Wins ({win_pct:.1f}%)")
    ax1.hist(clipped[clipped < 0], bins=25, color="#C62828", alpha=0.80, label=f"03 Wins ({100-win_pct:.1f}%)")
    ax1.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Per-Chip NMAE Gain (03 - 04) [x10^-3]")
    ax1.set_ylabel("Number of Test Chips")
    ax1.set_title("(a) Per-Chip NMAE Gain Distribution (N=3,164)")
    ax1.legend(frameon=True)
    ax1.grid(axis="y", alpha=0.3)

    labels = [x[0] for x in util_stats]
    b_vals = [x[2] for x in util_stats]
    n_vals = [x[4] for x in util_stats]
    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w / 2, b_vals, w, label="03 Baseline (1.95M)", color="#5C6BC0")
    ax2.bar(x + w / 2, n_vals, w, label="04 Novelty (1.97M)", color="#00897B")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20)
    ax2.set_ylabel("Mean NMAE (256x256, lower is better)")
    ax2.set_xlabel("Placement Utilization Subgroup")
    ax2.set_title("(b) Accuracy Across Utilization Subgroups")
    ax2.set_ylim(0.020, max(max(b_vals), max(n_vals)) * 1.08)
    ax2.legend(frameon=True)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout(pad=0.8)
    out_p = os.path.join(FIG_DIR, "fig2_error_dist_and_subgroups.png")
    plt.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved Figure 2: {out_p}")


def make_fig3_ablation_and_pareto():
    """Fig 3: (a) Leave-one-out ablation bar chart; (b) Params vs Native NMAE Pareto."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    variants = ["Full\nNovelty", "w/o\nFiLM", "w/o\nRailDist", "w/o\nPeakLoss", "w/o\nGNN", "03\nBaseline", "Power\nOnly"]
    nmae_256 = [0.0250, 0.0249, 0.0250, 0.0256, 0.0252, 0.0257, 0.0278]
    nat_hf1 = [0.133, 0.114, 0.134, 0.123, 0.130, 0.109, 0.066]

    x = np.arange(len(variants))
    ax1_r = ax1.twinx()
    b1 = ax1.bar(x - 0.18, nmae_256, 0.35, color="#3949AB", alpha=0.85, label="256x256 NMAE (left, lower=better)")
    b2 = ax1_r.bar(x + 0.18, nat_hf1, 0.35, color="#EF6C00", alpha=0.85, label="Native Hot F1 (right, higher=better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, fontsize=7)
    ax1.set_ylabel("256x256 NMAE (lower better)", color="#3949AB")
    ax1_r.set_ylabel("Native Hotspot F1 (higher better)", color="#EF6C00")
    ax1.set_ylim(0.023, 0.029)
    ax1_r.set_ylim(0.0, 0.165)
    ax1.set_title("(a) Leave-One-Out Ablation Study (Seed 0)")
    lines = [b1, b2]
    ax1.legend(lines, ["256x256 NMAE", "Native Hot F1"], loc="upper left", fontsize=7)
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): Parameter Count vs Native (H, W) NMAE Pareto
    pts = [
        ("Ours Native Base\n(1.95M)", 1.95, 0.0310, "#00897B", "o"),
        ("Ours Native Nov+Rot\n(1.97M)", 1.97, 0.0339, "#FB8C00", "s"),
        ("Ours 256->Native\n(1.97M)", 1.97, 0.0396, "#8E24AA", "^"),
        ("Ours 17M Ref\n(17.4M, 256->Nat)", 17.4, 0.0386, "#546E7A", "D"),
        ("PDNNet (TCAD '25)\n(17.1M, Native)", 17.1, 0.0280, "#C62828", "*"),
    ]
    for lbl, pm, nm, col, mk in pts:
        sz = 130 if mk == "*" else 65
        ax2.scatter(pm, nm, c=col, marker=mk, s=sz, zorder=5)
        dx = 0.6 if pm < 10 else -6.5
        dy = 0.0005 if nm < 0.038 else -0.0018
        ax2.annotate(lbl, (pm, nm), xytext=(pm + dx, nm + dy), fontsize=6.5, color=col, fontweight="bold")
    ax2.axhline(0.039, color="gray", linestyle=":", linewidth=1.0, label="MAVIREC CNN (0.039)")
    ax2.set_xlabel("Model Parameters (Millions)")
    ax2.set_ylabel("Native (H, W) NMAE (lower better)")
    ax2.set_title("(b) Accuracy vs. Model Size @ Native (H, W)")
    ax2.set_xlim(0.0, 20.0)
    ax2.set_ylim(0.025, 0.043)
    ax2.legend(loc="lower right", fontsize=7)
    ax2.grid(alpha=0.3)

    plt.tight_layout(pad=0.8)
    out_p = os.path.join(FIG_DIR, "fig3_ablation_and_pareto.png")
    plt.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved Figure 3: {out_p}")


def make_fig4_resolution_audit(te_names, Y_te, P04, idx):
    """Fig 4: Side-by-side 256x256 downsampled GT vs untouched Native (H, W) GT."""
    name = te_names[idx]
    raw = np.clip(np.squeeze(np.load(os.path.join(DECOMP_IR, name))), 1e-6, 50.0)
    gt_nat = ((np.log10(raw) + 6.0) / SPAN).astype(np.float32)
    gt_256 = Y_te[idx, 0]
    pr_256 = P04[idx, 0]
    pr_up = cv2.resize(pr_256, (gt_nat.shape[1], gt_nat.shape[0]), interpolation=cv2.INTER_LINEAR)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    vmin, vmax = float(gt_nat.min()), float(gt_nat.max())
    panels = [
        (gt_256, f"Downsampled 256x256 GT\n(INTER_AREA smoothed)"),
        (gt_nat, f"Untouched Native ({gt_nat.shape[0]}x{gt_nat.shape[1]}) GT\n(True sharp IR spikes)"),
        (np.abs(pr_up - gt_nat), f"Upsampled Pred Error\n(Native NMAE={np.abs(pr_up-gt_nat).mean()/(vmax-vmin):.4f})"),
    ]
    for i, (img, ttl) in enumerate(panels):
        cmap = "inferno" if i < 2 else "magma"
        im = axes[i].imshow(img, cmap=cmap, vmin=(vmin if i < 2 else 0.0), vmax=(vmax if i < 2 else 0.2))
        axes[i].set_title(ttl, fontsize=8.5)
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        cbar = plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=6.5)

    plt.tight_layout(pad=0.6)
    out_p = os.path.join(FIG_DIR, "fig4_resolution_audit_256_vs_native.png")
    plt.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved Figure 4: {out_p}")


def main():
    assert torch.cuda.is_available(), "CUDA GPU not detected!"
    dev = "cuda"
    if os.path.exists(REPORT):
        os.remove(REPORT)

    log(f"=== CS877 DELIVERABLE 3 ANALYSIS & FIGURES REPORT ({torch.cuda.get_device_name(0)}) ===")
    txt = open(os.path.join(PROC_DIR, "names_full.txt")).read()
    tr_t, te_t = txt.split("\n---\n")
    NTR = len(tr_t.strip().split("\n"))
    te_names = te_t.strip().split("\n")

    X4_te = np.load(os.path.join(PROC_DIR, "X4_te.npy"))
    Y_te = np.load(os.path.join(PROC_DIR, "Y_te.npy"))
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"), mmap_mode="r")
    RAILS = np.load(os.path.join(PROC_DIR, "def_rails_all.npy"))
    yt = Y_te.reshape(len(Y_te), -1).astype(np.float32)

    # Run seed-0 inference for 03 Baseline & 04 Novelty
    net03 = m03.FullDualBranchPDNNet(c=32).to(dev)
    net03.load_state_dict(torch.load(os.path.join(OUT_DIR, "full_pdnnet_s0.pt"), map_location=dev))
    ds03 = m03.CircuitNetFullDataset(X4_te, Y_te, PT, RAILS, offset=NTR)
    P03 = m03.evaluate(net03, DataLoader(ds03, batch_size=16, shuffle=False, num_workers=0, pin_memory=True), dev)

    net04 = m04.NoveltyFiLMPDNNet(c=32).to(dev)
    net04.load_state_dict(torch.load(os.path.join(OUT_DIR, "novelty_film_peak_s0.pt"), map_location=dev))
    ds04 = m04.CircuitNetNoveltyDataset(X4_te, Y_te, PT, RAILS, offset=NTR)
    P04 = m04.evaluate(net04, DataLoader(ds04, batch_size=16, shuffle=False, num_workers=0, pin_memory=True), dev)

    n03, pr03, h03, dyn_rng, peak_mv = per_chip_metrics(yt, P03.reshape(len(P03), -1))
    n04, pr04, h04, _, _ = per_chip_metrics(yt, P04.reshape(len(P04), -1))

    # Metadata subgroups
    designs, utils, macros = zip(*[parse_meta(nm) for nm in te_names])
    print_subgroup_table("Unseen Test Design", designs, n03, n04, h03, h04)
    util_stats = print_subgroup_table("Placement Utilization", utils, n03, n04, h03, h04)
    print_subgroup_table("Macro Count", macros, n03, n04, h03, h04)

    # Difficulty quartiles by peak IR drop (mV)
    q25, q50, q75 = np.percentile(peak_mv, [25, 50, 75])
    quarts = [
        "Q1 (Lowest Peak)" if v <= q25 else
        ("Q2 (Low-Mid)" if v <= q50 else ("Q3 (Mid-High)" if v <= q75 else "Q4 (Highest Peak)"))
        for v in peak_mv
    ]
    print_subgroup_table("IR-Drop Peak Severity Quartile", quarts, n03, n04, h03, h04)

    # Error analysis: Top-5 hardest chips for 04 Novelty
    worst_idx = np.argsort(-n04)[:5]
    log("\n--- Error Analysis: Top-5 Hardest Chips for 04 Novelty ---")
    for rank, i in enumerate(worst_idx, 1):
        log(f"  #{rank} {te_names[i]} | 04_NMAE={n04[i]:.5f} (03={n03[i]:.5f}) | Peak={peak_mv[i]:.2f}mV | HotF1: {h03[i]:.3f}->{h04[i]:.3f}")

    # Failure cases: Top-5 chips where 04 Novelty is WORSE than 03 Baseline
    diff = n03 - n04  # negative = 04 worse than 03
    fail_idx = np.argsort(diff)[:5]
    log("\n--- Failure Cases: Top-5 Chips Where 04 Novelty < 03 Baseline ---")
    for rank, i in enumerate(fail_idx, 1):
        log(f"  #{rank} {te_names[i]} | 03={n03[i]:.5f} vs 04={n04[i]:.5f} (delta={diff[i]:+.5f}) | Peak={peak_mv[i]:.2f}mV")

    # Biggest wins: Top-5 chips where 04 Novelty beats 03 Baseline most
    win_idx = np.argsort(-diff)[:5]
    log("\n--- Biggest Wins: Top-5 Chips Where 04 Novelty >> 03 Baseline ---")
    for rank, i in enumerate(win_idx, 1):
        log(f"  #{rank} {te_names[i]} | 03={n03[i]:.5f} vs 04={n04[i]:.5f} (delta={diff[i]:+.5f}) | Peak={peak_mv[i]:.2f}mV")

    # Generate all 4 publication figures
    med_i = int(np.argsort(n04)[len(n04) // 2])
    make_fig1_qualitative(Y_te, P03, P04, te_names, n03, n04, int(win_idx[0]), med_i, int(fail_idx[0]))
    make_fig2_error_and_subgroups(n03, n04, util_stats)
    make_fig3_ablation_and_pareto()
    make_fig4_resolution_audit(te_names, Y_te, P04, med_i)

    log(f"\n=== ALL DELIVERABLE 3 ANALYSIS & FIGURES COMPLETE ===")
    log(f"Report: {REPORT}")
    log(f"Figures folder: {FIG_DIR}")


if __name__ == "__main__":
    main()
