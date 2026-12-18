"""
Dr. Fahd Paper Tasks #3 & #4: FLOPs, Inference Time, Peak VRAM & Statistical Significance Tests
Runs in ~3-5 minutes using ALREADY-TRAINED checkpoints (zero retraining!).
Outputs: U:\Laiba\CircuitNet_Local\outputs\paper_flops_and_sigtest.txt

Run on RTX 5080 PC:
  .\venv\Scripts\python.exe 08_flops_timing_and_sigtest.py
"""
import os
import sys
import time
from importlib import import_module
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
m03 = import_module("03_train_full_pdnnet")
m04 = import_module("04_train_novelty_film_peak")

BASE_DIR = r"U:\Laiba\CircuitNet_Local"
DECOMP_IR = os.path.join(BASE_DIR, "decompressed", "IR_drop")
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
REPORT = os.path.join(OUT_DIR, "paper_flops_and_sigtest.txt")


def write_line(s):
    print(s, flush=True)
    with open(REPORT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def count_flops_exact(model, sample_inputs):
    """Exact MACs/FLOPs counter via PyTorch forward hooks (Conv2d, Conv3d, ConvTranspose2d, Linear)."""
    flops = [0]
    hooks = []

    def hook_conv2d(mod, inp, out):
        _, c_out, h_out, w_out = out.shape
        kh, kw = mod.kernel_size
        c_in = mod.in_channels // mod.groups
        # 2 * MACs (multiply + add) per output element
        flops[0] += 2 * c_out * h_out * w_out * c_in * kh * kw

    def hook_conv3d(mod, inp, out):
        _, c_out, d_out, h_out, w_out = out.shape
        kd, kh, kw = mod.kernel_size
        c_in = mod.in_channels // mod.groups
        flops[0] += 2 * c_out * d_out * h_out * w_out * c_in * kd * kh * kw

    def hook_convt2d(mod, inp, out):
        _, c_in, h_in, w_in = inp[0].shape
        kh, kw = mod.kernel_size
        c_out = mod.out_channels // mod.groups
        flops[0] += 2 * c_in * h_in * w_in * c_out * kh * kw

    def hook_linear(mod, inp, out):
        n_elems = out.numel() // out.shape[-1]
        flops[0] += 2 * n_elems * mod.in_features * mod.out_features

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(hook_conv2d))
        elif isinstance(mod, nn.Conv3d):
            hooks.append(mod.register_forward_hook(hook_conv3d))
        elif isinstance(mod, nn.ConvTranspose2d):
            hooks.append(mod.register_forward_hook(hook_convt2d))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(hook_linear))

    model.eval()
    with torch.no_grad():
        model(*sample_inputs)
    for h in hooks:
        h.remove()

    # Add SparsePDNGridGNN scatter_add edge aggregation FLOPs: 2 * E * F per layer (2 layers)
    # 64x64 4-neighbor grid has E = 16,128 directed edges
    E = 16128
    flops[0] += 2 * E * 14 + 2 * E * 64
    return flops[0] / 1e9  # GFLOPs


def benchmark_model(name, model, sample_inputs, n_warmup=30, n_runs=200):
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    gflops = count_flops_exact(model, sample_inputs)

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_warmup):
            _ = model(*sample_inputs)
    torch.cuda.synchronize()

    times_ms = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(*sample_inputs)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    mean_ms = float(np.mean(times_ms))
    std_ms = float(np.std(times_ms))
    write_line(
        f"{name:34s} | Params: {params/1e6:5.2f}M | GFLOPs: {gflops:6.2f} | "
        f"Latency: {mean_ms:5.2f} +/- {std_ms:4.2f} ms/chip | Peak VRAM: {peak_mb:6.1f} MB"
    )
    return params, gflops, mean_ms


def per_chip_nmae_256(yt, yp):
    return np.abs(yt - yp).mean(axis=1) / (yt.max(axis=1) - yt.min(axis=1))


def per_chip_nmae_native(preds_256, te_names):
    span = np.log10(50.0) + 6.0
    out = np.zeros(len(te_names), dtype=np.float64)
    for k, name in enumerate(te_names):
        a = np.clip(np.squeeze(np.load(os.path.join(DECOMP_IR, name))), 1e-6, 50.0)
        gt = ((np.log10(a) + 6.0) / span).astype(np.float32)
        pr = cv2.resize(preds_256[k, 0], (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        rng = float(gt.max() - gt.min())
        out[k] = float(np.abs(gt - pr).mean() / rng) if rng > 1e-12 else 0.0
    return out


def report_sig(label, base_arr, nov_arr):
    diff = base_arr - nov_arr  # positive = novelty has lower (better) NMAE
    mean_b, mean_n = float(base_arr.mean()), float(nov_arr.mean())
    mean_d = float(diff.mean())
    se_d = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    ci_lo, ci_hi = mean_d - 1.96 * se_d, mean_d + 1.96 * se_d
    t_stat, p_t = stats.ttest_rel(base_arr, nov_arr)
    w_stat, p_w = stats.wilcoxon(base_arr, nov_arr)
    win_rate = 100.0 * float((nov_arr < base_arr).mean())
    write_line(f"\n--- {label} (N={len(diff)} test chips) ---")
    write_line(f"  Baseline mean NMAE : {mean_b:.5f}")
    write_line(f"  Novelty  mean NMAE : {mean_n:.5f}")
    write_line(f"  Improvement (B - N): +{mean_d:.5f} (95% CI: [+{ci_lo:.5f}, +{ci_hi:.5f}])")
    write_line(f"  Chip-level win rate: {win_rate:.1f}% of test chips improved")
    write_line(f"  Paired t-test      : t = {t_stat:.3f}, p = {p_t:.3e}")
    write_line(f"  Wilcoxon test      : W = {w_stat:.0f}, p = {p_w:.3e}")


def main():
    assert torch.cuda.is_available(), "CUDA GPU not detected!"
    dev = "cuda"
    if os.path.exists(REPORT):
        os.remove(REPORT)

    write_line(f"=== DR. FAHD PAPER TASKS #3 & #4 REPORT ({torch.cuda.get_device_name(0)}) ===")
    write_line("\n[TASK 3] PARAMETERS, GFLOPs, INFERENCE LATENCY & PEAK VRAM (Batch Size = 1, 256x256)")

    # Dummy batch=1 inputs on GPU for exact timing & FLOPs
    x4_1 = torch.randn(1, 4, 256, 256, device=dev)
    rl2_1 = torch.ones(1, 2, 256, 256, device=dev)
    pdn3_1 = torch.ones(1, 3, 256, 256, device=dev)
    pt_1 = torch.randn(1, 20, 256, 256, device=dev)

    net03 = m03.FullDualBranchPDNNet(c=32).to(dev)
    net04 = m04.NoveltyFiLMPDNNet(c=32).to(dev)
    benchmark_model("03 Full Baseline (Late Concat)", net03, (x4_1, rl2_1, pt_1))
    benchmark_model("04 Lightweight Novelty (FiLM)", net04, (x4_1, pdn3_1, pt_1))

    # Reference: compare size ratio vs PDNNet (17.1M params reported in IEEE TCAD 2025)
    p04 = sum(p.numel() for p in net04.parameters())
    write_line(f"  -> Parameter reduction vs PDNNet (17.1M): {17.1e6 / p04:.2f}x smaller")

    write_line("\n[TASK 4] STATISTICAL SIGNIFICANCE TESTS ON NMAE GAIN (3,164 Unseen Test Chips)")
    txt = open(os.path.join(PROC_DIR, "names_full.txt")).read()
    tr_t, te_t = txt.split("\n---\n")
    NTR = len(tr_t.strip().split("\n"))
    te_names = te_t.strip().split("\n")

    X4_te = np.load(os.path.join(PROC_DIR, "X4_te.npy"))
    Y_te = np.load(os.path.join(PROC_DIR, "Y_te.npy"))
    PT = np.load(os.path.join(PROC_DIR, "power_t_all.npy"), mmap_mode="r")
    RAILS = np.load(os.path.join(PROC_DIR, "def_rails_all.npy"))
    yt = Y_te.reshape(len(Y_te), -1).astype(np.float32)

    # Evaluate seed=0 paired per-chip NMAE (256x256 and Native HxW)
    ds03 = m03.CircuitNetFullDataset(X4_te, Y_te, PT, RAILS, offset=NTR)
    ld03 = DataLoader(ds03, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    net03.load_state_dict(torch.load(os.path.join(OUT_DIR, "full_pdnnet_s0.pt"), map_location=dev))
    P03_s0 = m03.evaluate(net03, ld03, dev)

    ds04 = m04.CircuitNetNoveltyDataset(X4_te, Y_te, PT, RAILS, offset=NTR)
    ld04 = DataLoader(ds04, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
    net04.load_state_dict(torch.load(os.path.join(OUT_DIR, "novelty_film_peak_s0.pt"), map_location=dev))
    P04_s0 = m04.evaluate(net04, ld04, dev)

    nmae03_256 = per_chip_nmae_256(yt, P03_s0.reshape(len(P03_s0), -1))
    nmae04_256 = per_chip_nmae_256(yt, P04_s0.reshape(len(P04_s0), -1))
    report_sig("Seed 0 Paired Test @ 256x256 (03 Baseline vs 04 Novelty)", nmae03_256, nmae04_256)

    # Multi-seed ensemble / average per-chip NMAE across converged seeds (03: s0,s2,s4 vs 04: s0..s4)
    b_chips = []
    for s in [0, 2, 4]:
        p = os.path.join(OUT_DIR, f"full_pdnnet_s{s}.pt")
        if os.path.exists(p):
            net03.load_state_dict(torch.load(p, map_location=dev))
            P = m03.evaluate(net03, ld03, dev)
            b_chips.append(per_chip_nmae_256(yt, P.reshape(len(P), -1)))
    n_chips = []
    for s in [0, 1, 2, 3, 4]:
        p = os.path.join(OUT_DIR, f"novelty_film_peak_s{s}.pt")
        if os.path.exists(p):
            net04.load_state_dict(torch.load(p, map_location=dev))
            P = m04.evaluate(net04, ld04, dev)
            n_chips.append(per_chip_nmae_256(yt, P.reshape(len(P), -1)))

    if b_chips and n_chips:
        b_mean_chip = np.mean(b_chips, axis=0)
        n_mean_chip = np.mean(n_chips, axis=0)
        report_sig(
            f"Multi-Seed Mean Per-Chip Test @ 256x256 (03 [{len(b_chips)} conv seeds] vs 04 [{len(n_chips)} seeds])",
            b_mean_chip, n_mean_chip
        )
        # Seed-level Welch's t-test
        b_seed_means = [float(a.mean()) for a in b_chips]
        n_seed_means = [float(a.mean()) for a in n_chips]
        ts, ps = stats.ttest_ind(b_seed_means, n_seed_means, equal_var=False)
        write_line(f"\n--- Seed-Level Welch's t-test ---")
        write_line(f"  03 converged seeds ({len(b_seed_means)}): {[round(x, 5) for x in b_seed_means]}")
        write_line(f"  04 novelty   seeds ({len(n_seed_means)}): {[round(x, 5) for x in n_seed_means]}")
        write_line(f"  Welch t = {ts:.3f}, p = {ps:.3e}")

    # Native (H, W) paired significance test (seed 0)
    nmae03_nat = per_chip_nmae_native(P03_s0, te_names)
    nmae04_nat = per_chip_nmae_native(P04_s0, te_names)
    report_sig("Seed 0 Paired Test @ NATIVE (H,W) (03 Baseline vs 04 Novelty)", nmae03_nat, nmae04_nat)

    write_line(f"\nReport saved to: {REPORT}")


if __name__ == "__main__":
    main()
