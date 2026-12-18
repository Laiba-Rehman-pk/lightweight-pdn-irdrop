# Lightweight Physics-Informed PDN-Aware GNN-CNN for Dynamic IR Drop Prediction

Official reproducibility repository for **CS877 (AI & ML) Deliverable 3** (*NUST SEECS*), implementing a lightweight (`~1.97M` parameters, **8.66× smaller** than 17.1M PDNNet) physics-informed GNN-CNN with **28nm metal-layer conductance (`1/R`)**, **multi-scale bounded FiLM gating**, **native-resolution `(H, W)` training**, and **distribution-free Split Conformal signoff verification** on the full **CircuitNet-N28** benchmark (`7,078` train / `3,164` unseen test chips).

---

## 1. Environment Setup

Tested on Windows 11, Python 3.12, NVIDIA GeForce RTX 5080 (16 GB VRAM), 128 GB RAM:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Set `BASE_DIR` in the scripts to your local CircuitNet-N28 folder (default: `U:\Laiba\CircuitNet_Local`) containing `IR_drop_features/` and `place-DEF/`.

---

## 2. Data Preprocessing

1. **Full CircuitNet-N28 `log10` labels, `power_t`, & binary `M5-M9` DEF rails (`10,242` chips):**
   ```powershell
   .\venv\Scripts\python.exe 02_preprocess_full.py
   ```
2. **Real 28nm metal-layer conductance (`G = width / R_sheet`, `M5-M9` + via junctions):**
   ```powershell
   .\venv\Scripts\python.exe 13_parse_def_conductance.py
   ```

---

## 3. Exact Commands to Regenerate Every Table and Figure

All raw experiment logs and generated 300-DPI figures are stored in [`results/`](results/).

| Report Item | Description | Exact Command to Regenerate | Raw Result File |
|---|---|---|---|
| **Table I** | Main Multi-Seed Results @ `256x256` (`03` Baseline vs. `04` Lightweight Novelty, 5 seeds `0..4`) | `.\venv\Scripts\python.exe 03_train_full_pdnnet.py --seed <0..4>`<br>`.\venv\Scripts\python.exe 04_train_novelty_film_peak.py --seed <0..4>` | `results/train_log_full_pdnnet.txt`<br>`results/train_log_novelty_film_peak.txt` |
| **Table II** | Compute Cost (Params, GFLOPs, Latency, Peak VRAM) & Statistical Significance (`t`-test, Wilcoxon, Welch's `t`-test) | `.\venv\Scripts\python.exe 08_flops_timing_and_sigtest.py` | `results/paper_flops_and_sigtest.txt` |
| **Table III** | Native-Resolution `(H, W)` Comparison vs. PDNNet (TCAD '25) & MAVIREC (Baseline, Naive `rot90` Failure, Clean Novelty, & 3-Seed Conductance `1/R` Physics) | `.\venv\Scripts\python.exe 05_eval_native_res.py`<br>`.\venv\Scripts\python.exe 10_native_res_train.py --mode baseline --seed 0`<br>`.\venv\Scripts\python.exe 10_native_res_train.py --mode novelty --seed 0`<br>`.\venv\Scripts\python.exe 10_native_res_train.py --mode novelty_clean --seed 0`<br>`.\venv\Scripts\python.exe 14_train_conductance_native.py --seeds 0 1 2` | `results/native_res_eval.txt`<br>`results/train_log_native_res.txt`<br>`results/train_log_conductance_native.txt` |
| **Table IV** | Leave-One-Out Ablation Study (`no_film`, `no_raildist`, `no_peakloss`, `no_gnn`, `power_only`) | `.\venv\Scripts\python.exe 09_ablation_suite_fast_ram.py --variant all --seed 0` | `results/train_log_ablations.txt` |
| **Table V** | Subgroup Analysis (Design, Utilization, Macro Count, Severity Quartiles), Error Analysis & Failure Cases | `.\venv\Scripts\python.exe 11_d3_analysis_and_figures.py` | `results/d3_analysis_report.txt` |
| **Table VI** | 5-Seed Ensemble, Uncertainty Calibration (`r=0.812`), & Split Conformal Signoff-Safe Verification | `.\venv\Scripts\python.exe 12_conformal_signoff_verification.py` | `results/conformal_signoff_report.txt` |
| **Scaling Ref** | `17.4M` Parameter Scaling Reference (Unregularized vs. Regularized GroupNorm+D4) | `.\venv\Scripts\python.exe 06_upgradeB_cell_pdnnet_17m.py --seed 0`<br>`.\venv\Scripts\python.exe 07_upgradeB_17m_fixed.py --seed 0` | `results/train_log_upgradeB_17m.txt`<br>`results/train_log_17m_fixed.txt` |
| **Figures 1–4** | Qualitative Win/Median/Failure Maps, Error & Subgroup Plots, Ablation & Pareto Plot, `256x256` vs. Native `(H, W)` Audit | `.\venv\Scripts\python.exe 11_d3_analysis_and_figures.py` | `results/figures/fig1_*.png` .. `fig4_*.png` |
| **Figure 5** | Uncertainty Calibration, Conformal Selective Signoff Curve, & Pixel Uncertainty Map | `.\venv\Scripts\python.exe 12_conformal_signoff_verification.py` | `results/figures/fig5_conformal_signoff_verification.png` |
| **Figure 6** | 5-Seed Training Stability & Native `(H, W)` Gain from 28nm `1/R` Conductance Physics | `python 15_plot_stability_and_conductance.py` | `results/figures/fig6_stability_and_conductance.png` |

---

## 4. Repository Structure

```text
├── 02_preprocess_full.py                 # Full 10,242-chip CircuitNet-N28 preprocessing
├── 03_train_full_pdnnet.py               # 1.95M Lightweight PDNNet baseline (late concat)
├── 04_train_novelty_film_peak.py         # 1.97M Multi-scale FiLM + RailDist + Peak Loss
├── 05_eval_native_res.py                 # Native (H, W) resolution audit of 256x256 models
├── 06_upgradeB_cell_pdnnet_17m.py        # 17.4M unregularized reference (negative result)
├── 07_upgradeB_17m_fixed.py              # 17.4M GroupNorm + D4 + Dropout scaling reference
├── 08_flops_timing_and_sigtest.py        # FLOPs, latency, VRAM, & statistical significance tests
├── 09_ablation_suite_fast_ram.py         # 5 leave-one-out ablations (fast RAM-loaded)
├── 10_native_res_train.py                # Native (H, W) resolution training (baseline/novelty/clean)
├── 11_d3_analysis_and_figures.py         # Subgroups, error/failure analysis, & Figures 1-4
├── 12_conformal_signoff_verification.py  # 5-seed ensemble, UQ calibration, Conformal Signoff & Fig 5
├── 13_parse_def_conductance.py           # 28nm M5-M9 metal-layer conductance (width / R_sheet) parser
├── 14_train_conductance_native.py        # Anisotropic 1/R Conductance GNN @ Native (H, W)
├── requirements.txt
├── .gitignore
└── results/                              # Raw .txt experiment logs and 300-DPI figures
```
