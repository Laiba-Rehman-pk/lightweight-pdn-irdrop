r"""
Phase 2A (Option 1): Extract Real 28nm Metal-Layer Conductance (G = width / R_sheet) from place-DEF
Zero new downloads — re-parses existing U:\Laiba\CircuitNet_Local\place-DEF archives in ~1-2 minutes
across 16 CPU cores!

Outputs: U:\Laiba\CircuitNet_Local\processed\def_conductance_all.npy  shape=(10242, 5, 256, 256), float16
Channels:
  ch 0: Horizontal wire conductance G_x (log-normalized) -> weights horizontal GNN edges
  ch 1: Vertical   wire conductance G_y (log-normalized) -> weights vertical   GNN edges
  ch 2: Upper-metal (M8-M9) thick global trunk conductance (low R_sheet)
  ch 3: Mid-metal   (M5-M7) local stripe conductance       (higher R_sheet)
  ch 4: Orthogonal rail overlap / via-junction conductance proxy sqrt(G_x * G_y)

Run on RTX 5080 PC:
  .\venv\Scripts\python.exe 13_parse_def_conductance.py
"""
import os
import re
import gzip
import time
import tarfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np

BASE_DIR = r"U:\Laiba\CircuitNet_Local"
PDEF_DIR = os.path.join(BASE_DIR, "place-DEF")
PROC_DIR = os.path.join(BASE_DIR, "processed")
OUT_PATH = os.path.join(PROC_DIR, "def_conductance_all.npy")

SIZE = 256
NUM_WORKERS = min(16, max(1, (os.cpu_count() or 8) - 4))

# Typical 28nm BEOL relative sheet resistance R_sheet (Ohm/sq) -> conductance factor 1/R_sheet
# M9 (top thick metal) has ~16x higher sheet conductance than M5 (thin intermediate metal).
LAYER_COND_SCALE = {
    "M5": 1.0 / 0.40,   # 2.5
    "M6": 1.0 / 0.25,   # 4.0
    "M7": 1.0 / 0.10,   # 10.0
    "M8": 1.0 / 0.05,   # 20.0
    "M9": 1.0 / 0.025,  # 40.0
}

PT_RE = re.compile(
    r"(?:ROUTED|NEW)\s+(M[5-9])\s+(\d+).*?"
    r"\(\s*(\d+)\s+(\d+)\s*\)\s*\(\s*(\d+|\*)\s+(\d+|\*)\s*\)"
)
DIE_RE = re.compile(
    r"DIEAREA\s*\(\s*(\d+)\s+(\d+)\s*\)\s*\(\s*(\d+)\s+(\d+)\s*\)"
)


def _parse_conductance_archive(args):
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
            in_spec = False
            # Accumulate physical conductance G = (w / W_def) * (1 / R_sheet)
            gx = np.zeros((SIZE, SIZE), dtype=np.float32)
            gy = np.zeros((SIZE, SIZE), dtype=np.float32)
            g_hi = np.zeros((SIZE, SIZE), dtype=np.float32)  # M8-M9
            g_lo = np.zeros((SIZE, SIZE), dtype=np.float32)  # M5-M7

            with gzip.GzipFile(fileobj=tf.extractfile(m)) as gz:
                for bline in gz:
                    ln = bline.decode("utf-8", errors="ignore")
                    s = ln.strip()
                    if x0 is None and s.startswith("DIEAREA"):
                        dm = DIE_RE.search(s)
                        if dm:
                            x0, y0, x1, y1 = map(int, dm.groups())
                            W_def, H_def = max(1, x1 - x0), max(1, y1 - y0)
                    elif s.startswith("SPECIALNETS"):
                        in_spec = True
                    elif in_spec and s == "END SPECIALNETS":
                        break
                    elif in_spec and any(f" {ly} " in ln for ly in ("M5", "M6", "M7", "M8", "M9")):
                        mm = PT_RE.search(ln)
                        if mm and W_def:
                            ly, w_str, ax, ay, bx, by = mm.groups()
                            w_dbu = max(1, int(w_str))
                            sx, sy = int(ax), int(ay)
                            ex = sx if bx == "*" else int(bx)
                            ey = sy if by == "*" else int(by)

                            c0 = int(np.clip((sx - x0) / W_def * (SIZE - 1), 0, SIZE - 1))
                            c1 = int(np.clip((ex - x0) / W_def * (SIZE - 1), 0, SIZE - 1))
                            r0 = (SIZE - 1) - int(np.clip((sy - y0) / H_def * (SIZE - 1), 0, SIZE - 1))
                            r1 = (SIZE - 1) - int(np.clip((ey - y0) / H_def * (SIZE - 1), 0, SIZE - 1))

                            # Physical sheet conductance proportional to (normalized width) * (1 / R_sheet)
                            w_norm = (w_dbu / float(min(W_def, H_def))) * 1000.0
                            g_val = np.float32(w_norm * LAYER_COND_SCALE[ly])

                            # Rasterize with half-width in pixels for wide rings/trunks
                            hw_c = max(0, int(round(0.5 * w_dbu / W_def * SIZE)))
                            hw_r = max(0, int(round(0.5 * w_dbu / H_def * SIZE)))
                            ra, rb = max(0, min(r0, r1) - hw_r), min(SIZE - 1, max(r0, r1) + hw_r)
                            ca, cb = max(0, min(c0, c1) - hw_c), min(SIZE - 1, max(c0, c1) + hw_c)

                            is_horiz = (abs(c1 - c0) >= abs(r1 - r0))
                            if is_horiz:
                                gx[ra:rb + 1, ca:cb + 1] += g_val
                            else:
                                gy[ra:rb + 1, ca:cb + 1] += g_val

                            if ly in ("M8", "M9"):
                                g_hi[ra:rb + 1, ca:cb + 1] += g_val
                            else:
                                g_lo[ra:rb + 1, ca:cb + 1] += g_val

            # Log-compress dynamic range & normalize cleanly to [0, 1] per chip
            def norm_log(arr):
                a = np.log1p(arr)
                mx = float(a.max())
                return (a / mx) if mx > 1e-8 else a

            gx_n = norm_log(gx)
            gy_n = norm_log(gy)
            ghi_n = norm_log(g_hi)
            glo_n = norm_log(g_lo)
            via_n = np.sqrt(gx_n * gy_n)  # orthogonal rail-crossing / via-stack junction proxy

            out_img = np.stack([gx_n, gy_n, ghi_n, glo_n, via_n], axis=0).astype(np.float16)
            results.append((idx_map[stem], out_img))
    return os.path.basename(arc_path), results


def main():
    if os.path.exists(OUT_PATH):
        print(f"[Skip] {OUT_PATH} already exists.")
        return

    txt = open(os.path.join(PROC_DIR, "names_full.txt")).read()
    tr_t, te_t = txt.split("\n---\n")
    all_names = tr_t.strip().split("\n") + te_t.strip().split("\n")
    idx_map = {n.removesuffix(".npy"): i for i, n in enumerate(all_names)}

    parcs = sorted(f for f in os.listdir(PDEF_DIR) if f.endswith(".tar.gz"))
    assert parcs, f"No .tar.gz archives found in {PDEF_DIR}"

    out = np.zeros((len(all_names), 5, SIZE, SIZE), dtype=np.float16)
    tasks = [(os.path.join(PDEF_DIR, f), idx_map) for f in parcs]
    print(f"Parsing real M5-M9 conductance (width/R_sheet) from {len(parcs)} DEF archives across {NUM_WORKERS} workers...", flush=True)

    t0, hits = time.time(), 0
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        for done_i, (fname, res) in enumerate(ex.map(_parse_conductance_archive, tasks), start=1):
            for idx, im in res:
                out[idx] = im
            hits += len(res)
            print(f"  [{done_i}/{len(parcs)}] {fname}: +{len(res)} (total {hits}/{len(all_names)}, {time.time()-t0:.0f}s)", flush=True)

    miss = int((out.max(axis=(1, 2, 3)) == 0).sum())
    np.save(OUT_PATH, out)
    print(f"Saved {OUT_PATH} | shape={out.shape} | hits={hits}/{len(all_names)} | empty={miss} | time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
