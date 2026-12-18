"""
Full-Scale CircuitNet-N28 Preprocessing (Windows, 128 GB RAM, Multi-Core CPU)
Processes all 10,242 samples (7,078 train / 3,164 test, design-disjoint split):
  - Exact CircuitNet log10 IR-drop labels & per-sample min-max inputs (INTER_AREA, 256x256)
  - All 20 temporal power_t slices (float16 memmap)
  - All M5-M6 & M7-M9 DEF power-rail masks from 21 place-DEF archives (parallel across CPU cores)
"""
import io
import os
import re
import gzip
import time
import tarfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2

# === EDIT THIS PATH IF NEEDED ===
BASE_DIR = r"C:\CircuitNet_Local"
IR_DIR = os.path.join(BASE_DIR, "IR_drop_features")
PDEF_DIR = os.path.join(BASE_DIR, "place-DEF")
DECOMP_DIR = os.path.join(BASE_DIR, "decompressed")
OUT_DIR = os.path.join(BASE_DIR, "processed")

SIZE = 256
NUM_WORKERS = min(16, max(1, (os.cpu_count() or 8) - 4))
TRAIN_DESIGNS = {"RISCY-a", "RISCY-b", "RISCY-FPU-a", "RISCY-FPU-b"}

PT_RE = re.compile(
    r"(?:ROUTED|NEW)\s+(M[5-9])\s+(\d+).*?"
    r"\(\s*(\d+)\s+(\d+)\s*\)\s*\(\s*(\d+|\*)\s+(\d+|\*)\s*\)"
)
DIE_RE = re.compile(
    r"DIEAREA\s*\(\s*(\d+)\s+(\d+)\s*\)\s*\(\s*(\d+)\s+(\d+)\s*\)"
)


class ChainFile(io.RawIOBase):
    """Streams multi-part split archives (power_t.tar.gz.00 .. .10) in order."""
    def __init__(self, paths):
        self.paths = list(paths)
        self.f = None
        self.i = 0

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            if self.f is None:
                if self.i >= len(self.paths):
                    return 0
                self.f = open(self.paths[self.i], "rb")
                self.i += 1
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close()
            self.f = None


def open_possibly_double_gzip_tar(path):
    raw = open(path, "rb")
    g1 = gzip.GzipFile(fileobj=raw)
    first2 = g1.read(2)
    raw.seek(0)
    g1 = gzip.GzipFile(fileobj=raw)
    src = gzip.GzipFile(fileobj=g1) if first2 == b"\x1f\x8b" else g1
    return raw, tarfile.open(fileobj=src, mode="r|", bufsize=1 << 20)


def extract_basic_archives():
    os.makedirs(DECOMP_DIR, exist_ok=True)
    for name in ["IR_drop", "power_all", "power_i", "power_s", "power_sca"]:
        target = os.path.join(DECOMP_DIR, name)
        if os.path.isdir(target) and len(os.listdir(target)) > 10000:
            print(f"[Skip] {name} already extracted.")
            continue
        src = os.path.join(IR_DIR, f"{name}.tar.gz")
        print(f"Extracting {src} ...", flush=True)
        t0 = time.time()
        raw, tf = open_possibly_double_gzip_tar(src)
        with tf:
            tf.extractall(DECOMP_DIR)
        raw.close()
        print(f"  -> {name} done in {time.time() - t0:.1f}s", flush=True)


def prep_x(a):
    s = cv2.resize(a.squeeze(), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mn, mx = s.min(), s.max()
    return s if mx <= mn else (s - mn) / (mx - mn)


def prep_y(a):
    a = np.clip(np.squeeze(a), 1e-6, 50.0)
    a = cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return (np.log10(a) + 6.0) / (np.log10(50.0) + 6.0)


def _load_one_basic(name):
    x = np.empty((4, SIZE, SIZE), dtype=np.float16)
    for c, feat in enumerate(["power_i", "power_s", "power_sca", "power_all"]):
        arr = np.load(os.path.join(DECOMP_DIR, feat, name))
        x[c] = prep_x(arr).astype(np.float16)
    y = prep_y(np.load(os.path.join(DECOMP_DIR, "IR_drop", name))).astype(np.float32)
    return x, y


def build_4ch_and_labels():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_names = sorted(os.listdir(os.path.join(DECOMP_DIR, "IR_drop")))
    design = lambda n: re.match(r"^\d+-(.+?)-\d+-c", n).group(1)
    tr = [n for n in all_names if design(n) in TRAIN_DESIGNS]
    te = [n for n in all_names if design(n) not in TRAIN_DESIGNS]
    print(f"Full CircuitNet-N28 split -> train: {len(tr)} | test: {len(te)}", flush=True)

    with open(os.path.join(OUT_DIR, "names_full.txt"), "w") as f:
        f.write("\n".join(tr) + "\n---\n" + "\n".join(te))

    for tag, nlist in [("tr", tr), ("te", te)]:
        xp = os.path.join(OUT_DIR, f"X4_{tag}.npy")
        yp = os.path.join(OUT_DIR, f"Y_{tag}.npy")
        if os.path.exists(xp) and os.path.exists(yp):
            print(f"[Skip] X4_{tag}.npy & Y_{tag}.npy already exist.")
            continue
        t0 = time.time()
        X = np.empty((len(nlist), 4, SIZE, SIZE), dtype=np.float16)
        Y = np.empty((len(nlist), 1, SIZE, SIZE), dtype=np.float32)
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
            for k, (xk, yk) in enumerate(ex.map(_load_one_basic, nlist, chunksize=32)):
                X[k] = xk
                Y[k, 0] = yk
                if (k + 1) % 1000 == 0 or (k + 1) == len(nlist):
                    print(f"  {tag}: {k+1}/{len(nlist)} ({time.time()-t0:.0f}s)", flush=True)
        np.save(xp, X)
        np.save(yp, Y)
    return tr, te


def extract_power_t_all(names):
    out_path = os.path.join(OUT_DIR, "power_t_all.npy")
    if os.path.exists(out_path):
        print("[Skip] power_t_all.npy already exists.")
        return
    pieces = sorted(f for f in os.listdir(IR_DIR) if f.startswith("power_t.tar.gz."))
    assert pieces, f"No power_t.tar.gz.* found in {IR_DIR}"
    index = {n: i for i, n in enumerate(names)}
    N = len(names)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(N, 20, SIZE, SIZE))

    # Check single vs double gzip on piece 00
    with open(os.path.join(IR_DIR, pieces[0]), "rb") as f0:
        double = (gzip.GzipFile(fileobj=f0).read(2) == b"\x1f\x8b")
    print(f"Streaming {len(pieces)} power_t pieces (double_gzip={double})...", flush=True)

    raw = io.BufferedReader(ChainFile([os.path.join(IR_DIR, p) for p in pieces]), buffer_size=32 * 1024 * 1024)
    g1 = gzip.GzipFile(fileobj=raw)
    src = gzip.GzipFile(fileobj=g1) if double else g1
    tf = tarfile.open(fileobj=src, mode="r|", bufsize=2 << 20)

    done, t0 = 0, time.time()
    for m in tf:
        base = os.path.basename(m.name)
        if m.isfile() and base in index:
            a = np.load(io.BytesIO(tf.extractfile(m).read()))
            idx = index[base]
            for k in range(20):
                s = cv2.resize(a[k], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                mn, mx = s.min(), s.max()
                if mx > mn:
                    s = (s - mn) / (mx - mn)
                out[idx, k] = s.astype(np.float16)
            done += 1
            if done % 500 == 0 or done == N:
                print(f"  power_t: {done}/{N} ({time.time()-t0:.0f}s)", flush=True)
            if done == N:
                break
    out.flush()
    print(f"power_t_all.npy saved ({done}/{N} samples in {time.time()-t0:.0f}s).", flush=True)


def _parse_def_archive(args):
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
            img = np.zeros((2, SIZE, SIZE), dtype=np.uint8)
            with gzip.GzipFile(fileobj=tf.extractfile(m)) as gz:
                for bline in gz:
                    ln = bline.decode("utf-8", errors="ignore")
                    s = ln.strip()
                    if x0 is None and s.startswith("DIEAREA"):
                        dm = DIE_RE.search(s)
                        if dm:
                            x0, y0, x1, y1 = map(int, dm.groups())
                            W_def, H_def = x1 - x0, y1 - y0
                    elif s.startswith("SPECIALNETS"):
                        in_spec = True
                    elif in_spec and s == "END SPECIALNETS":
                        break
                    elif in_spec and any(f" {ly} " in ln for ly in ("M5", "M6", "M7", "M8", "M9")):
                        mm = PT_RE.search(ln)
                        if mm and W_def:
                            ly, w, ax, ay, bx, by = mm.groups()
                            sx, sy = int(ax), int(ay)
                            ex = sx if bx == "*" else int(bx)
                            ey = sy if by == "*" else int(by)
                            c0 = int(np.clip((sx - x0) / W_def * (SIZE - 1), 0, SIZE - 1))
                            c1 = int(np.clip((ex - x0) / W_def * (SIZE - 1), 0, SIZE - 1))
                            r0 = (SIZE - 1) - int(np.clip((sy - y0) / H_def * (SIZE - 1), 0, SIZE - 1))
                            r1 = (SIZE - 1) - int(np.clip((ey - y0) / H_def * (SIZE - 1), 0, SIZE - 1))
                            ch = 0 if ly in ("M5", "M6") else 1
                            img[ch, min(r0, r1):max(r0, r1) + 1, min(c0, c1):max(c0, c1) + 1] = 255
            results.append((idx_map[stem], img))
    return os.path.basename(arc_path), results


def extract_def_rails_all(names):
    out_path = os.path.join(OUT_DIR, "def_rails_all.npy")
    if os.path.exists(out_path):
        print("[Skip] def_rails_all.npy already exists.")
        return
    idx_map = {n.removesuffix(".npy"): i for i, n in enumerate(names)}
    parcs = sorted(os.listdir(PDEF_DIR))
    out = np.zeros((len(names), 2, SIZE, SIZE), dtype=np.uint8)
    tasks = [(os.path.join(PDEF_DIR, f), idx_map) for f in parcs]
    print(f"Parsing {len(parcs)} place-DEF archives across {NUM_WORKERS} CPU workers...", flush=True)
    t0 = time.time()
    hits = 0
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        for done_i, (fname, res) in enumerate(ex.map(_parse_def_archive, tasks), start=1):
            for idx, im in res:
                out[idx] = im
            hits += len(res)
            print(f"  [{done_i}/{len(parcs)}] {fname}: +{len(res)} (total {hits}/{len(names)}, {time.time()-t0:.0f}s)", flush=True)
    miss = int((out.max(axis=(1, 2, 3)) == 0).sum())
    print(f"def_rails_all.npy saved | hits={hits} | empty={miss}", flush=True)
    np.save(out_path, out)


if __name__ == "__main__":
    t_start = time.time()
    extract_basic_archives()
    tr, te = build_4ch_and_labels()
    all_names = tr + te
    extract_power_t_all(all_names)
    extract_def_rails_all(all_names)
    print(f"\nALL PREPROCESSING COMPLETE in {(time.time() - t_start)/60:.1f} min!")
