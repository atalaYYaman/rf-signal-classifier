"""56 sınıflı veri setini diske yazar: data/v2/<split>_{X,y,snr}.npy

  python src/dataset_v2.py [--jobs 3] [--train 5000 --val 500 --test 1000] [--snr -10 20] [--name v2]

Sıra: sınıf sınıf, sınıf içinde i = 0..n-1. Böylece 2500/1250/625'lik eğitim alt kümeleri 5000'in ilk
örnekleridir (iç içe). Her örneğin tohumu (veri tohumu, split, sınıf, i): sıra ve süreç sayısından bağımsız.
X: float16 (M, 2, 4096).
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from signals_v2 import CLASSES, N, make_sample

SEED = 20261224
SPLIT = {"train": 0, "val": 1, "test": 2}
ROOT = Path(__file__).resolve().parent.parent / "data"


def one_class(job):
    split, label, n, lo, hi = job
    X = np.empty((n, 2, N), dtype=np.float16)
    snr = np.empty(n, dtype=np.float32)
    for i in range(n):
        rng = np.random.default_rng([SEED, SPLIT[split], label, i])
        snr[i] = rng.uniform(lo, hi)
        x = make_sample(CLASSES[label], float(snr[i]), rng)
        X[i, 0], X[i, 1] = x.real, x.imag
    return label, X, snr


def build(out, split, n, lo, hi, jobs):
    t0 = time.time()
    M = n * len(CLASSES)
    X = np.lib.format.open_memmap(out / f"{split}_X.npy", "w+", np.float16, (M, 2, N))
    snr = np.empty(M, dtype=np.float32)
    with Pool(jobs) as pool:
        for label, x, s in pool.imap_unordered(one_class, [(split, c, n, lo, hi) for c in range(len(CLASSES))]):
            X[label * n:(label + 1) * n] = x
            snr[label * n:(label + 1) * n] = s
    X.flush()
    np.save(out / f"{split}_y.npy", np.repeat(np.arange(len(CLASSES)), n))
    np.save(out / f"{split}_snr.npy", snr)
    print(f"{split}: {M} örnek, {time.time() - t0:.0f} sn", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--train", type=int, default=5000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--snr", type=float, nargs=2, default=(-10, 20))
    ap.add_argument("--name", default="v2")
    a = ap.parse_args()
    out = ROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLIT:
        build(out, split, getattr(a, split), a.snr[0], a.snr[1], a.jobs)
