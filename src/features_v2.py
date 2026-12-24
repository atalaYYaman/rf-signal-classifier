"""56 sınıf için özellikler: features.py'deki 20 sayı + şemanın kalan testleri (F8-F10, F16-F21)."""
from multiprocessing import Pool

import numpy as np

from features import NAMES as BASE, feature_matrix

EXTRA = ["sym", "mirror", "lines_hi", "line2_db", "line3_db", "line_gap", "bw90", "spec_cv",
         "duty", "n_pulses", "pw_mean", "pw_cv", "pri_cv", "amp_cv", "on_fi_std", "on_slope", "on_r2", "on_resid", "on_jumps",
         "st_cen_std", "st_step", "st_jumps", "st_lin", "st_pow_cv", "st_flat", "st_bw",
         "amp_peaks", "fi_peaks", "fispec_db", "fispec_f", "env_f", "env_db", "pow8_db", "dpow4_db",
         "ac_long", "ac_lag", "env_ac", "env_fi_corr", "lag64"]
NAMES = BASE + EXTRA
EPS = 1e-12


def _db(a, b):
    return 10 * np.log10((a + EPS) / (b + EPS))


def _peaks(h):
    h = np.convolve(h, np.ones(3) / 3, mode="same")
    h = np.r_[0, h, 0]
    return int(((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > 0.12 * h.max())).sum())


def _extra(x):
    n = len(x)
    a = np.abs(x)
    a2 = a ** 2
    # Welch PSD, 1024'lük parçalar (yarı örtüşmeli)
    fr = np.lib.stride_tricks.sliding_window_view(x, 1024)[::512]
    P = np.fft.fftshift((np.abs(np.fft.fft(fr * np.hanning(1024), axis=1)) ** 2).mean(0))
    med = np.median(P)
    S = np.clip(P - med, 0, None)
    tot = S.sum() + EPS
    idx = np.arange(1024)
    c = int((idx * S).sum() / tot)
    sym = (S[c + 1:].sum() - S[:c].sum()) / tot
    w = min(c, 1023 - c, 200)
    lo, hi = P[c - w:c][::-1], P[c + 1:c + 1 + w]
    mirror = np.corrcoef(lo, hi)[0, 1] if w > 8 else 0.0
    loc = np.where((P > np.r_[0, P[:-1]]) & (P >= np.r_[P[1:], 0]) & (P > med * 15))[0]
    order = loc[np.argsort(P[loc])[::-1]]
    top = []
    for k in order:
        if all(abs(k - j) > 3 for j in top):
            top.append(k)
        if len(top) == 8:
            break
    l2 = _db(P[top[1]], P[top[0]]) if len(top) > 1 else -60.0
    l3 = _db(P[top[2]], P[top[0]]) if len(top) > 2 else -60.0
    gap = np.median(np.diff(np.sort(top))) / 1024 if len(top) > 2 else 0.0
    srt = np.sort(S)[::-1]
    bw90 = (np.searchsorted(np.cumsum(srt), 0.9 * tot) + 1) / 1024
    spec_cv = P[S > 0.1 * S.max()].std() / (P[S > 0.1 * S.max()].mean() + EPS)

    # darbeler
    env = np.convolve(a, np.ones(9) / 9, mode="same")
    p5, p95 = np.percentile(env, [5, 99])
    on = env > (p5 + p95) / 2
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = (en - st) >= 4
    st, en = st[keep], en[keep]
    pw = en - st
    pri = np.diff(st)
    cv = lambda v: float(np.std(v) / (np.mean(v) + EPS)) if len(v) > 1 else 0.0
    amps = [a[s:e].mean() for s, e in zip(st, en)]
    fi = np.angle(x[1:] * np.conj(x[:-1])) / (2 * np.pi)
    fis = np.convolve(fi, np.ones(5) / 5, mode="same")
    slopes, r2s, res, jumps, stds = [], [], [], [], []
    for s, e in list(zip(st, en))[:8]:
        seg = fis[s + 3:e - 3]
        if len(seg) < 16:
            continue
        t = np.arange(len(seg))
        k, b = np.polyfit(t, seg, 1)
        r = seg - (k * t + b)
        slopes.append(abs(k) * len(seg))
        r2s.append(1 - r.var() / (seg.var() + EPS))
        res.append(r.std())
        jumps.append((np.abs(np.diff(seg)) > 0.04).mean())
        stds.append(seg.std())
    med_ = lambda v: float(np.median(v)) if v else 0.0

    # STFT izi
    f64 = np.lib.stride_tricks.sliding_window_view(x, 128)[::64]
    Q = np.fft.fftshift(np.abs(np.fft.fft(f64 * np.hanning(128), axis=1)) ** 2, axes=1)
    fp = Q.sum(1)
    act = fp > 0.3 * fp.mean()
    Qa = Q[act]
    Qs = np.clip(Qa - np.median(Q), 0, None)
    cen = (Qs * np.arange(128)).sum(1) / (Qs.sum(1) + EPS) / 128
    dc = np.diff(cen)
    st_lin = float(np.mean(np.abs(dc - np.median(dc)) < 0.01)) * float(abs(np.median(dc)) * 100) if len(dc) else 0.0
    st_flat = float(np.mean(np.exp(np.mean(np.log(Qa + EPS), 1)) / (Qa.mean(1) + EPS)))
    st_bw = float(np.mean((Qa > 0.1 * Qa.max(1, keepdims=True)).sum(1)) / 128)

    amp_h = np.histogram(env, bins=32, range=(0, np.percentile(env, 99.5) + EPS))[0]
    sm = np.convolve(fi, np.ones(8) / 8, mode="same")
    strong = a[1:] > 0.5 * np.median(a)
    sel = sm[strong] if strong.sum() > 100 else sm
    fi_h = np.histogram(sel, bins=64, range=tuple(np.percentile(sel, [1, 99])))[0]

    def spec(v, lo_bin=3):
        V = np.abs(np.fft.rfft((v - v.mean()) * np.hanning(len(v)))) ** 2
        V = V[lo_bin:]
        k = int(np.argmax(V))
        return _db(V[k], np.median(V)), (k + lo_bin) / len(v)

    fdb, ff = spec(sm)
    edb, ef = spec(a2)
    y8 = np.abs(np.fft.fft((x ** 8) * np.hanning(n))) ** 2
    dx = x[4:] * np.conj(x[:-4])
    y4 = np.abs(np.fft.fft((dx ** 4) * np.hanning(len(dx)))) ** 2
    F = np.fft.fft(x, 2 * n)
    R = np.abs(np.fft.ifft(np.abs(F) ** 2))[:n] / (a2.sum() + EPS)
    lag = 48 + int(np.argmax(R[48:2048]))
    e0 = a2 - a2.mean()
    E = np.abs(np.fft.fft(e0, 2 * n)) ** 2
    RE = np.fft.ifft(E).real[:n] / ((e0 ** 2).sum() + EPS)
    env_fi = abs(np.corrcoef(env[1:], sm)[0, 1])
    lag64 = abs(np.vdot(x[64:], x[:-64])) / (a2.sum() + EPS)

    return [sym, mirror, len(top), l2, l3, gap, bw90, spec_cv,
            on.mean(), len(st), (pw.mean() / n) if len(pw) else 0.0, cv(pw), cv(pri), cv(amps),
            med_(stds), med_(slopes), med_(r2s), med_(res), med_(jumps),
            cen.std() if len(cen) else 0.0, np.median(np.abs(dc)) if len(dc) else 0.0,
            float((np.abs(dc) > 0.05).mean()) if len(dc) else 0.0, st_lin, fp.std() / (fp.mean() + EPS), st_flat, st_bw,
            _peaks(amp_h), _peaks(fi_h), fdb, ff, ef, edb,
            _db(y8.max(), np.median(y8)), _db(y4.max(), np.median(y4)),
            R[lag], lag / n, RE[32:2048].max(), env_fi, lag64]


def _chunk(X):
    z = X[:, 0].astype(np.float64) + 1j * X[:, 1].astype(np.float64)
    F = np.hstack([feature_matrix(z), np.array([_extra(v) for v in z])])
    return np.nan_to_num(F, posinf=1e6, neginf=-1e6).astype(np.float32)


def features(X_path, jobs=2, size=512):
    """X .npy (M, 2, N) -> (M, len(NAMES))."""
    X = np.load(X_path, mmap_mode="r")
    chunks = (np.asarray(X[i:i + size]) for i in range(0, len(X), size))
    with Pool(jobs) as pool:
        return np.vstack(list(pool.imap(_chunk, chunks)))
