"""Süzme ve hız kuralına uyan üretici (D-013).

Sahadaki sıra: sinyali bul -> genişliğini (B) ölç -> süz -> hızı ~4B yap -> sınıflandır.
Burada aynı sıra taklit edilir: signals_v2 dalgası üretilir, ortalanır ve bandın FRAC aralığında bir
oranını kaplayacak şekilde yeniden örneklenir. Bozulmalar ve gürültü bundan SONRA eklenir, yani SNR
süzülmüş banttaki SNR'dir (v2 sonuçlarıyla aynı dB değeri aynı zorluk demek değildir).
"""
import numpy as np
from scipy.fft import next_fast_len

import signals_v2 as v2
from signals import _unit_power, apply_channel

CLASSES = v2.CLASSES
FRAC = (0.15, 0.8)      # sinyalin kapladığı bant oranı (log-düzgün)
LINE_SHARE = 0.6        # tek çizgide bundan fazla güç varsa (taşıyıcı) genişlik çizgi dışından da ölçülür
MAX_RATIO = 64.0        # en fazla bu kadar hız düşürme (üretim süresi sınırı)
# hız alt sınırının (10 bin ölçüm/sn) altında kalan çok dar türler ve süzülemeyen darbe: doğal genişlikte kalır
NATURAL = {"tone", "psk31", "rtty", "morse", "impulse"}


def set_length(n):
    v2.set_length(n)


def occupied(x, keep=0.99):
    """Gücün %99'unun bulunduğu (alt, üst) frekans; birim: döngü/örnek."""
    p = np.abs(np.fft.fftshift(np.fft.fft(x))) ** 2
    c = np.cumsum(p)
    t = (1 - keep) / 2 * c[-1]
    lo, hi = np.searchsorted(c, t), np.searchsorted(c, c[-1] - t)
    return lo / len(x) - 0.5, (hi + 1) / len(x) - 0.5


def width(x):
    """Süzgeç genişliği: occupied() ile aynı, ama baskın taşıyıcı varsa yan bantlar ayrıca ölçülür.

    AM'de gücün ~%94'ü taşıyıcıdadır; yalnız %99 güce bakılırsa bilgi taşıyan yan bantlar kesilir.
    """
    lo, hi = occupied(x)
    X = np.fft.fft(x)
    p = np.abs(X) ** 2
    idx = (int(np.argmax(p)) + np.arange(-3, 4)) % len(x)
    if p[idx].sum() > LINE_SHARE * p.sum():
        X[idx] = 0
        a, b = occupied(np.fft.ifft(X))
        lo, hi = min(lo, a), max(hi, b)
    return lo, hi


def _resample(x, m):
    """İdeal süzgeçli yeniden örnekleme: len(x) -> m örnek."""
    X = np.fft.fft(x)
    Y = np.zeros(m, dtype=complex)
    k = min(m, len(x))
    a, b = (k + 1) // 2, k // 2
    Y[:a], Y[m - b:] = X[:a], X[len(x) - b:]
    return np.fft.ifft(Y)


def _window(y, n, rng):
    """n örneklik pencere; darbeli sinyalde boş pencere seçilmez."""
    s = int(rng.integers(0, len(y) - n + 1))
    p = np.abs(y) ** 2
    if p[s:s + n].mean() < 0.25 * p.mean():
        s = int(np.clip(np.argmax(p) - rng.integers(0, n), 0, len(y) - n))
    return y[s:s + n]


def _filtered(name, rng):
    """Ortalanmış, süzülmüş ve hızı ayarlanmış temiz dalga."""
    n = v2.N
    frac = float(np.exp(rng.uniform(np.log(FRAC[0]), np.log(FRAC[1]))))
    state = rng.bit_generator.state
    x = v2.GENERATORS[name](rng)
    if name in NATURAL:
        if name != "impulse":
            lo, hi = occupied(x)
            x = x * np.exp(-2j * np.pi * (lo + hi) / 2 * np.arange(n))
            x = x * np.exp(2j * np.pi * rng.uniform(-0.02, 0.02) * np.arange(n))
        return x
    lo, hi = width(x)
    ratio = min(frac / (hi - lo), MAX_RATIO)          # eski örnek sayısı / yeni örnek sayısı
    if ratio > 1:                                     # aynı parametrelerle daha uzun üret
        rng.bit_generator.state = state
        try:
            v2.set_length(next_fast_len(int(n * ratio * 1.3) + 64))
            x = v2.GENERATORS[name](rng)
        finally:
            v2.set_length(n)
        lo, hi = width(x)
        ratio = min(frac / (hi - lo), MAX_RATIO)
    x = x * np.exp(-2j * np.pi * (lo + hi) / 2 * np.arange(len(x)))
    y = _window(_resample(x, max(n, int(round(len(x) / ratio)))), n, rng)
    # sahada merkez frekans tam bilinmez: genişliğin %5'ine kadar hata
    return y * np.exp(2j * np.pi * rng.uniform(-0.05, 0.05) * frac * np.arange(n))


def make_sample(name, snr_db, rng, channel=1.0):
    if name == "noise":
        return v2.make_sample(name, snr_db, rng, channel)
    s = _unit_power(_filtered(name, rng))
    if channel > 0:
        s = apply_channel(s, rng, channel)
    n = v2.N
    noise = np.sqrt(10 ** (-snr_db / 10) / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return _unit_power(s + noise).astype(np.complex64)
