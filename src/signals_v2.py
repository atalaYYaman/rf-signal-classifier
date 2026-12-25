"""56 sınıflı sentetik üretici (D-009). Şema: 62 satır - (dc, jtone -> tone; jspot -> jnoise; pm -> nbfm; uwb, pri çıkarıldı).

Varsayım: her tür kendi normalize zaman ölçeğinde üretilir (1.0 = örnekleme hızı). Gerçek hayattaki
hız oranları (ör. PSK31'in WBFM'den binlerce kat yavaş olması) tek 4096'lık blokta temsil edilemez,
bu yüzden sıkıştırılmıştır. Gerçek kayıtlarla doğrulanmadı.
"""
import numpy as np

from signals import _rrc, _unit_power, apply_channel

N = 4096
TAU = 2 * np.pi


def set_length(n):
    """Kayıt uzunluğunu değiştirir (uzun kayıt deneyi). 4096'da veri eskisiyle birebir aynıdır."""
    global N
    N = n


def _t():
    return np.arange(N)


def _cis(f, ph=0.0):
    return np.exp(1j * (TAU * f * _t() + ph))


def _carrier(rng, fr=0.2):
    return _cis(rng.uniform(-fr, fr), rng.uniform(0, TAU))


def _bandnoise(rng, lo, hi):
    """[lo, hi] frekans bandında karmaşık Gauss gürültü (lo<0 olabilir)."""
    X = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    f = np.fft.fftfreq(N)
    X[(f < lo) | (f > hi)] = 0
    return _unit_power(np.fft.ifft(X))


def _speech(rng, hi=0.015):
    """Konuşma benzeri mesaj: bant sınırlı gürültü x hece ritmi zarfı. Genliği yaklaşık [-1, 1]."""
    m = np.real(_bandnoise(rng, 0.001, hi))
    env = 0.6 + 0.4 * np.sin(TAU * rng.uniform(0.0004, 0.0012) * _t() + rng.uniform(0, TAU))
    m = m * env
    return m / (np.abs(m).max() + 1e-12)


def _fm(msg, dev):
    return np.exp(1j * TAU * dev * np.cumsum(msg))


def _symbols(rng, sps):
    """Rastgele başlangıçlı sembol indeksi dizisi (N uzunluklu) ve sembol sayısı."""
    k = (_t() + int(rng.integers(0, sps))) // sps
    return k, int(k[-1]) + 1


def _shaped(rng, syms, sps, beta=None, q_offset=False):
    """Sembol dizisi -> RRC darbe -> N örnek."""
    beta = rng.uniform(0.25, 0.5) if beta is None else beta
    up = np.zeros(len(syms) * sps, dtype=complex)
    up[::sps] = syms
    y = np.convolve(up, _rrc(beta, 8, sps), mode="same")
    s = int(rng.integers(4 * sps, 6 * sps))
    if q_offset:
        return y.real[s:s + N] + 1j * y.imag[s - sps // 2:s - sps // 2 + N]
    return y[s:s + N]


def _lin(rng, const, sps=None, q_offset=False):
    sps = int(rng.integers(4, 13)) if sps is None else sps
    syms = const[rng.integers(0, len(const), N // sps + 16)]
    return _shaped(rng, syms, sps, q_offset=q_offset) * _carrier(rng, 0.05)


def _psk(m, off=0.0):
    return np.exp(1j * (TAU * np.arange(m) / m + off))


def _qam(k):
    a = np.arange(-k + 1, k, 2)
    return (a[:, None] + 1j * a[None, :]).ravel()


# ---------------------------------------------------------------- temel
def g_tone(rng):
    return _carrier(rng, 0.4)


def _periodic(rng, shape):
    ph = (rng.uniform(0.004, 0.03) * _t() + rng.uniform()) % 1.0
    w = shape(ph)
    return (w - w.mean()) * _carrier(rng, 0.03)


def g_sq(rng):
    return _periodic(rng, lambda p: np.where(p < 0.5, 1.0, -1.0))


def g_tri(rng):
    return _periodic(rng, lambda p: 4 * np.abs(p - 0.5) - 1)


def g_saw(rng):
    return _periodic(rng, lambda p: 2 * p - 1)


def g_noise(rng):
    return np.zeros(N, dtype=complex)


def g_impulse(rng):
    x = np.zeros(N, dtype=complex)
    # darbe sayısı uzunlukla artar; yoksa uzun kayıtta aynı güç daha az ana sıkışır ve tür yapay olarak kolaylaşır
    k = rng.choice(N, int(rng.integers(8, 40)) * N // 4096, replace=False)
    x[k] = (rng.standard_normal(len(k)) + 1j * rng.standard_normal(len(k))) * rng.uniform(1, 3, len(k))
    return x


# ---------------------------------------------------------------- analog genlik
def g_am(rng):
    m = _speech(rng) if rng.random() < 0.7 else np.sin(TAU * rng.uniform(0.002, 0.012) * _t())
    return (1 + rng.uniform(0.3, 0.95) * m) * _carrier(rng)


def g_dsbsc(rng):
    return _speech(rng) * _carrier(rng)


def g_ssb(rng):
    lo, hi = 0.001, rng.uniform(0.01, 0.018)
    if rng.random() < 0.5:
        lo, hi = -hi, -lo
    env = 0.6 + 0.4 * np.sin(TAU * rng.uniform(0.0004, 0.0012) * _t() + rng.uniform(0, TAU))
    return _bandnoise(rng, lo, hi) * env * _carrier(rng)


def g_vsb(rng):
    bw = rng.uniform(0.08, 0.15)
    m = np.real(_bandnoise(rng, 0.001, bw))
    x = 1 + 0.8 * m / np.abs(m).max()
    X, f = np.fft.fft(x), np.fft.fftfreq(N)
    v = 0.2 * bw
    X *= np.clip((f + v) / (2 * v), 0, 1) * 2          # alt yan bandın çoğu atılır
    X[0] /= 1.0
    return np.fft.ifft(X) * _carrier(rng)


def g_isb(rng):
    up = _bandnoise(rng, 0.002, rng.uniform(0.01, 0.018))
    dn = _bandnoise(rng, -rng.uniform(0.01, 0.018), -0.002)
    return (up * rng.uniform(0.6, 1) + dn * rng.uniform(0.6, 1) + rng.uniform(0, 0.3)) * _carrier(rng)


def g_cquam(rng):
    l, r = _speech(rng), _speech(rng)
    i, q = 1 + 0.4 * (l + r), 0.4 * (l - r)
    return np.abs(i) * np.exp(1j * np.arctan2(q, i)) * _carrier(rng)


# ---------------------------------------------------------------- analog açı
def g_nbfm(rng):
    return _fm(_speech(rng), rng.uniform(0.01, 0.025)) * _carrier(rng)


def g_wbfm(rng):
    return _fm(_speech(rng, 0.04), rng.uniform(0.15, 0.25)) * _carrier(rng, 0.08)


def g_fmst(rng):
    fp = rng.uniform(0.047, 0.053)
    ph = rng.uniform(0, TAU)
    l, r = _speech(rng, 0.035), _speech(rng, 0.035)
    rds = np.repeat(rng.integers(0, 2, N // 16 + 1) * 2 - 1, 16)[:N]
    mpx = 0.4 * (l + r) + 0.12 * np.cos(TAU * fp * _t() + ph) + 0.4 * (l - r) * np.cos(2 * (TAU * fp * _t() + ph)) \
        + 0.05 * rds * np.cos(3 * (TAU * fp * _t() + ph))
    return _fm(mpx, rng.uniform(0.15, 0.25)) * _carrier(rng, 0.08)


def g_fmtone(rng):
    fm = rng.uniform(0.004, 0.02)
    beta = rng.uniform(1, 6)
    return np.exp(1j * beta * np.sin(TAU * fm * _t() + rng.uniform(0, TAU))) * _carrier(rng)


# ---------------------------------------------------------------- analog darbe
def _analog_pulses(rng, kind):
    pri = int(rng.integers(48, 129))
    w0 = pri * rng.uniform(0.15, 0.3)
    fm, ph = rng.uniform(0.0004, 0.002), rng.uniform(0, TAU)
    x = np.zeros(N)
    for s in range(int(rng.integers(0, pri)), N, pri):
        m = np.sin(TAU * fm * s + ph)
        a, w, d = 1.0, w0, 0.0
        if kind == "a":
            a = 1 + 0.7 * m
        elif kind == "w":
            w = w0 * (1 + 0.8 * m)
        else:
            d = 0.35 * pri * m
        b = int(max(0, s + d))
        x[b:b + max(2, int(w))] = a
    return x * _carrier(rng)


def g_pam(rng):
    return _analog_pulses(rng, "a")


def g_pwm(rng):
    return _analog_pulses(rng, "w")


def g_ppm(rng):
    return _analog_pulses(rng, "p")


# ---------------------------------------------------------------- sayısal ASK / FSK
def _ask(rng, levels):
    sps = int(rng.integers(16, 65))
    k, ns = _symbols(rng, sps)
    a = levels[rng.integers(0, len(levels), ns)][k]
    ramp = np.ones(5) / 5
    return np.convolve(a, ramp, mode="same") * _carrier(rng)


def g_ook(rng):
    return _ask(rng, np.array([0.0, 1.0]))


def g_mask(rng):
    return _ask(rng, np.array([0.0, 1.0, 2.0, 3.0]) if rng.random() < 0.6 else np.arange(8.0))


def g_morse(rng):
    unit = int(rng.integers(60, 141))
    seq = []
    while sum(n for _, n in seq) < N + 8 * unit:
        seq.append((1.0, unit * (1 if rng.random() < 0.6 else 3)))
        seq.append((0.0, unit * int(rng.choice([1, 3, 7], p=[0.65, 0.25, 0.1]))))
    a = np.concatenate([np.full(n, v) for v, n in seq])
    s = int(rng.integers(0, 4 * unit))
    return np.convolve(a[s:s + N], np.ones(9) / 9, mode="same") * _carrier(rng)


def _fsk(rng, tones, sps, smooth=None):
    k, ns = _symbols(rng, sps)
    f = tones[rng.integers(0, len(tones), ns)][k]
    if smooth is not None:
        tt = np.arange(-2 * sps, 2 * sps + 1) / sps
        g = np.exp(-0.5 * (tt / (np.sqrt(np.log(2)) / (TAU * smooth))) ** 2)
        f = np.convolve(f, g / g.sum(), mode="same")
    return np.exp(1j * TAU * np.cumsum(f)) * _carrier(rng, 0.1)


def g_fsk2(rng):
    sps = int(rng.integers(8, 33))
    d = rng.uniform(1.0, 3.0) / sps / 2
    return _fsk(rng, np.array([-d, d]), sps)


def g_mfsk(rng):
    m = int(rng.choice([4, 8]))
    sps = int(rng.integers(16, 49))
    step = rng.uniform(1.0, 1.8) / sps
    return _fsk(rng, (np.arange(m) - (m - 1) / 2) * min(step, 0.6 / m), sps)


def g_msk(rng):
    sps = int(rng.integers(8, 33))
    return _fsk(rng, np.array([-0.25, 0.25]) / sps, sps)


def g_gfsk(rng):
    sps = int(rng.integers(8, 33))
    d = rng.uniform(0.3, 0.7) / sps / 2
    return _fsk(rng, np.array([-d, d]), sps, smooth=rng.uniform(0.3, 0.5))


def _audio_fsk(rng, tones, sps):
    k, ns = _symbols(rng, sps)
    f = tones[rng.integers(0, len(tones), ns)][k]
    return np.sin(TAU * np.cumsum(f))


def g_afsk(rng):
    a = _audio_fsk(rng, np.array([0.012, 0.022]) * rng.uniform(0.95, 1.05), int(rng.integers(70, 100)))
    return _fm(a, rng.uniform(0.03, 0.06)) * _carrier(rng)


def g_rtty(rng):
    d = rng.uniform(0.0025, 0.0035)
    return _fsk(rng, np.array([-d, d]), int(rng.integers(300, 501)))


def g_dtmf(rng):
    scale = rng.uniform(0.95, 1.05) / 32000
    lo = np.array([697, 770, 852, 941]) * scale
    hi = np.array([1209, 1336, 1477, 1633]) * scale
    seg = int(rng.integers(900, 1800))
    k, ns = _symbols(rng, seg)
    a = 0.5 * (np.sin(TAU * np.cumsum(lo[rng.integers(0, 4, ns)][k])) + np.sin(TAU * np.cumsum(hi[rng.integers(0, 4, ns)][k])))
    return _fm(a, rng.uniform(0.03, 0.06)) * _carrier(rng)


# ---------------------------------------------------------------- PSK / QAM
def g_bpsk(rng):
    return _lin(rng, _psk(2))


def g_psk31(rng):
    return _lin(rng, _psk(2), sps=int(rng.integers(96, 161)))


def g_qpsk(rng):
    return _lin(rng, _psk(4, np.pi / 4))


def g_oqpsk(rng):
    return _lin(rng, _psk(4, np.pi / 4), sps=2 * int(rng.integers(2, 7)), q_offset=True)


def g_pi4(rng):
    sps = int(rng.integers(4, 13))
    d = rng.integers(0, 4, N // sps + 16) * np.pi / 2 + np.pi / 4
    return _shaped(rng, np.exp(1j * np.cumsum(d)), sps) * _carrier(rng, 0.05)


def g_psk8(rng):
    return _lin(rng, _psk(8))


def g_qam16(rng):
    return _lin(rng, _qam(4))


def g_qam64(rng):
    return _lin(rng, _qam(8))


def g_qam256(rng):
    return _lin(rng, _qam(16))


def g_apsk(rng):
    if rng.random() < 0.5:
        c = np.r_[_psk(4, np.pi / 4), rng.uniform(2.5, 3.1) * _psk(12, np.pi / 12)]
    else:
        g = rng.uniform(2.5, 2.8)
        c = np.r_[_psk(4, np.pi / 4), g * _psk(12, np.pi / 12), 1.8 * g * _psk(16)]
    return _lin(rng, c)


# ---------------------------------------------------------------- yayılı spektrum
def g_dsss(rng):
    L = int(rng.choice([31, 63, 127]))
    pn = rng.integers(0, 2, L) * 2 - 1
    sps = int(rng.integers(2, 5))
    nbits = N // (L * sps) + 10
    chips = (np.repeat(rng.integers(0, 2, nbits) * 2 - 1, L) * np.tile(pn, nbits)).astype(complex)
    chips = chips[int(rng.integers(0, L)):]
    return _shaped(rng, chips, sps) * _carrier(rng, 0.05)


def g_fhss(rng):
    dwell = int(rng.integers(250, 701))
    k, nh = _symbols(rng, dwell)
    grid = np.arange(-6, 7) * 0.055
    hop = rng.choice(grid, nh)[k]
    sps = int(rng.integers(8, 17))
    kb, nb = _symbols(rng, sps)
    f = hop + (rng.integers(0, 2, nb) * 2 - 1)[kb] * 0.3 / sps
    return np.exp(1j * TAU * np.cumsum(f))


def g_css(rng):
    B = float(rng.choice([0.125, 0.25, 0.5]))
    T = int(2 ** rng.integers(7, 10) / B / 2)
    k, ns = _symbols(rng, T)
    shift = rng.integers(0, 64, ns) / 64
    if rng.random() < 0.3:
        shift[:] = 0                                    # önek (özdeş chirp'ler)
    pos = ((_t() + rng.integers(0, T)) / T + shift[k]) % 1.0
    return np.exp(1j * TAU * np.cumsum((pos - 0.5) * B)) * _carrier(rng, 0.05)


# ---------------------------------------------------------------- çok taşıyıcılı
def g_ofdm(rng):
    nfft, cp, used = 64, 16, 48
    idx = np.r_[1:used // 2 + 1, nfft - used // 2:nfft]
    out = []
    for _ in range(N // (nfft + cp) + 2):
        X = np.zeros(nfft, dtype=complex)
        X[idx] = _psk(4, np.pi / 4)[rng.integers(0, 4, len(idx))]
        x = np.fft.ifft(X)
        out.append(np.r_[x[-cp:], x])
    s = int(rng.integers(0, nfft + cp))
    return np.concatenate(out)[s:s + N] * _carrier(rng, 0.05)


def g_fbmc(rng):
    M, K = 64, 4
    used = np.r_[1:25, 40:64]
    H = [1.0, 0.97196, np.sqrt(0.5), 0.23515]                      # PHYDYAS prototip süzgeci
    t = np.arange(K * M)
    p = H[0] + 2 * sum((-1) ** k * H[k] * np.cos(TAU * k * t / (K * M)) for k in range(1, K))
    n_sym = N // (M // 2) + 3 * K
    y = np.zeros(n_sym * M // 2 + K * M, dtype=complex)
    for n in range(n_sym):
        X = np.zeros(M, dtype=complex)
        X[used] = (rng.integers(0, 2, len(used)) * 2 - 1) * (1j ** ((used + n) % 4))   # OQAM
        y[n * M // 2:n * M // 2 + K * M] += np.tile(np.fft.ifft(X), K) * p
    s = int(rng.integers(K * M, K * M + M))
    return y[s:s + N] * _carrier(rng, 0.05)


# ---------------------------------------------------------------- radar
def _pulse_train(rng, inner, pw_range=(96, 257), per_pulse=None):
    """inner(pw) -> darbe içi karmaşık dalga. Uyumlu taşıyıcı tüm blok boyunca."""
    pri = int(rng.integers(600, 1401))
    pw = int(rng.integers(*pw_range))
    x = np.zeros(N, dtype=complex)
    pulse = inner(pw)
    for s in range(int(rng.integers(0, pri - pw)), N, pri):
        p = pulse if per_pulse is None else pulse * per_pulse(len(pulse), s)
        x[s:s + pw] = p[:max(0, min(pw, N - s))]
    return x


def g_rpulse(rng):
    return _pulse_train(rng, lambda pw: np.ones(pw, dtype=complex)) * _carrier(rng, 0.3)


def _chirp(pw, B, curve=0.0):
    u = np.arange(pw) / pw - 0.5
    f = B * (u + curve * ((2 * u) ** 3 - 2 * u) / 2)
    return np.exp(1j * TAU * np.cumsum(f))


def g_lfm(rng):
    B = rng.uniform(0.1, 0.5) * rng.choice([-1, 1])
    return _pulse_train(rng, lambda pw: _chirp(pw, B)) * _carrier(rng, 0.1)


def g_nlfm(rng):
    B = rng.uniform(0.15, 0.5) * rng.choice([-1, 1])
    c = rng.uniform(0.5, 0.9)
    return _pulse_train(rng, lambda pw: _chirp(pw, B, c)) * _carrier(rng, 0.1)


_BARKER = {7: [1, 1, 1, -1, -1, 1, -1], 11: [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1],
           13: [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]}


def g_barker(rng):
    code = np.array(_BARKER[int(rng.choice([7, 11, 13]))])
    return _pulse_train(rng, lambda pw: code[np.arange(pw) * len(code) // pw].astype(complex)) * _carrier(rng, 0.3)


def g_polyph(rng):
    M = int(rng.choice([4, 5, 6]))
    ph = (TAU / M * np.outer(np.arange(M), np.arange(M))).ravel()      # Frank kodu
    return _pulse_train(rng, lambda pw: np.exp(1j * ph[np.arange(pw) * M * M // pw]), (160, 321)) * _carrier(rng, 0.1)


def g_stepf(rng):
    m = int(rng.integers(4, 9))
    freqs = rng.permutation(m) * rng.uniform(0.04, 0.07) - 0.2
    return _pulse_train(rng, lambda pw: np.exp(1j * TAU * np.cumsum(freqs[np.arange(pw) * m // pw])), (160, 321)) * _carrier(rng, 0.05)


def g_fmcw(rng):
    T = int(rng.integers(200, 801))
    B = rng.uniform(0.3, 0.7)
    p = ((_t() + int(rng.integers(0, T))) / T) % 1.0
    u = p - 0.5 if rng.random() < 0.5 else (1 - 2 * np.abs(p - 0.5)) - 0.5
    return np.exp(1j * TAU * np.cumsum(B * u)) * _carrier(rng, 0.05)


def g_agile(rng):
    return _pulse_train(rng, lambda pw: np.ones(pw, dtype=complex),
                        per_pulse=lambda n, s: np.exp(1j * TAU * rng.uniform(-0.35, 0.35) * np.arange(n)))


# ---------------------------------------------------------------- karıştırma
def g_jnoise(rng):
    bw = np.exp(rng.uniform(np.log(0.03), np.log(0.7)))
    return _bandnoise(rng, -bw / 2, bw / 2) * _carrier(rng, 0.1)


def g_jsweep(rng):
    T = int(rng.integers(1500, 4001))
    B = rng.uniform(0.3, 0.7)
    u = ((_t() + int(rng.integers(0, T))) / T) % 1.0 - 0.5
    return np.exp(1j * TAU * np.cumsum(B * u)) * _carrier(rng, 0.05)


def g_jpulse(rng):
    pri = int(rng.integers(300, 1401))
    w = int(pri * rng.uniform(0.15, 0.6))
    gate = (((_t() + int(rng.integers(0, pri))) % pri) < w).astype(float)
    bw = rng.uniform(0.3, 0.8)
    return _bandnoise(rng, -bw / 2, bw / 2) * gate


def g_jdrfm(rng):
    x = g_lfm(rng) if rng.random() < 0.5 else g_rpulse(rng)
    d = int(rng.integers(40, 401))
    copy = np.r_[np.zeros(d), x[:-d]] * _cis(rng.uniform(-0.01, 0.01), rng.uniform(0, TAU))
    return x + rng.uniform(0.5, 1.2) * copy


FAMILY = {
    "temel": ["noise", "tone", "sq", "tri", "saw", "impulse"],
    "genlik": ["am", "dsbsc", "ssb", "vsb", "isb", "cquam"],
    "aci": ["nbfm", "wbfm", "fmst", "fmtone"],
    "darbe": ["pam", "pwm", "ppm"],
    "sayisal": ["ook", "mask", "morse", "fsk2", "mfsk", "msk", "gfsk", "afsk", "rtty", "dtmf"],
    "psk": ["bpsk", "psk31", "qpsk", "oqpsk", "pi4", "psk8", "qam16", "qam64", "qam256", "apsk"],
    "yayili": ["dsss", "fhss", "css"],
    "coklu": ["ofdm", "fbmc"],
    "radar": ["rpulse", "lfm", "nlfm", "barker", "polyph", "stepf", "fmcw", "agile"],
    "karistirma": ["jnoise", "jsweep", "jpulse", "jdrfm"],
}
CLASSES = [c for v in FAMILY.values() for c in v]
GENERATORS = {c: globals()["g_" + c] for c in CLASSES}


def make_sample(name, snr_db, rng, channel=1.0):
    s = _unit_power(GENERATORS[name](rng))
    if channel > 0 and name != "noise":
        s = apply_channel(s, rng, channel)
    sigma2 = 10 ** (-snr_db / 10) if name != "noise" else 1.0
    noise = np.sqrt(sigma2 / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    return _unit_power(s + noise).astype(np.complex64)
