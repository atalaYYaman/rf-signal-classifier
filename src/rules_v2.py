"""Kural ağacı (kademe a): dallanma yapısı şemadaki karar ağacından, eşikler eğitim verisinden.

Her düğüm yalnızca şemanın o düğüm için adını verdiği özelliklere bakar ve sığ bir eşik ağacı
(derinlik = ceil(log2(dal sayısı)) + 1) ile dalı seçer. Ağacın şekli elle yazılıdır, öğrenilmez.
"""
import math

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from features_v2 import NAMES


def node(feats, *kids):
    return dict(f=feats.split(), k=list(kids))


C1 = node("line2_db line3_db lines_hi line_gap csr n_lines sfm", "tone", "sq", "tri", "saw")
C2 = node("fi_peaks fi_bimod fi_std fi_std_smooth st_jumps obw fispec_db pow2_db bw90", "msk", "gfsk", "fsk2", "mfsk", "rtty")
C3 = node("obw bw90 fi_std fi_kurt fispec_db fispec_f lines_hi line_gap fi_peaks st_cen_std", "wbfm", "fmst", "fmtone", "nbfm", "afsk", "dtmf")
C0 = node("csr n_lines lines_hi obw fi_peaks fi_bimod fi_std st_jumps fispec_db", C1, C2, C3)

V1 = node("amp_peaks sym mirror csr obw bw90 env_fi_corr cv_a", "am", "cquam", "vsb", "mask")
V2 = node("sym mirror csr", "ssb", "isb")
V4 = node("cyc_db env_f env_db obw bw90 ac_long ac_lag env_ac", "bpsk", "psk31", "dsbsc", "dsss")
V5 = node("cv_a kurt_a p10_p90 c40 c42 pow4_db dpow4_db", "qpsk", "oqpsk", "pi4")
S2 = node("c20 c40 c42 kurt_a amp_peaks p10_p90", "qam16", "qam64", "qam256", "apsk")
G0 = node("cp_abs cp_peak lag64 obw bw90 spec_cv sfm kurt_a", "ofdm", "fbmc", "jnoise")
V3 = node("pow2_db pow4_db pow8_db dpow4_db cyc_db c20 c40 obw bw90 sfm kurt_a", V4, V5, "psk8", S2, G0)
V0 = node("csr sym mirror n_lines lines_hi c20", V1, V2, V3)

N3 = node("cv_a kurt_a p10_p90", C0, V0)

P1 = node("on_fi_std on_slope on_r2 on_resid on_jumps st_jumps pw_mean ac_long env_ac fi_peaks",
          "rpulse", "lfm", "nlfm", "barker", "polyph", "stepf", "agile", "jdrfm")
P2 = node("pw_cv pw_mean n_pulses duty", "morse", "ook")
P3 = node("pri_cv pw_cv amp_cv", "pam", "pwm", "ppm")
P0 = node("duty n_pulses pw_mean pw_cv pri_cv amp_cv on_fi_std kurt_a st_flat", P1, P2, P3, "jpulse", "impulse")

CHIRP = node("st_lin st_cen_std obw bw90 env_ac ac_lag fispec_f", "css", "fmcw", "jsweep")
N1 = node("duty n_pulses st_pow_cv st_step st_jumps st_lin st_cen_std cv_a kurt_a fi_kurt", "fhss", CHIRP, P0, N3)
ROOT = node("sfm pmr_db kurt_a cv_a lines_hi st_flat ac_long", "noise", N1)


def leaves(t):
    return [t] if isinstance(t, str) else [c for k in t["k"] for c in leaves(k)]


class RuleTree:
    def __init__(self, classes):
        assert sorted(leaves(ROOT)) == sorted(classes), "ağaç her sınıfı tam bir kez içermeli"
        self.id = {c: i for i, c in enumerate(classes)}

    def fit(self, F, y):
        def rec(t):
            if isinstance(t, str):
                return self.id[t]
            branch = np.full(len(self.id), -1)
            for b, k in enumerate(t["k"]):
                branch[[self.id[c] for c in leaves(k)]] = b
            m = branch[y] >= 0
            cols = [NAMES.index(f) for f in t["f"]]
            clf = DecisionTreeClassifier(max_depth=math.ceil(math.log2(len(t["k"]))) + 1, min_samples_leaf=50,
                                         class_weight="balanced", random_state=0)
            clf.fit(F[m][:, cols], branch[y[m]])
            return clf, cols, [rec(k) for k in t["k"]]
        self.tree = rec(ROOT)
        return self

    def predict(self, F):
        out = np.empty(len(F), dtype=int)

        def rec(t, rows):
            if not isinstance(t, tuple):
                out[rows] = t
                return
            clf, cols, kids = t
            b = clf.predict(F[rows][:, cols])
            for i, k in enumerate(kids):
                if (b == i).any():
                    rec(k, rows[b == i])
        rec(self.tree, np.arange(len(F)))
        return out
