"""56 sınıf yarışı: kural ağacı, random forest, gradient boosting, CNN.

  python src/run_v2.py rules|rf|gb|cnn --n_train 5000 [--data data/v2] [--out experiments/v2]

Özellikler <out>/feat_<split>.npy olarak bir kez hesaplanır. Sonuç varsa koşu atlanır (kaldığı yerden devam).
n_train < 5000 ise her sınıfın ilk n_train örneği kullanılır. Doğrulama ve test her koşuda aynıdır.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from signals_v2 import CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("method", choices=("features", "rules", "rf", "gb", "cnn"))
ap.add_argument("--n_train", type=int, default=5000)
ap.add_argument("--data", default="data/v2")
ap.add_argument("--out", default="experiments/v2")
ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
ap.add_argument("--epochs", type=int, default=15)


def split_data(a, split):
    y = np.load(Path(a.data) / f"{split}_y.npy")
    snr = np.load(Path(a.data) / f"{split}_snr.npy")
    keep = np.ones(len(y), bool)
    if split == "train":
        per = len(y) // len(CLASSES)
        assert a.n_train <= per, f"veri setinde sınıf başına {per} örnek var"
        keep = (np.arange(len(y)) % per) < a.n_train
    return np.where(keep)[0], y, snr


def feats(a, split):
    p = Path(a.out) / f"feat_{split}.npy"
    if not p.exists():
        from features_v2 import features
        t0 = time.time()
        np.save(p, features(Path(a.data) / f"{split}_X.npy", a.jobs))
        print(f"özellikler {split}: {time.time() - t0:.0f} sn", flush=True)
    idx, y, snr = split_data(a, split)
    return np.load(p)[idx], y[idx], snr[idx]


def report(a, pred, val_acc, extra):
    idx, y, snr = split_data(a, "test")
    edges = np.linspace(snr.min().round(), snr.max().round(), 7)
    b = np.clip(np.digitize(snr, edges) - 1, 0, 5)
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(cm, (y, pred), 1)
    res = dict(method=a.method, n_train=a.n_train, n_classes=len(CLASSES), val_acc=float(val_acc),
               test_acc=float((pred == y).mean()), snr_edges=edges.tolist(),
               snr_acc=[float((pred[b == i] == y[b == i]).mean()) for i in range(6)],
               per_class={c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(CLASSES)},
               confusion=cm.tolist(), **extra)
    json.dump(res, open(Path(a.out) / f"{a.method}_n{a.n_train}.json", "w"))
    print(f"{a.method} n={a.n_train}: doğrulama {res['val_acc']:.3f}  test {res['test_acc']:.3f}  "
          + " ".join(f"{v:.2f}" for v in res["snr_acc"]), flush=True)


def classic(a):
    t0 = time.time()
    Ftr, ytr, _ = feats(a, "train")
    Fva, yva, _ = feats(a, "val")
    Fte, _, _ = feats(a, "test")
    if a.method == "rules":
        from rules_v2 import RuleTree
        m = RuleTree(CLASSES).fit(Ftr, ytr)
        cfg = dict(model="şema ağacı, düğüm başına sığ eşik")
    elif a.method == "rf":
        from sklearn.ensemble import RandomForestClassifier
        cfg = dict(n_estimators=100, min_samples_leaf=5, random_state=0)      # bellek sınırı için
        m = RandomForestClassifier(n_jobs=a.jobs, **cfg).fit(Ftr, ytr)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        # lr 0.1 ve düzenlileştirmesiz eğitim tür başına >=1000 örnekte çöküyordu (docs/PROJECT_LOG.md)
        cfg = dict(max_iter=100, learning_rate=0.05, l2_regularization=1.0, min_samples_leaf=100,
                   max_leaf_nodes=31, early_stopping=False, random_state=0)
        m = HistGradientBoostingClassifier(**cfg).fit(Ftr, ytr)
    val_acc = (m.predict(Fva) == yva).mean()
    report(a, m.predict(Fte), val_acc, dict(config=cfg, seconds=time.time() - t0))


def cnn(a):
    import torch
    from torch import nn
    from model import SmallCNN, block

    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("cihaz:", dev, flush=True)
    W, BS, LR = 48, 256, 2e-3
    model = SmallCNN(len(CLASSES), W)
    # 4096 örnek için iki blok daha: toplam 6
    model.features = nn.Sequential(*model.features, block(W * 4, W * 4), block(W * 4, W * 4))
    model.to(dev)

    def load(split):
        idx, y, _ = split_data(a, split)
        X = np.load(Path(a.data) / f"{split}_X.npy", mmap_mode="r")
        return torch.from_numpy(np.asarray(X[idx])), torch.from_numpy(y[idx])

    Xtr, ytr = load("train")
    Xva, yva = load("val")
    Xte, _ = load("test")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss()
    ck = Path(a.out) / f"cnn_n{a.n_train}.pt"
    start, hist, spent = 0, [], 0.0
    if ck.exists():
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start, hist, spent = s["epoch"], s["hist"], s["seconds"]
        print("kayıttan devam: epoch", start, flush=True)

    @torch.no_grad()
    def predict(X):
        model.eval()
        return torch.cat([model(X[i:i + 512].to(dev).float()).argmax(1).cpu() for i in range(0, len(X), 512)])

    for ep in range(start, a.epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(ep))
        for i in range(0, len(perm), BS):
            j = perm[i:i + BS]
            if len(j) < 2:
                continue
            loss = loss_fn(model(Xtr[j].to(dev).float()), ytr[j].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        hist.append(float((predict(Xva) == yva).float().mean()))
        spent += time.time() - t0
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep + 1, hist=hist, seconds=spent), ck)
        print(f"epoch {ep + 1}/{a.epochs}  val {hist[-1]:.3f}  ({spent:.0f} sn)", flush=True)
    cfg = dict(width=W, blocks=6, batch=BS, lr=LR, epochs=a.epochs, seed=0,
               n_params=sum(p.numel() for p in model.parameters()))
    report(a, predict(Xte).numpy(), hist[-1], dict(config=cfg, seconds=spent, device=str(dev), val_hist=hist))


if __name__ == "__main__":
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    done = Path(a.out) / f"{a.method}_n{a.n_train}.json"
    if a.method == "features":
        for s in ("train", "val", "test"):
            feats(a, s)
    elif done.exists():
        print("zaten var, atlandı:", done)
    else:
        cnn(a) if a.method == "cnn" else classic(a)
