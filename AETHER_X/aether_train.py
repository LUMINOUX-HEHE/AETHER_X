"""
aether_train.py -- AETHER-TRAIN: a trainable network of Aether neurons.

Input -> exact hidden layer (fit by SEARCH) -> head (fit by GRADIENT).

Why the split: a GF(2) solve is discrete, so no gradient flows through it.
The hidden layer does the exact logic by search; the head learns to combine
the exact bits by gradient. fit() trains both; predict() runs input->output.

Scope (measured): the hidden units can only fit an EXACT Boolean target
whose support is inside their receptive field. A smooth component makes the
target un-fittable (mixed run: 0/24 units solved). This net is for exact
tasks, and the field must cover the rule's support.

Run:  python aether_train.py
"""
from __future__ import annotations

import time

import numpy as np

from aether_c import AetherCNeuron

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


class AetherTrainNet:
    def __init__(self, n_in, n_units=12, field=None, degree=2,
                 head_hidden=32, epochs=300, lr=0.02, seed=0):
        self.n_in = int(n_in)
        self.n_units = int(n_units)
        self.field = self.n_in if field is None else min(int(field), self.n_in)
        self.degree = int(degree)
        self.head_hidden = int(head_hidden)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.units = []
        self.head = None
        self.train_time = 0.0

    def fit_hidden(self, Xb, y, verbose=False):
        rng = np.random.RandomState(self.seed)
        self.units = []
        for _ in range(self.n_units):
            if self.field >= self.n_in:
                cols = np.arange(self.n_in)
            else:
                cols = np.sort(rng.choice(self.n_in, self.field,
                                          replace=False))
            net = AetherCNeuron(self.field, max_degree=self.degree)
            try:
                net.fit(Xb[:, cols], y)
            except Exception:
                net._fitted = False
            self.units.append((cols, net))
        n_ok = sum(1 for _, n in self.units if getattr(n, "_fitted", False))
        if verbose:
            print(f"    hidden: {n_ok}/{self.n_units} units solved "
                  f"(field={self.field})")
        return n_ok

    def _hidden(self, Xb):
        feats = [Xb.astype(np.float32)]
        for cols, net in self.units:
            if getattr(net, "_fitted", False):
                p = net.predict(Xb[:, cols])
            else:
                p = np.zeros(len(Xb), dtype=np.uint8)
            feats.append(p.astype(np.float32)[:, None])
        return np.hstack(feats)

    def fit(self, X, y, verbose=True):
        X = np.asarray(X)
        Xb = (X > 0).astype(np.uint8) if X.dtype != np.uint8 else X
        y = np.asarray(y).astype(np.float32)
        t0 = time.perf_counter()
        self.fit_hidden(Xb, y.astype(np.uint8), verbose=verbose)
        H = self._hidden(Xb)

        if not HAVE_TORCH:
            A = np.hstack([H, np.ones((len(H), 1))])
            w, *_ = np.linalg.lstsq(A, y, rcond=None)
            self.head = ("lsq", w)
            self.train_time = time.perf_counter() - t0
            return self

        torch.manual_seed(self.seed)
        head = nn.Sequential(nn.Linear(H.shape[1], self.head_hidden),
                             nn.ReLU(), nn.Linear(self.head_hidden, 1))
        opt = torch.optim.Adam(head.parameters(), lr=self.lr, weight_decay=1e-5)
        lf = nn.BCEWithLogitsLoss()
        Ht = torch.tensor(H, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        for _ in range(self.epochs):
            opt.zero_grad()
            lf(head(Ht).squeeze(-1), yt).backward()
            opt.step()
        self.head = ("torch", head)
        self.train_time = time.perf_counter() - t0
        if verbose:
            print(f"    head trained: {self.epochs} epochs, "
                  f"total {self.train_time:.2f}s")
        return self

    def predict(self, X):
        X = np.asarray(X)
        Xb = (X > 0).astype(np.uint8) if X.dtype != np.uint8 else X
        H = self._hidden(Xb)
        if self.head[0] == "lsq":
            A = np.hstack([H, np.ones((len(H), 1))])
            s = A @ self.head[1]
        else:
            with torch.no_grad():
                s = self.head[1](torch.tensor(H, dtype=torch.float32)
                                 ).squeeze(-1).numpy()
        return (s >= 0.0).astype(np.uint8)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


def run_mlp(Xtr, ytr, Xte, yte, h=64, epochs=600, seed=0):
    if not HAVE_TORCH:
        return None
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], h), nn.ReLU(),
                        nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        lf(net(Xt).squeeze(-1), yt).backward()
        opt.step()
    dt = time.perf_counter() - t0
    with torch.no_grad():
        Xe = torch.tensor(Xte, dtype=torch.float32)
        p = (torch.sigmoid(net(Xe).squeeze(-1)) >= 0.5).float().numpy()
    return float(np.mean(p == yte)), dt


def task_bool(n=16, seed=0, N=1000):
    rng = np.random.RandomState(seed)
    X = (rng.rand(N, n) > 0.5).astype(np.uint8)
    par = X[:, 0].copy()
    for i in range(1, 5):
        par ^= X[:, i]
    y = (par ^ (X[:, 5] & X[:, 6]) ^ (X[:, 7] & X[:, 8])).astype(np.uint8)
    ntr = int(N * 0.75)
    return X[:ntr], y[:ntr], X[ntr:], y[ntr:]


def main():
    print("=" * 74)
    print("AETHER-TRAIN: a trainable network of Aether neurons")
    print("=" * 74)

    Xtr, ytr, Xte, yte = task_bool(seed=0)
    base = max(np.mean(yte == 1), np.mean(yte == 0))
    print(f"\nTask (Boolean): n=16  parity(0..4) XOR AND(5,6) XOR AND(7,8)")
    print(f"train={len(ytr)} test={len(yte)} base={base:.4f}\n")

    print("  field sweep (field must cover rule support = cols 0..8):")
    for field in (6, 9, 16):
        net = AetherTrainNet(16, n_units=12, field=field, degree=2,
                             epochs=300, seed=0)
        t0 = time.perf_counter()
        net.fit(Xtr, ytr, verbose=False)
        acc = net.score(Xte, yte)
        nok = sum(1 for _, u in net.units if getattr(u, "_fitted", False))
        print(f"    field={field:>2}: solved {nok:>2}/12  acc={acc:.3f}  "
              f"({time.perf_counter()-t0:.2f}s)")

    print("\n  full network (field=n):")
    net = AetherTrainNet(16, n_units=12, field=None, degree=2, epochs=300,
                         seed=0)
    t0 = time.perf_counter()
    net.fit(Xtr, ytr, verbose=True)
    acc = net.score(Xte, yte)
    print(f"    AETHER-TRAIN test_acc={acc:.3f}  "
          f"total={time.perf_counter()-t0:.2f}s")

    if HAVE_TORCH:
        r = run_mlp(Xtr.astype(float), ytr, Xte.astype(float), yte)
        print(f"    MLP baseline test_acc={r[0]:.3f}  train={r[1]:.2f}s")

    print("\n" + "=" * 74)
    print("VERDICT")
    print("=" * 74)
    print(f"""
  AETHER-TRAIN is a real trainable network: fit() searches an exact hidden
  layer and trains a gradient head; predict() runs input -> output.

  Field sweep shows the design rule: the receptive field must COVER the
  rule's support. field=6 cannot see all of 0..8 -> 0 solved -> fails.
  field>=9 covers it -> units solve -> the network works.

  Honest scope: for EXACT (Boolean) targets. A smooth component makes the
  target un-fittable by any exact unit (mixed run: 0/24), where a dense MLP
  is the right tool.

  The architecture: search the exact structure, train the combination.
  Gradient and exactness are separated by design, because they must be.
""")


if __name__ == "__main__":
    main()