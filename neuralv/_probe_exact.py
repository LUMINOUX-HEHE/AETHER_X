"""Why aren't the exact-structure synthetic tasks at 100%?"""
from __future__ import annotations
import random
import numpy as np
from cortex2045 import Cortex2045


def make(n, fn, m=2000, seed=0, extra=800):
    rng = np.random.RandomState(seed)
    X = rng.randn(m + extra, n)
    y = fn(X).astype(float)
    return X, y


def parity5(X):
    return (np.prod(np.sign(X[:, :5]), axis=1) > 0).astype(float)


def interaction(X):
    return (X[:, 0] * X[:, 1] > 0).astype(float)


def radial(X):
    r = X[:, 0] ** 2 + X[:, 1] ** 2
    return (r > np.median(r)).astype(float)


for name, n, fn in (("parity5", 5, parity5), ("interaction", 2, interaction),
                    ("radial", 2, radial)):
    X, y = make(n, fn)
    Xtr, ytr, Xte, yte = X[:2000], y[:2000], X[2000:], y[2000:]
    for epochs in (10, 20):
        rng = random.Random(0)
        order = list(range(len(Xtr)))
        m = Cortex2045(n)
        for _ in range(epochs):
            rng.shuffle(order)
            for i in order:
                m.step(Xtr[i]); m.learn(ytr[i])
        acc = np.mean([m.predict(x) == yy for x, yy in zip(Xte, yte)])
        print(f"{name:>12} ep={epochs:>2}: acc={acc:.4f} "
              f"children={len(m.children)} experts={len(m.experts)} "
              f"deg={m.degree}", flush=True)