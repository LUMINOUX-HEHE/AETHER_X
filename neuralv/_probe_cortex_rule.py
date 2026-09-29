"""Cortex2045 alone vs Cortex2045 + RuleLayer, on clean and noisy parity.

Shows WHERE the layer helps 2045 and where it cannot (yet).
"""
import random
import numpy as np
from cortex2045 import Cortex2045


def make(n, k, noise, seed, m=3000):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, n)
    sub = rng.choice(n, k, replace=False)
    y = (np.prod(np.sign(X[:, sub]), axis=1) > 0).astype(float)
    flip = rng.rand(m) < noise
    y[flip] = 1.0 - y[flip]
    return X, y, sub


def train(X, y, seed):
    net = Cortex2045(X.shape[1])
    r = random.Random(seed)
    order = list(range(len(X)))
    for _ in range(6):
        r.shuffle(order)
        for i in order:
            net.step(X[i])
            net.learn(y[i])
    return net


for noise in (0.0, 0.15, 0.30):
    X, y, sub = make(8, 4, noise, 0)
    Xtr, ytr, Xte, yte = X[:2200], y[:2200], X[2200:], y[2200:]
    net = train(Xtr, ytr, 0)
    acc0 = np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)])
    tag = "exact" if net._exact else "inexact"
    print(f"noise={noise:.2f}  Cortex2045 alone      test={acc0:.3f}  ({tag})")
    if net._rule_supports():
        rl = net.fit_rule_layer(Xtr, ytr, steps=300)
        acc1 = np.mean([rl(x) for x in []] or [0])  # placeholder
        import torch
        with torch.no_grad():
            p = (torch.sigmoid(rl(torch.tensor(Xte, dtype=torch.float32)))
                 >= 0.5).float().numpy()
        print(f"noise={noise:.2f}  Cortex2045 -> RuleLayer test="
              f"{np.mean(p == yte):.3f}  supports={net._rule_supports()}")
    else:
        print(f"noise={noise:.2f}  (no product support discovered)")