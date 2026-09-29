"""Tiny, fast: does the gradient stage help Cortex2045 itself? 1 seed."""
import random
import time
import numpy as np
import torch
from cortex2045 import Cortex2045

torch.set_num_threads(2)


def make(n, fn, noise, seed, m=1200):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, n)
    y = fn(X).astype(float)
    if noise:
        f = rng.rand(m) < noise
        y[f] = 1 - y[f]
    return X[:900], y[:900], X[900:], y[900:]


def train(X, y, seed, epochs=4):
    net = Cortex2045(X.shape[1])
    r = random.Random(seed)
    order = list(range(len(X)))
    for _ in range(epochs):
        r.shuffle(order)
        for i in order:
            net.step(X[i])
            net.learn(y[i])
    return net


def acc(net, X, y):
    return float(np.mean([net.predict(x) == yy for x, yy in zip(X, y)]))


def refine(net, Xtr, ytr, Xte, yte):
    if not net._rule_supports():
        return None
    Xt = np.asarray(Xtr, np.float32)
    rl = net.fit_rule_layer(Xt, ytr, steps=150, use_exponents=False)
    net.load_rule_layer(rl)
    return acc(net, Xte, yte)


TASKS = {
    "radial": (2, lambda X: (X[:, 0] ** 2 + X[:, 1] ** 2 >
                             np.median(X[:, 0] ** 2 + X[:, 1] ** 2))),
    "parity5": (5, lambda X: (np.prod(np.sign(X[:, :5]), axis=1) > 0)),
}

for name, (n, fn) in TASKS.items():
    for noise in (0.0, 0.2):
        Xtr, ytr, Xte, yte = make(n, fn, noise, 0)
        t0 = time.perf_counter()
        net = train(Xtr, ytr, 0)
        nat = acc(net, Xte, yte)
        sup = net._rule_supports()
        ref = refine(net, Xtr, ytr, Xte, yte)
        dt = time.perf_counter() - t0
        refs = f"{ref:.3f}" if ref is not None else "  n/a"
        print(f"{name:>9} noise={noise:.1f}  native={nat:.3f}  "
              f"refined={refs}  supports={sup}  {dt:.1f}s", flush=True)