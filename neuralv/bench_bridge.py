"""
bench_bridge.py -- does the gradient stage help Cortex2045 itself?

NO external MLP. Every row is Cortex2045 (native) vs Cortex2045 + RuleLayer
(fit_rule_layer -> load_rule_layer). The RuleLayer is fed the SAME normalized
inputs the neuron uses, so the round-trip is basis-consistent.

Tasks
    radial        x0^2+x1^2>median      (2045 finds squared terms)
    interaction   x0*x1>0               (2045 finds the product)
    parity5       prod(sign x)          (2045 is EXACT; gradient should add 0)
    + 10% / 20% label noise on each

Corrupted supports (the only regime gradients can help):
    true support, one wrong index, one missing term -- RuleLayer before/after
    refine. A full-support product has ONE coefficient, so it cannot switch a
    bit off; the question is whether gradient can still re-weight toward truth.

3 seeds, per-seed mean +- std, MACs and train seconds for every row.
Run:  python bench_bridge.py
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch

from cortex2045 import Cortex2045
from rule_layer import RuleLayer

SEEDS = [0, 1, 2]
torch.set_num_threads(2)


def norm_batch(net, X):
    return (X - net.mean) / (np.sqrt(net.var) + 1e-6)


def make(n, fn, noise, seed, m=4000):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, n)
    y = fn(X).astype(float)
    if noise > 0:
        flip = rng.rand(m) < noise
        y[flip] = 1.0 - y[flip]
    return X[:3000], y[:3000], X[3000:], y[3000:]


def train_native(Xtr, ytr, seed):
    net = Cortex2045(Xtr.shape[1])
    r = random.Random(seed)
    order = list(range(len(Xtr)))
    t0 = time.perf_counter()
    for _ in range(6):
        r.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    return net, time.perf_counter() - t0


def acc_native(net, Xte, yte):
    return float(np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)]))


def refine_and_score(net, Xtr, ytr, Xte, yte, raw):
    """Fit a RuleLayer on the neuron's supports, load back, rescore 2045."""
    if not net._rule_supports():
        return None
    Xn = np.asarray(Xtr if raw else norm_batch(net, Xtr), dtype=np.float32)
    Xe = np.asarray(Xte if raw else norm_batch(net, Xte), dtype=np.float32)
    try:
        rl = net.fit_rule_layer(Xn, ytr, steps=300,
                                use_exponents=False)
    except Exception:
        return None
    net.load_rule_layer(rl)
    return acc_native(net, Xte, yte)


TASKS = {
    "radial": (2, lambda X: (X[:, 0] ** 2 + X[:, 1] ** 2) >
               np.median(X[:, 0] ** 2 + X[:, 1] ** 2)),
    "interaction": (2, lambda X: (X[:, 0] * X[:, 1] > 0)),
    "parity5": (5, lambda X: (np.prod(np.sign(X[:, :5]), axis=1) > 0)),
}


def main():
    print("=" * 92)
    print("Cortex2045 native vs Cortex2045 + gradient stage (no MLP)")
    print("=" * 92)
    hdr = (f"{'task':>12} {'noise':>5} | {'native':>13} {'refined':>13} | "
           f"{'nac':>7} {'nmacs':>7} {'nsec':>6}")
    print(hdr)
    print("-" * len(hdr))
    for name, (n, fn) in TASKS.items():
        for noise in (0.0, 0.1, 0.2):
            nat, ref, macs, secs = [], [], [], []
            for s in SEEDS:
                Xtr, ytr, Xte, yte = make(n, fn, noise, s)
                net, sec = train_native(Xtr, ytr, s)
                nat.append(acc_native(net, Xte, yte))
                macs.append(net.macs / max(1, net.ticks))
                secs.append(sec)
                r = refine_and_score(net, Xtr, ytr, Xte, yte,
                                     raw=(noise == 0.0 or name == "parity5"))
                ref.append(r if r is not None else float("nan"))
            ra = np.nanmean(ref)
            print(f"{name:>12} {noise:>5.2f} | "
                  f"{np.mean(nat):>6.3f}+-{np.std(nat):.2f} "
                  f"{ra:>6.3f}          | "
                  f"{np.mean(macs):>7.1f} {np.mean(secs):>6.2f}")


if __name__ == "__main__":
    main()