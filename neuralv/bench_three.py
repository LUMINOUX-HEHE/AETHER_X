"""
bench_three.py -- FAST three-way report.

Arms
    C2045        Cortex2045 native (search + exact execution)
    MLP+Rule     MLP with a RuleLayer prepended (support from 2045 search)
    CNeuron+Rule CortexNeuron + RuleLayer (search -> gradient -> load back)

Tasks (continuous inputs, held-out test)
    parity5      prod(sign x0..x4) > 0        (exact rule exists)
    radial       x0^2 + x1^2 > median
    interaction  x0*x1 > 0

Kept tiny on purpose: 2 seeds, 1000 train / 500 test, few steps.
Run: python bench_three.py
"""
from __future__ import annotations
import random
import time
import numpy as np
import torch
import torch.nn as nn

from cortex2045 import Cortex2045
from cortex import CortexNeuron
from rule_layer import RuleLayer

torch.set_num_threads(2)
SEEDS = [0, 1]


def data(name, seed, m=1500):
    rng = np.random.RandomState(seed)
    if name == "parity5":
        X = rng.randn(m, 5)
        y = (np.prod(np.sign(X[:, :5]), 1) > 0).astype(float)
    elif name == "radial":
        X = rng.randn(m, 2)
        r = X[:, 0] ** 2 + X[:, 1] ** 2
        y = (r > np.median(r)).astype(float)
    else:
        X = rng.randn(m, 2)
        y = (X[:, 0] * X[:, 1] > 0).astype(float)
    return X[:1000], y[:1000], X[1000:], y[1000:]


def acc(p, y):
    return float(np.mean((np.asarray(p) >= 0.5).astype(float) == y))


# ---- search: get supports from a quick Cortex2045 pass ----
def search_supports(Xtr, ytr, seed):
    net = Cortex2045(Xtr.shape[1])
    r = random.Random(seed)
    order = list(range(len(Xtr)))
    t0 = time.perf_counter()
    for _ in range(4):
        r.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    sups = net._rule_supports()
    return sups, net, time.perf_counter() - t0


def arm_c2045(Xtr, ytr, Xte, yte, seed):
    net = Cortex2045(Xtr.shape[1])
    r = random.Random(seed)
    order = list(range(len(Xtr)))
    t0 = time.perf_counter()
    for _ in range(6):
        r.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    sec = time.perf_counter() - t0
    a = acc([net.predict(x) for x in Xte], yte)
    return a, net.macs / max(1, net.ticks), sec


class MLP(nn.Module):
    def __init__(self, n, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLPWithRule(nn.Module):
    def __init__(self, n, sups):
        super().__init__()
        self.rules = RuleLayer(n, sups, sign_basis=True)
        with torch.no_grad():
            self.rules.coeffs.fill_(3.0)
        self.mlp = MLP(n)

    def forward(self, x):
        return self.rules(x) + self.mlp(x)


def arm_mlp_rule(Xtr, ytr, Xte, yte, seed, sups):
    if not sups:
        sups = [tuple(range(min(5, Xtr.shape[1])))]
    torch.manual_seed(seed)
    net = MLPWithRule(Xtr.shape[1], sups)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    Xe = torch.tensor(Xte, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=2e-2)
    lf = nn.BCEWithLogitsLoss()
    t0 = time.perf_counter()
    for _ in range(200):
        opt.zero_grad()
        lf(net(Xt), yt).backward()
        opt.step()
    sec = time.perf_counter() - t0
    with torch.no_grad():
        p = (torch.sigmoid(net(Xe)) >= 0.5).float().numpy()
    macs = net.rules.macs() + Xtr.shape[1] * 32 + 32
    return acc(p, yte), macs, sec


def arm_cneuron_rule(Xtr, ytr, Xte, yte, seed, sups):
    # CortexNeuron + RuleLayer: search supports, gradient-refine, load back
    net = CortexNeuron(Xtr.shape[1])
    r = random.Random(seed)
    order = list(range(len(Xtr)))
    t0 = time.perf_counter()
    for _ in range(4):
        r.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    sec = time.perf_counter() - t0
    if sups:
        Xn = (Xtr - net.mean) / (np.sqrt(net.var) + 1e-6)
        rl = RuleLayer(Xtr.shape[1], sups, use_exponents=False)
        with torch.no_grad():
            for t, e in enumerate(e for e in net.experts if e.kind == "prod"):
                if t < len(sups):
                    rl.coeffs[t] = float(e.w)
        Xt = torch.tensor(np.asarray(Xn, dtype=np.float32))
        yt = torch.tensor(ytr, dtype=torch.float32)
        opt = torch.optim.Adam(rl.parameters(), lr=1e-2)
        lf = nn.BCEWithLogitsLoss()
        for _ in range(150):
            opt.zero_grad()
            lf(rl(Xt), yt).backward()
            opt.step()
        for t, e in enumerate(e for e in net.experts if e.kind == "prod"):
            if t < len(sups):
                e.w = float(rl.coeffs[t].detach())
        net.bias = float(rl.bias.detach())
    a = acc([net.predict(x) for x in Xte], yte)
    return a, net.macs / max(1, net.ticks), sec


def main():
    print("=" * 78)
    print("Cortex2045  vs  MLP+RuleLayer  vs  CortexNeuron+RuleLayer")
    print("=" * 78)
    hdr = (f"{'task':>12} | {'C2045':>7} {'MLP+Rule':>9} {'CNeu+Rule':>10} | "
           f"{'C2045mac':>9} {'searchS':>8}")
    print(hdr)
    print("-" * len(hdr))
    for name in ("parity5", "radial", "interaction"):
        a1, a2, a3, macs, secs = [], [], [], [], []
        for s in SEEDS:
            Xtr, ytr, Xte, yte = data(name, s)
            sups, _, sec = search_supports(Xtr, ytr, s)
            r1 = arm_c2045(Xtr, ytr, Xte, yte, s)
            r2 = arm_mlp_rule(Xtr, ytr, Xte, yte, s, sups)
            r3 = arm_cneuron_rule(Xtr, ytr, Xte, yte, s, sups)
            a1.append(r1[0]); a2.append(r2[0]); a3.append(r3[0])
            macs.append(r1[1]); secs.append(sec)
        print(f"{name:>12} | {np.mean(a1):>7.3f} {np.mean(a2):>9.3f} "
              f"{np.mean(a3):>10.3f} | {np.mean(macs):>9.1f} "
              f"{np.mean(secs):>8.2f}")


if __name__ == "__main__":
    main()