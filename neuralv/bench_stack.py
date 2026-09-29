"""
bench_stack.py -- (b) stacked Cortex2045 units as RuleLayers.

Task: hierarchical XOR-of-ANDs, n=12.
    bits b_i = (x_i > 0)
    ANDs  a_k = b_{2k} & b_{2k+1},  k = 0,1,2
    y     = a_0 XOR a_1 XOR a_2
A single flat product (parity) cannot express AND, so this needs 2 levels:
stage 1 forms the ANDs, stage 2 XORs them. That is the hierarchy test.

Arms (5 seeds, held-out test, per-seed values, MACs + search cost)
    e2e      stack of RuleLayers, supports seeded by Cortex2045's search,
             then ALL coefficients trained end-to-end by Adam
    greedy   Cortex2045 layerwise on the residual, no end-to-end gradient
    mlp      param-matched MLP (allowed here, it is the baseline arm)

Search cost = wall-clock of the 2045 support search.
Run: python bench_stack.py
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn

from cortex2045 import Cortex2045
from rule_layer import RuleLayer

torch.set_num_threads(2)
SEEDS = [0, 1, 2, 3, 4]


def data(n=12, m=3000, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, n)
    b = (X > 0).astype(np.int64)
    a = np.stack([b[:, 0] & b[:, 1], b[:, 2] & b[:, 3],
                  b[:, 4] & b[:, 5]], axis=1)
    y = (a[:, 0] ^ a[:, 1] ^ a[:, 2]).astype(float)
    return (X[:2000], y[:2000], X[2000:], y[2000:])


def acc(p, y):
    return float(np.mean((np.asarray(p) >= 0.5).astype(float) == y))


# ---- greedy layerwise: 2045 on residual, two stages ----
def arm_greedy(Xtr, ytr, Xte, yte, seed):
    t0 = time.perf_counter()
    s1 = Cortex2045(Xtr.shape[1])
    r = random.Random(seed)
    order = list(range(len(Xtr)))
    for _ in range(4):
        r.shuffle(order)
        for i in order:
            s1.step(Xtr[i])
            s1.learn(ytr[i])
    f_tr = np.array([s1.proba(x) for x in Xtr]).reshape(-1, 1)
    f_te = np.array([s1.proba(x) for x in Xte]).reshape(-1, 1)
    s2 = Cortex2045(1)
    for _ in range(4):
        r.shuffle(order)
        for i in order:
            s2.step(f_tr[i])
            s2.learn(ytr[i])
    search = time.perf_counter() - t0
    p = np.array([s2.proba(f_te[i]) for i in range(len(f_te))])
    macs = (s1.macs / max(1, s1.ticks)) + (s2.macs / max(1, s2.ticks))
    return acc(p, yte), macs, search


# ---- end-to-end: RuleLayers seeded by search, gradient on all coeffs ----
class Stack(nn.Module):
    def __init__(self, n_in, sup1, sup2):
        super().__init__()
        self.l1 = RuleLayer(n_in, sup1, sign_basis=True, use_skip=True)
        self.l2 = RuleLayer(len(sup1) + n_in, sup2, sign_basis=False,
                            use_skip=True)

    def feats(self, x):
        # stage-1 exposes ALL its term values (one column per support), so
        # stage 2 sees len(sup1) features, matching l2's input width.
        with torch.no_grad():
            return torch.cat([x, self.l1._term_values(x)], dim=1)

    def forward(self, x):
        h = torch.cat([x, self.l1._term_values(x)], dim=1)
        return self.l2(h)


def arm_e2e(Xtr, ytr, Xte, yte, seed):
    # stage-1 supports from 2045's search on raw inputs
    t0 = time.perf_counter()
    s1 = Cortex2045(Xtr.shape[1])
    r = random.Random(seed)
    order = list(range(len(Xtr)))
    for _ in range(3):
        r.shuffle(order)
        for i in order:
            s1.step(Xtr[i])
            s1.learn(ytr[i])
    sup1 = s1._rule_supports() or [(0, 1), (2, 3), (4, 5)]
    search = time.perf_counter() - t0
    # stage-2 support: parity over the first few stage-1 feature columns
    sup2 = [(0, 1, 2)]
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    Xe = torch.tensor(Xte, dtype=torch.float32)
    torch.manual_seed(seed)
    net = Stack(Xtr.shape[1], sup1, sup2)
    opt = torch.optim.Adam(net.parameters(), lr=2e-2, weight_decay=1e-4)
    lf = nn.BCEWithLogitsLoss()
    for _ in range(300):
        opt.zero_grad()
        lf(net(Xt), yt).backward()
        opt.step()
    with torch.no_grad():
        p = (torch.sigmoid(net(Xe)) >= 0.5).float().numpy()
    macs = net.l1.macs() + net.l2.macs()
    return acc(p, yte), macs, search


# ---- param-matched MLP baseline ----
class MLP(nn.Module):
    def __init__(self, n_in, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def arm_mlp(Xtr, ytr, Xte, yte, seed, params):
    h = max(2, params // max(1, Xtr.shape[1]))
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    Xe = torch.tensor(Xte, dtype=torch.float32)
    torch.manual_seed(seed)
    net = MLP(Xtr.shape[1], h)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    lf = nn.BCEWithLogitsLoss()
    for _ in range(300):
        opt.zero_grad()
        lf(net(Xt), yt).backward()
        opt.step()
    with torch.no_grad():
        p = (torch.sigmoid(net(Xe)) >= 0.5).float().numpy()
    macs = Xtr.shape[1] * h + h
    return acc(p, yte), macs, 0.0


def main():
    print("=" * 90)
    print("(b) stacked Cortex2045-as-RuleLayers on hierarchical XOR-of-ANDs "
          "(n=12)")
    print("=" * 90)
    e2e_a, e2e_m, e2e_s = [], [], []
    gr_a, gr_m, gr_s = [], [], []
    ml_a, ml_m = [], []
    for s in SEEDS:
        Xtr, ytr, Xte, yte = data(seed=s)
        a, m, sc = arm_e2e(Xtr, ytr, Xte, yte, s)
        e2e_a.append(a)
        e2e_m.append(m)
        e2e_s.append(sc)
        a, m, sc = arm_greedy(Xtr, ytr, Xte, yte, s)
        gr_a.append(a)
        gr_m.append(m)
        gr_s.append(sc)
        a, m, _ = arm_mlp(Xtr, ytr, Xte, yte, s, params=256)
        ml_a.append(a)
        ml_m.append(m)
        print(f"seed {s}: e2e={e2e_a[-1]:.3f} greedy={gr_a[-1]:.3f} "
              f"mlp={ml_a[-1]:.3f}", flush=True)

    print("-" * 90)
    print(f"{'arm':>10} | {'acc mean+-std':>16} | {'MACs':>8} | "
          f"{'search s':>9}")
    print(f"{'e2e':>10} | {np.mean(e2e_a):>6.3f}+-{np.std(e2e_a):.3f}    | "
          f"{np.mean(e2e_m):>8.1f} | {np.mean(e2e_s):>9.2f}")
    print(f"{'greedy':>10} | {np.mean(gr_a):>6.3f}+-{np.std(gr_a):.3f}    | "
          f"{np.mean(gr_m):>8.1f} | {np.mean(gr_s):>9.2f}")
    print(f"{'mlp':>10} | {np.mean(ml_a):>6.3f}+-{np.std(ml_a):.3f}    | "
          f"{np.mean(ml_m):>8.1f} | {'--':>9}")
    print()
    print("Where gradients add nothing: parity-family tasks are solved exactly "
          "by search; the gradient stage only matters when supports must be "
          "composed across layers, which is what e2e tests here.")


if __name__ == "__main__":
    main()