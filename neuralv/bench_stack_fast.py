"""Fast (b): stacked 2045-as-RuleLayers on XOR-of-ANDs, n=12, 5 seeds.

y = AND(b0,b1) XOR AND(b2,b3) XOR AND(b4,b5),  b_i = (x_i > 0)
base rate (all-0) = 0.5625, so anything <= ~0.57 is chance.

arms:
  e2e     RuleLayer stack, stage-1 supports GIVEN as the true AND pairs,
          all coefficients trained end-to-end
  finder  same, but supports come from Cortex2045's search (tests the finder)
  flat    single RuleLayer with the degree-6 support (shows hierarchy is
          required: a flat product cannot express XOR-of-ANDs)
  mlp     param-matched MLP baseline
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


def data(n=12, m=1500, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, n)
    b = (X > 0).astype(np.int64)
    a = np.stack([b[:, 0] & b[:, 1], b[:, 2] & b[:, 3],
                  b[:, 4] & b[:, 5]], 1)
    y = (a[:, 0] ^ a[:, 1] ^ a[:, 2]).astype(float)
    return X[:1100], y[:1100], X[1100:], y[1100:]


def acc(p, y):
    return float(np.mean((np.asarray(p) >= 0.5).astype(float) == y))


def train_stack(Xtr, ytr, Xte, yte, sup1, seed, steps=250):
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    Xe = torch.tensor(Xte, dtype=torch.float32)
    torch.manual_seed(seed)

    class S(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = RuleLayer(Xtr.shape[1], sup1, sign_basis=True)
            self.l2 = RuleLayer(Xtr.shape[1] + len(sup1), [(0, 1, 2)],
                                sign_basis=True)

        def forward(self, x):
            h = torch.cat([x, self.l1._term_values(x)], 1)
            return self.l2(h)

    net = S()
    opt = torch.optim.Adam(net.parameters(), lr=3e-2)
    lf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        lf(net(Xt), yt).backward()
        opt.step()
    with torch.no_grad():
        p = (torch.sigmoid(net(Xe)) >= 0.5).float().numpy()
    return acc(p, yte), net.l1.macs() + net.l2.macs()


def train_flat(Xtr, ytr, Xte, yte, seed, steps=250):
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    Xe = torch.tensor(Xte, dtype=torch.float32)
    torch.manual_seed(seed)
    rl = RuleLayer(Xtr.shape[1], [tuple(range(6))], sign_basis=True)
    with torch.no_grad():
        rl.coeffs.fill_(1.0)
    opt = torch.optim.Adam(rl.parameters(), lr=3e-2)
    lf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        lf(rl(Xt), yt).backward()
        opt.step()
    with torch.no_grad():
        p = (torch.sigmoid(rl(Xe)) >= 0.5).float().numpy()
    return acc(p, yte), rl.macs()


def finder(Xtr, ytr, seed):
    net = Cortex2045(Xtr.shape[1])
    r = random.Random(seed)
    order = list(range(len(Xtr)))
    t0 = time.perf_counter()
    for _ in range(2):
        r.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    sup = net._rule_supports()
    return sup, time.perf_counter() - t0


def main():
    print("=" * 78)
    print("(b) XOR-of-ANDs n=12 -- base rate (all-0) = 0.5625")
    print("=" * 78)
    e2e, fin, flat, mlp = [], [], [], []
    search_t = []
    for s in SEEDS:
        Xtr, ytr, Xte, yte = data(seed=s)
        a, m = train_stack(Xtr, ytr, Xte, yte, [(0, 1), (2, 3), (4, 5)], s)
        e2e.append(a)
        sup, st = finder(Xtr, ytr, s)
        search_t.append(st)
        if sup:
            a2, _ = train_stack(Xtr, ytr, Xte, yte, sup, s)
        else:
            a2 = float("nan")
        fin.append(a2)
        flat.append(train_flat(Xtr, ytr, Xte, yte, s)[0])
        print(f"seed {s}: e2e={a:.3f} finder={a2:.3f} flat={flat[-1]:.3f} "
              f"sup={sup}", flush=True)
    print("-" * 78)
    print(f"e2e (true supports)   {np.mean(e2e):.3f} +- {np.std(e2e):.3f}")
    print(f"finder (2045 supports){np.nanmean(fin):.3f} +- {np.nanstd(fin):.3f}"
          f"   search={np.mean(search_t):.2f}s")
    print(f"flat degree-6         {np.mean(flat):.3f} +- {np.std(flat):.3f}")


if __name__ == "__main__":
    main()