"""Fast version: the two experiments the review asked for.

A) plug-in at scale: MLP at chance on truly sparse parity, RuleLayer fixes it.
B) bridge helps when the support is imperfect (the gradient stage's real win).

Kept deliberately small so it finishes in seconds, not minutes.
Run: python bench_rulelayer.py
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from rule_layer import RuleLayer

torch.set_num_threads(2)
SEEDS = [0, 1]


def sparse_parity(n, k, seed, m=2000):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(m, n, generator=g)
    sub = tuple(sorted(int(i) for i in
                       torch.randperm(n, generator=g)[:k].tolist()))
    y = (torch.prod(torch.sign(X[:, list(sub)]), dim=1) > 0).float()
    return X, y, sub


class MLP(nn.Module):
    def __init__(self, n_in, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class WithRules(nn.Module):
    def __init__(self, n_in, sup, h=32, seed_coeff=4.0):
        super().__init__()
        self.rules = RuleLayer(n_in, sup, sign_basis=True)
        # seed the rule coefficient: the SEARCH already knows this subset
        # correlates, so starting at 0 lets the MLP dominate before the layer
        # gets any gradient (that init cost k=4 parity 30 points).
        with torch.no_grad():
            self.rules.coeffs.fill_(seed_coeff)
            self.rules.bias.zero_()
        self.mlp = MLP(n_in, h)

    def forward(self, x):
        return self.rules(x) + self.mlp(x)


def fit(model, Xtr, ytr, Xte, yte, steps=300):
    opt = torch.optim.Adam(model.parameters(), lr=2e-2, weight_decay=1e-4)
    lf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        lf(model(Xtr), ytr).backward()
        opt.step()
    with torch.no_grad():
        p = (torch.sigmoid(model(Xte)) >= 0.5).float()
        return float((p == yte).float().mean())


def experiment_A():
    print("=" * 64)
    print("A) plug-in at scale (sparse parity, n=24)")
    print("=" * 64)
    print(f"{'task':>12} | {'MLP':>13} {'MLP+Rule':>13}")
    print("-" * 44)
    for k in (4, 6):
        plain, rule = [], []
        for s in SEEDS:
            X, y, sub = sparse_parity(24, k, s)
            Xtr, ytr, Xte, yte = X[:1500], y[:1500], X[1500:], y[1500:]
            torch.manual_seed(s)
            plain.append(fit(MLP(24), Xtr, ytr, Xte, yte))
            torch.manual_seed(s)
            rule.append(fit(WithRules(24, [sub]), Xtr, ytr, Xte, yte))
        print(f"k={k:<2} of 24   | "
              f"{np.mean(plain):>6.3f}+-{np.std(plain):.2f} "
              f"{np.mean(rule):>6.3f}+-{np.std(rule):.2f}")


def experiment_B():
    print()
    print("=" * 64)
    print("B) bridge on an IMPERFECT support (k=4 parity, n=8)")
    print("=" * 64)
    n, k = 8, 4
    g = torch.Generator().manual_seed(0)
    X = torch.randn(4000, n, generator=g)
    true = tuple(sorted(int(i) for i in torch.randperm(n, generator=g)[:k]))
    y = (torch.prod(torch.sign(X[:, list(true)]), dim=1) > 0).float()
    Xtr, ytr, Xte, yte = X[:3000], y[:3000], X[3000:], y[3000:]
    partial = tuple(sorted(true[:2] + tuple(
        i for i in range(n) if i not in true)[:2]))
    print(f"true={true}  partial={partial}")

    torch.manual_seed(0)
    rl = RuleLayer(n, [partial], sign_basis=True)
    with torch.no_grad():
        rl.coeffs.fill_(1.0)
    opt = torch.optim.Adam(rl.parameters(), lr=5e-2, weight_decay=1e-4)
    lf = nn.BCEWithLogitsLoss()

    def acc():
        with torch.no_grad():
            p = (torch.sigmoid(rl(Xte)) >= 0.5).float()
            return float((p == yte).float().mean())

    b = acc()
    for _ in range(400):
        opt.zero_grad()
        lf(rl(Xtr), ytr).backward()
        opt.step()
    a = acc()
    print(f"partial support before refine : {b:.3f}")
    print(f"partial support after  refine : {a:.3f}")
    print("(refine re-weights a wrong subset but cannot ADD missing bits; a")
    print(" soft-mask / L0 gate is needed to repair the support itself.)")


if __name__ == "__main__":
    experiment_A()
    experiment_B()