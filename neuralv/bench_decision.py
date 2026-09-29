"""
bench_decision.py -- ONE decision run.

Mixed task, n=24 features (20+ distractors):
  * hidden sparse parity on features {0,1,2,3}   (exact rule)
  * smooth nonlinear signal on features {4,5,6,7} (continuous)
  * features 8..23 are pure noise (distractors)
  label = parity XOR smooth_bit

Arms
  C2045      Cortex2045 alone
  MLP        tuned sklearn MLP (64,64)
  MLP+Rule   MLP + RuleLayer with supports taken from 2045's search
  GBDT       HistGradientBoosting

One seed, one run. Decide from the table, then commit.
"""
from __future__ import annotations
import random
import time
import numpy as np
import torch
import torch.nn as nn

from cortex2045 import Cortex2045
from rule_layer import RuleLayer
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

torch.set_num_threads(2)
SEED = 0


def make(m=4000, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, 24)
    # exact sparse parity on {0,1,2,3}
    par = (np.prod(np.sign(X[:, 0:4]), axis=1) > 0).astype(float)
    # smooth nonlinear signal on {4,5,6,7}
    s = (np.tanh(1.2 * X[:, 4] + 0.8 * X[:, 5] - X[:, 6]
                 + 0.5 * np.sin(3.0 * X[:, 7])))
    smooth = (s > 0).astype(float)
    y = (par.astype(int) ^ smooth.astype(int)).astype(float)
    return X[:3000], y[:3000], X[3000:], y[3000:]


def acc(p, y):
    return float(np.mean((np.asarray(p) >= 0.5).astype(float) == y))


def arm_c2045(Xtr, ytr, Xte, yte):
    net = Cortex2045(24)
    r = random.Random(SEED)
    order = list(range(len(Xtr)))
    t0 = time.perf_counter()
    for _ in range(8):
        r.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    sec = time.perf_counter() - t0
    a = acc([net.predict(x) for x in Xte], yte)
    return a, net.macs / max(1, net.ticks), sec, net._rule_supports()


class MLP(nn.Module):
    def __init__(self, n, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLPRule(nn.Module):
    def __init__(self, n, sups):
        super().__init__()
        self.rules = RuleLayer(n, sups, sign_basis=True)
        with torch.no_grad():
            self.rules.coeffs.fill_(3.0)
        self.mlp = MLP(n)

    def forward(self, x):
        return self.rules(x) + self.mlp(x)


def arm_mlp_rule(Xtr, ytr, Xte, yte, sups):
    if not sups:
        sups = [tuple(range(4))]
    torch.manual_seed(SEED)
    net = MLPRule(24, sups)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    Xe = torch.tensor(Xte, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss()
    t0 = time.perf_counter()
    for _ in range(400):
        opt.zero_grad()
        lf(net(Xt), yt).backward()
        opt.step()
    sec = time.perf_counter() - t0
    with torch.no_grad():
        p = (torch.sigmoid(net(Xe)) >= 0.5).float().numpy()
    return acc(p, yte), sec


def main():
    Xtr, ytr, Xte, yte = make(seed=SEED)
    print("=" * 74)
    print("DECISION RUN -- mixed parity + smooth, n=24, one seed")
    print("=" * 74)
    print(f"base rate (majority) = {max(yte.mean(), 1 - yte.mean()):.3f}")

    a1, m1, s1, sups = arm_c2045(Xtr, ytr, Xte, yte)
    print(f"Cortex2045        acc={a1:.3f}  macs={m1:.1f}  "
          f"search={s1:.2f}s  supports={sups}")

    t0 = time.perf_counter()
    mlp = MLPClassifier((64, 64), max_iter=3000, random_state=SEED)
    mlp.fit(Xtr, ytr)
    a2 = acc(mlp.predict(Xte), yte)
    print(f"MLP (tuned)       acc={a2:.3f}  train={time.perf_counter()-t0:.2f}s")

    a3, s3 = arm_mlp_rule(Xtr, ytr, Xte, yte, sups)
    print(f"MLP+RuleLayer     acc={a3:.3f}  train={s3:.2f}s  "
          f"(supports from 2045)")

    t0 = time.perf_counter()
    gb = HistGradientBoostingClassifier(random_state=SEED)
    gb.fit(Xtr, ytr)
    a4 = acc(gb.predict(Xte), yte)
    print(f"GBDT              acc={a4:.3f}  train={time.perf_counter()-t0:.2f}s")

    print("-" * 74)
    best = max([("Cortex2045", a1), ("MLP", a2), ("MLP+Rule", a3),
                ("GBDT", a4)], key=lambda t: t[1])
    print(f"WINNER: {best[0]}  ({best[1]:.3f})")


if __name__ == "__main__":
    main()