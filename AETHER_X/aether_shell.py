"""
aether_shell.py -- AETHER-X + a differentiable shell (the RuleLayer idea).

PLAIN AETHER-X
  features = bits + AND-pairs -> GF(2) EXACT solve (boolean only).

AETHER-SHELL
  features = raw continuous inputs + pairwise products
  head     = learnable linear weights + sigmoid, trained by Adam.

TEST
  Task E (boolean):  y = PARITY(0..4) XOR AND(5,6) XOR AND(7,8)
  Task C (continuous): y = PARITY(sign 0..4) XOR smooth(5,6,7)

Run:  python aether_shell.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import torch
import torch.nn as nn


def feature_family_np(X):
    n = X.shape[1]
    feats = [X[:, i] for i in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        feats.append(X[:, i] * X[:, j])
    return np.stack(feats, axis=1)


class AetherShell(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_feat))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, X):
        return (X @ self.w + self.b).squeeze(-1)


def train_shell(Xtr, ytr, Xte, yte, steps=400, lr=0.05, seed=0):
    torch.manual_seed(seed)
    model = AetherShell(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        lf(model(Xt), yt).backward()
        opt.step()
    dt = time.perf_counter() - t0
    with torch.no_grad():
        Xe = torch.tensor(Xte, dtype=torch.float32)
        p = (torch.sigmoid(model(Xe)) >= 0.5).float().numpy()
    return float(np.mean(p == yte)), dt


def gf2_solve(feats, y):
    N, m = len(y), len(feats)
    rows = []
    for i in range(N):
        v = 0
        for j in range(m):
            if feats[j][i]:
                v |= (1 << j)
        if y[i]:
            v |= (1 << m)
        rows.append(v)
    mask = (1 << m) - 1
    piv, r = {}, 0
    for col in range(m):
        sel = -1
        for i in range(r, N):
            if (rows[i] >> col) & 1:
                sel = i
                break
        if sel < 0:
            continue
        rows[r], rows[sel] = rows[sel], rows[r]
        for i in range(N):
            if i != r and ((rows[i] >> col) & 1):
                rows[i] ^= rows[r]
        piv[col] = r
        r += 1
    for i in range(N):
        if (rows[i] & mask) == 0 and ((rows[i] >> m) & 1):
            return None
    return [c for c in piv if (rows[piv[c]] >> m) & 1]


def plain_aether_bits(Xb_tr, ytr, Xb_te, yte):
    n = Xb_tr.shape[1]
    feats = [Xb_tr[:, i] for i in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        feats.append(Xb_tr[:, i] & Xb_tr[:, j])
    sol = gf2_solve(feats, ytr)
    if sol is None:
        return 0.0
    feats_te = [Xb_te[:, i] for i in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        feats_te.append(Xb_te[:, i] & Xb_te[:, j])
    p = np.zeros(len(yte), np.uint8)
    for c in sol:
        p ^= feats_te[c]
    return float(np.mean(p == yte))


class MLP(nn.Module):
    def __init__(self, n_in, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xte, yte, steps=400, lr=0.02, seed=0):
    torch.manual_seed(seed)
    m = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        lf(m(Xt), yt).backward()
        opt.step()
    with torch.no_grad():
        Xe = torch.tensor(Xte, dtype=torch.float32)
        p = (torch.sigmoid(m(Xe)) >= 0.5).float().numpy()
    return float(np.mean(p == yte))


def task_exact(seed=0):
    rng = np.random.RandomState(seed)
    n = 9
    X = (rng.rand(900, n) > 0.5).astype(np.uint8)

    def par(cols):
        v = cols[0]
        for c in cols[1:]:
            v = v ^ c
        return v

    y = (par([X[:, i] for i in range(5)]) ^
         (X[:, 5] & X[:, 6]) ^ (X[:, 7] & X[:, 8])).astype(np.uint8)
    return X[:700], y[:700], X[700:], y[700:]


def task_continuous(seed=0):
    rng = np.random.RandomState(seed)
    n = 8
    X = rng.randn(900, n)
    par = (np.prod(np.sign(X[:, :5]), axis=1) > 0).astype(float)
    smooth = (np.tanh(1.2 * X[:, 5] + 0.8 * X[:, 6] - X[:, 7]) > 0).astype(float)
    y = (par.astype(int) ^ smooth.astype(int)).astype(float)
    return X[:700], y[:700], X[700:], y[700:]


def main():
    print("=" * 72)
    print("AETHER-SHELL: AETHER-X features + differentiable head")
    print("=" * 72)

    Xtr, ytr, Xte, yte = task_exact()
    a_plain = plain_aether_bits(Xtr.astype(np.uint8), ytr,
                                Xte.astype(np.uint8), yte)
    Ftr = feature_family_np(Xtr.astype(float))
    Fte = feature_family_np(Xte.astype(float))
    a_shell, t_shell = train_shell(Ftr, ytr, Fte, yte)
    a_mlp = train_mlp(Xtr.astype(float), ytr, Xte.astype(float), yte)
    print("\nTask E (boolean: PARITY XOR AND XOR AND)")
    print(f"  plain AETHER-X (GF2) : {a_plain:.3f}")
    print(f"  AETHER-SHELL (grad)  : {a_shell:.3f}  ({t_shell:.2f}s)")
    print(f"  MLP baseline         : {a_mlp:.3f}")

    Xtr, ytr, Xte, yte = task_continuous()
    a_plain_c = plain_aether_bits(
        (Xtr > 0).astype(np.uint8), ytr,
        (Xte > 0).astype(np.uint8), yte)
    Ftr = feature_family_np(Xtr)
    Fte = feature_family_np(Xte)
    a_shell_c, t_shell_c = train_shell(Ftr, ytr, Fte, yte)
    a_mlp_c = train_mlp(Xtr, ytr, Xte, yte)
    print("\nTask C (continuous: PARITY(sign) XOR smooth)")
    print(f"  plain AETHER-X (GF2) : {a_plain_c:.3f}  <- cannot fit smooth")
    print(f"  AETHER-SHELL (grad)  : {a_shell_c:.3f}  ({t_shell_c:.2f}s)")
    print(f"  MLP baseline         : {a_mlp_c:.3f}")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    print(f"  exact task : shell {a_shell:.3f} vs plain {a_plain:.3f} "
          f"vs MLP {a_mlp:.3f}")
    print(f"  continuous : shell {a_shell_c:.3f} vs plain {a_plain_c:.3f} "
          f"vs MLP {a_mlp_c:.3f}")


if __name__ == "__main__":
    main()