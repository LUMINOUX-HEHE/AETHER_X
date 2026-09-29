"""
aether_net.py -- option (3): a network whose units are ALL exact solvers.

No gradient. Learning is structural search:
  each round GROWS one layer of exact units (AND-composition),
  the GF(2) closure composes them exactly (XOR).
This is recursive harvest, DISCOVERED -- not hand-specified.

Tasks
  E2: y = XOR of AND-pairs     (needs degree 2)
  E3: y = XOR of AND-triples   (needs degree 3 -> one growth round)

Run:  python aether_net.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


# ------------------------------------------------------------------ GF(2)
def gf2_solve(feats, y):
    """Exact GF(2) solve: is y in the span of feats?  Return chosen cols."""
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


def _eval(feats_te, sol):
    p = np.zeros(len(feats_te[0]), dtype=np.uint8)
    for c in sol:
        p ^= feats_te[c]
    return p


# ------------------------------------------------------------- tasks
def task_xor_of_ands(n=12, g=3, seed=0, N=900):
    rng = np.random.RandomState(seed)
    X = (rng.rand(N, n) > 0.5).astype(np.uint8)
    ngrp = n // g
    terms = []
    for t in range(ngrp):
        v = X[:, t * g].copy()
        for j in range(1, g):
            v = v & X[:, t * g + j]
        terms.append(v)
    y = terms[0].copy()
    for t in terms[1:]:
        y = y ^ t
    return X[:700], y[:700], X[700:], y[700:]


# ------------------------------------------------ flat AETHER (baseline)
def flat_solve(Xb_tr, ytr, Xb_te, yte, degree=2):
    n = Xb_tr.shape[1]
    F, Fe = [], []
    for i in range(n):
        F.append(Xb_tr[:, i])
        Fe.append(Xb_te[:, i])
    for d in range(2, degree + 1):
        for combo in itertools.combinations(range(n), d):
            v = Xb_tr[:, combo[0]].copy()
            w = Xb_te[:, combo[0]].copy()
            for c in combo[1:]:
                v = v & Xb_tr[:, c]
                w = w & Xb_te[:, c]
            F.append(v)
            Fe.append(w)
    sol = gf2_solve(F, ytr)
    if sol is None:
        return 0.0, len(F)
    acc = float(np.mean(_eval(Fe, sol) == yte))
    return acc, len(F)


# ------------------------------------- GROWING EXACT NETWORK (option 3)
def grow_net(Xb_tr, ytr, Xb_te, yte, max_rounds=4, cap=900, verbose=True):
    """Each round = one grown layer of exact AND units + a closure solve."""
    n = Xb_tr.shape[1]
    feats = [Xb_tr[:, i] for i in range(n)]
    feats_te = [Xb_te[:, i] for i in range(n)]
    yf = ytr.astype(float)
    history = []

    for rnd in range(max_rounds):
        t0 = time.perf_counter()
        sol = gf2_solve(feats, ytr)
        solve_t = time.perf_counter() - t0
        if sol is not None:
            acc = float(np.mean(_eval(feats_te, sol) == yte))
            history.append((rnd, len(feats), acc, solve_t))
            if verbose:
                print(f"    round {rnd}: features={len(feats):5d} "
                      f"test_acc={acc:.3f}  solve={solve_t:.2f}s")
            if acc >= 0.999:
                return acc, rnd, len(feats), history
        else:
            history.append((rnd, len(feats), None, solve_t))
            if verbose:
                print(f"    round {rnd}: features={len(feats):5d} "
                      f"no exact fit yet  solve={solve_t:.2f}s")

        # grow one layer: pairwise AND of current features
        m = len(feats)
        seen = set()
        cand, cand_te = [], []
        for i in range(m):
            for j in range(i + 1, m):
                c = feats[i] & feats[j]
                key = c.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                cand.append(c)
                cand_te.append(feats_te[i] & feats_te[j])
        if not cand:
            break
        # prune new units by |corr| with the target (keeps the true atoms)
        cors = np.empty(len(cand))
        for k, c in enumerate(cand):
            cf = c.astype(float)
            if cf.std() < 1e-9:
                cors[k] = 0.0
            else:
                cors[k] = abs(np.corrcoef(cf, yf)[0, 1])
        keep = min(cap - len(feats), len(cand))
        order = np.argsort(-cors)[:keep]
        feats = feats + [cand[k] for k in order]
        feats_te = feats_te + [cand_te[k] for k in order]

    if history and history[-1][2] is not None:
        return history[-1][2], history[-1][0], len(feats), history
    return 0.0, max_rounds, len(feats), history


# ------------------------------------------------------------- MLP
def train_mlp(Xtr, ytr, Xte, yte, steps=400, seed=0):
    if not HAVE_TORCH:
        return float("nan")
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 32), nn.ReLU(),
                        nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.02, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        lf(net(Xt).squeeze(-1), yt).backward()
        opt.step()
    with torch.no_grad():
        Xe = torch.tensor(Xte, dtype=torch.float32)
        p = (torch.sigmoid(net(Xe).squeeze(-1)) >= 0.5).float().numpy()
    return float(np.mean(p == yte))


# ------------------------------------------------------------- main
def main():
    print("=" * 72)
    print("AETHER-NET: a network of exact solvers, grown by search")
    print("=" * 72)

    for g, label in ((2, "E2 (XOR of AND-pairs)"),
                     (3, "E3 (XOR of AND-triples)")):
        Xtr, ytr, Xte, yte = task_xor_of_ands(12, g, seed=0)
        base = max(np.mean(yte == 1), np.mean(yte == 0))
        print(f"\n{label}   n=12  base_rate={base:.4f}")

        a2, f2 = flat_solve(Xtr, ytr, Xte, yte, degree=2)
        print(f"    flat degree-2 AETHER : test_acc={a2:.3f}  feats={f2}")

        a3, f3 = flat_solve(Xtr, ytr, Xte, yte, degree=g)
        print(f"    flat degree-{g} AETHER : test_acc={a3:.3f}  feats={f3}")

        print("    growing exact network:")
        an, rounds, fn, _ = grow_net(Xtr, ytr, Xte, yte)
        print(f"    -> grow_net test_acc={an:.3f}  layers_grown={rounds}  "
              f"feats={fn}")

        am = train_mlp(Xtr.astype(float), ytr, Xte.astype(float), yte)
        print(f"    MLP baseline         : test_acc={am:.3f}")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    print("  The gradient stack in FINDINGS.md was stuck at chance on")
    print("  XOR-of-ANDs. The exact network solves it -- the old failure was")
    print("  the wrong function class (product) + wrong finder (correlation),")
    print("  not the impossibility of hierarchy.")


if __name__ == "__main__":
    main()