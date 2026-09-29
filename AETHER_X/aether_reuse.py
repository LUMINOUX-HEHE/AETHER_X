"""
aether_reuse.py -- the real test: does a grown ATOM library transfer?

The claim to falsify:
  "recursive harvest" means reusing a NAMED atom so depth-3 is built
  from depth-2 macros, and the feature count stays bounded
  (atoms x bits) instead of exploding as C(n,k).

Protocol
  STAGE 1  (depth-2 task)  grow + harvest the AND-atoms that carry signal.
  STAGE 2  (depth-3 task)  solve twice:
             (a) flat degree-3       -> C(n,3) monomials (the wall)
             (b) reuse the atoms     -> atom (x) bit compositions only
  Compare feature count and accuracy at the SAME depth.

Run:  python aether_reuse.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np


# ------------------------------------------------------------------ GF(2)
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


def _eval(feats_te, sol):
    if not feats_te:
        return np.zeros(0, dtype=np.uint8)
    p = np.zeros(len(feats_te[0]), dtype=np.uint8)
    for c in sol:
        p ^= feats_te[c]
    return p


def _acc(feats_te, sol, yte):
    if sol is None or not feats_te:
        return 0.0
    return float(np.mean(_eval(feats_te, sol) == yte))


# ------------------------------------------------------------- tasks
def make_task(n, groups, g, seed, N=900):
    """y = XOR over groups of AND of g consecutive bits."""
    rng = np.random.RandomState(seed)
    X = (rng.rand(N, n) > 0.5).astype(np.uint8)
    y = None
    for t in range(groups):
        base = (t * g) % (n - g + 1)
        v = X[:, base].copy()
        for j in range(1, g):
            v = v & X[:, base + j]
        y = v if y is None else (y ^ v)
    return X[:700], y[:700], X[700:], y[700:]


def task_depth2(seed=0):
    return make_task(12, 3, 2, seed)


def task_depth3(seed=0):
    return make_task(12, 3, 3, seed)


# ------------------------------------------------- flat baselines
def flat_degree(Xtr, ytr, Xte, yte, degree):
    n = Xtr.shape[1]
    F, Fe = [], []
    for d in range(1, degree + 1):
        for combo in itertools.combinations(range(n), d):
            v = Xtr[:, combo[0]].copy()
            w = Xte[:, combo[0]].copy()
            for c in combo[1:]:
                v = v & Xtr[:, c]
                w = w & Xte[:, c]
            F.append(v)
            Fe.append(w)
    t0 = time.perf_counter()
    sol = gf2_solve(F, ytr)
    dt = time.perf_counter() - t0
    return _acc(Fe, sol, yte), len(F), dt, sol


# --------------------------------------------- STAGE 1: harvest atoms
def harvest_atoms(Xtr, ytr, Xte, yte, top=12, degree=2):
    """Grow pair-AND units, keep the ones with the strongest |corr|."""
    n = Xtr.shape[1]
    yf = ytr.astype(float)
    cand, cand_te, names = [], [], []
    for i, j in itertools.combinations(range(n), 2):
        cand.append(Xtr[:, i] & Xtr[:, j])
        cand_te.append(Xte[:, i] & Xte[:, j])
        names.append((i, j))
    cor = []
    for c in cand:
        cf = c.astype(float)
        cor.append(0.0 if cf.std() < 1e-9
                   else abs(np.corrcoef(cf, yf)[0, 1]))
    order = np.argsort(-np.array(cor))[:top]
    atoms = [(names[k], cand[k], cand_te[k], cor[k]) for k in order]
    return atoms


# ------------------------------------- STAGE 2: reuse atoms at depth 3
def reuse_solve(atoms, Xtr, ytr, Xte, yte):
    """
    Build depth-3 features as  atom (x) bit  (i.e. AND(atom, x_k)),
    then exact GF(2) closure.  No C(n,3) enumeration.
    """
    n = Xtr.shape[1]
    F, Fe = [], []
    for i in range(n):
        F.append(Xtr[:, i])
        Fe.append(Xte[:, i])
    for (name, atr, ate, _c) in atoms:
        F.append(atr)
        Fe.append(ate)
        for k in range(n):
            F.append(atr & Xtr[:, k])
            Fe.append(ate & Xte[:, k])
    t0 = time.perf_counter()
    sol = gf2_solve(F, ytr)
    dt = time.perf_counter() - t0
    return _acc(Fe, sol, yte), len(F), dt, sol


# ------------------------------------------------------------- main
def main():
    print("=" * 72)
    print("AETHER-REUSE: do learned atoms transfer to deeper tasks?")
    print("=" * 72)

    Xa_tr, ya_tr, Xa_te, ya_te = task_depth2(seed=0)
    print("\nSTAGE 1  depth-2 task (learn atoms)")
    acc_a, fa, ta, _ = flat_degree(Xa_tr, ya_tr, Xa_te, ya_te, 2)
    print(f"  flat degree-2 : acc={acc_a:.3f}  feats={fa}  {ta:.3f}s")

    atoms = harvest_atoms(Xa_tr, ya_tr, Xa_te, ya_te, top=12)
    print(f"  harvested atoms ({len(atoms)}):")
    for (name, _t, _e, c) in atoms:
        print(f"    AND{name}  |corr|={c:.3f}")

    Xb_tr, yb_tr, Xb_te, yb_te = task_depth3(seed=0)
    print("\nSTAGE 2  depth-3 task (needs degree 3)")

    acc_flat, ff, tf, _ = flat_degree(Xb_tr, yb_tr, Xb_te, yb_te, 3)
    print(f"  (a) flat degree-3      : acc={acc_flat:.3f}  "
          f"feats={ff}  {tf:.3f}s   <- C(n,3) wall")

    acc_re, fr, tr_, _ = reuse_solve(atoms, Xb_tr, yb_tr, Xb_te, yb_te)
    print(f"  (b) reuse (from depth-2): acc={acc_re:.3f}  "
          f"feats={fr}  {tr_:.3f}s")

    atoms_b = harvest_atoms(Xb_tr, yb_tr, Xb_te, yb_te, top=12)
    acc_re2, fr2, tr2, _ = reuse_solve(atoms_b, Xb_tr, yb_tr, Xb_te, yb_te)
    print(f"  (c) reuse (from depth-3): acc={acc_re2:.3f}  "
          f"feats={fr2}  {tr2:.3f}s   <- fair: atoms on THIS task")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    print(f"  flat depth-3 features      : {ff}")
    print(f"  reuse (cross-task) features: {fr}   acc={acc_re:.3f}")
    print(f"  reuse (same-task)  features: {fr2}  acc={acc_re2:.3f}")
    if acc_re >= 0.999:
        print("  -> cross-task atoms TRANSFER.")
    elif acc_re2 >= 0.999:
        print("  -> mechanism WORKS (same-task reuse exact), but")
        print("     correlation-harvested atoms do NOT transfer across")
        print("     tasks: the top-|corr| pairs are the wrong pairs.")
    else:
        print("  -> reuse MECHANISM itself fails: even atoms from this")
        print("     task cannot tile depth-3. Flat enumeration required.")


if __name__ == "__main__":
    main()