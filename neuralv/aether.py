"""
aether.py -- AETHER: the 2045 network built from our best neuron.

TWO LAYERS (this is the network)
  LAYER 1  FIND:  Cortex2045's AND-expert discovers an exact rule and
                  harvests it as a macro.  <- the neuron
  LAYER 2  COMPOSE: every instance of the macro becomes a feature; the
                  subset whose XOR equals y is solved EXACTLY over GF(2).
                  <- the network

WHY THIS BEATS FLAT CORTEX2045
  Task: y = D2(0..5) XOR D2(6..11), 12 bits, where D2 = XOR of 3 ANDs.
  A flat neuron is XOR-BLIND: each D2 has ~0 correlation with y (Minsky-
  Papert), so correlation search cannot find either unit. AETHER sidesteps
  this: it searches for the SUB-rule once (on a task where it is visible),
  harvests it, then the outer XOR becomes a LINEAR algebra problem over the
  harvested feature family -- which GF(2) solves exactly.

Run:  python aether.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from cortex2045_lib import (AND, OR, XOR, NOT, PRIMS, ev, acc,
                            Library, Macro)


# --------------------------------------------------------------------------
# Cortex2045's AND-expert (the neuron's rule finder)
# --------------------------------------------------------------------------
def and_structure(X, y, max_pairs=6):
    n = X.shape[1]
    yc = y.astype(float) - y.mean()
    yn = np.linalg.norm(yc) + 1e-9
    cands = []
    for i in range(n):
        for j in range(i + 1, n):
            col = (X[:, i] * X[:, j]).astype(float)
            cc = col - col.mean()
            r = abs(float(cc @ yc)) / ((np.linalg.norm(cc) + 1e-9) * yn)
            cands.append((r, (i, j)))
    cands.sort(reverse=True)
    if not cands:
        return None
    top = cands[0][0]
    if top < 0.05:
        return None
    gates, used = [], set()
    for r, (i, j) in cands:
        if r < 0.6 * top or len(gates) >= max_pairs:
            break
        if i in used or j in used:
            continue
        gates.append((i, j))
        used.update((i, j))
    if len(gates) < 2:
        return None
    e = ("AND", ("x", gates[0][0]), ("x", gates[0][1]))
    for (i, j) in gates[1:]:
        e = ("XOR", e, ("AND", ("x", i), ("x", j)))
    return e


# --------------------------------------------------------------------------
# LAYER 2: exact GF(2) solve -- "which XOR of features equals y"
# --------------------------------------------------------------------------
def gf2_solve(feats, y):
    N = len(y)
    m = len(feats)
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
    piv = {}
    r = 0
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


# --------------------------------------------------------------------------
def d2(cols):
    a, b, c, d, e, f = cols
    return XOR(XOR(AND(a, b), AND(c, d)), AND(e, f))


def main():
    rng = np.random.RandomState(0)
    print("=" * 70)
    print("AETHER = Cortex2045 (find) + growing library + GF(2) (compose)")
    print("=" * 70)
    lib = Library()

    # ---- LAYER 1: discover D2 on a task where it is visible ----
    X1 = (rng.rand(1000, 6) > 0.5).astype(np.uint8)
    y1 = d2([X1[:, i] for i in range(6)])
    e1 = and_structure(X1, y1)
    a1 = acc(e1, X1, y1) if e1 else 0.0
    print(f"layer1 find  : D2 on 6 bits -> and_structure acc={a1:.3f}")
    m = lib.harvest(e1, a1, tag="D2")
    print(f"             harvested={m.name if m else None} "
          f"(arity={m.arity if m else '-'})  library={[x.name for x in lib.macros]}")

    # ---- LAYER 2: XOR of TWO D2 units on 12 bits ----
    n = 12
    X2 = (rng.rand(1000, n) > 0.5).astype(np.uint8)
    A = d2([X2[:, i] for i in range(6)])
    B = d2([X2[:, i] for i in range(6, 12)])
    y2 = XOR(A, B)

    # flat Cortex2045: XOR-blind -> fails
    t0 = time.perf_counter()
    eF = and_structure(X2, y2, max_pairs=6)
    tF = time.perf_counter() - t0
    aF = acc(eF, X2, y2) if eF else 0.0
    print(f"\nlayer2 task  : D2(0..5) XOR D2(6..11), {n} bits")
    print(f"  flat Cortex2045 (correlation) : acc={aF:.3f}  {tF:.3f}s   (XOR-blind)")

    # AETHER: generate every D2 instance, solve the XOR over GF(2)
    t0 = time.perf_counter()
    combos = list(itertools.combinations(range(n), 6))
    feats = [ev(m.inst(idx), X2) for idx in combos]
    tgen = time.perf_counter() - t0
    t0 = time.perf_counter()
    sol = gf2_solve(feats, y2)
    tsolve = time.perf_counter() - t0
    if sol is not None:
        pred = np.zeros(len(y2), dtype=np.uint8)
        for c in sol:
            pred ^= feats[c]
        aG = float(np.mean(pred == y2))
        units = [combos[c] for c in sol]
    else:
        aG, units = 0.0, []
    print(f"  AETHER (library + GF(2))      : acc={aG:.3f}  "
          f"{tgen:.3f}s gen + {tsolve:.3f}s solve")
    print(f"  recovered D2 units: {units}")
    print(f"  true D2 units     : [(0,1,2,3,4,5), (6,7,8,9,10,11)]")
    print(f"  features searched : {len(combos)}  (=C(12,6))")


if __name__ == "__main__":
    main()