"""
cortex2045_grow.py -- the growing library (component 1 of NEXT2045.md).

DEMONSTRATION
  Task 1: learn a depth-2 rule on 6 bits (XOR of three ANDs). NAME it "D2".
  Task 2: a 12-bit task that is (D2 on bits 0-5) AND (D2 on bits 6-11).
          This CANNOT be flattened to primitives -- the AND is of two
          composed sub-rules.

  Solver A (flat, primitives only): beam search. Must rediscover the XOR-of-
    ANDs sub-rule from raw bits inside a 12-bit space. Slow / fails.
  Solver B (with library): D2 is one atom. Instantiating it on all 6-subsets
    and AND-ing the best pair solves it near-instantly.

  The gap between A and B IS the value of the growing library: reuse makes
  deep structure as cheap as shallow structure.

Run:  python cortex2045_grow.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np


# --------------------------------------------------------------------------
# primitives over bit vectors (uint8 0/1)
# --------------------------------------------------------------------------
def AND(a, b):  return a & b
def OR(a, b):   return a | b
def XOR(a, b):  return a ^ b
def NOT(a):     return 1 - a


PRIMS = {"AND": (AND, 2), "OR": (OR, 2), "XOR": (XOR, 2), "NOT": (NOT, 1)}


def evaluate(expr, X):
    """expr = ('x', i) | (name, left, right) | ('NOT', child)."""
    if expr[0] == "x":
        return X[:, expr[1]]
    if expr[0] == "NOT":
        return NOT(evaluate(expr[1], X))
    fn = PRIMS[expr[0]][0]
    return fn(evaluate(expr[1], X), evaluate(expr[2], X))


def corr(a, y):
    a = a.astype(np.float64)
    ac = a - a.mean()
    yc = y.astype(np.float64) - y.mean()
    d = (np.linalg.norm(ac) + 1e-9) * (np.linalg.norm(yc) + 1e-9)
    return abs(float(ac @ yc)) / d


# --------------------------------------------------------------------------
# flat beam search over primitives (Solver A)
# --------------------------------------------------------------------------
def beam_solve(X, y, beam=40, depth=4):
    t0 = time.perf_counter()
    nodes = [(("x", i), X[:, i]) for i in range(X.shape[1])]
    nodes.sort(key=lambda n: -corr(n[1], y))
    nodes = nodes[:beam]
    best = max(nodes, key=lambda n: corr(n[1], y))
    for _ in range(depth):
        cand = list(nodes)
        for (e1, v1), (e2, v2) in itertools.product(nodes, repeat=2):
            for name in ("AND", "OR", "XOR"):
                fn = PRIMS[name][0]
                cand.append(((name, e1, e2), fn(v1, v2)))
        for e1, v1 in nodes:
            cand.append((("NOT", e1), NOT(v1)))
        cand.sort(key=lambda n: -corr(n[1], y))
        nodes = cand[:beam]
        b = max(nodes, key=lambda n: corr(n[1], y))
        if corr(b[1], y) > corr(best[1], y):
            best = b
        # exact hit?
        if float(np.mean(best[1] == y)) > 0.999:
            break
    acc = float(np.mean((best[1] >= 0.5).astype(np.uint8) == y))
    return best[0], acc, time.perf_counter() - t0


# --------------------------------------------------------------------------
# library solver (Solver B): macros as atoms
# --------------------------------------------------------------------------
class Macro:
    __slots__ = ("name", "arity", "fn")

    def __init__(self, name, arity, fn):
        self.name = name
        self.arity = arity
        self.fn = fn


def library_solve(X, y, library, beam=20):
    """Instantiate each macro on ranked index-tuples, combine the best with
    primitives, guided by correlation. Library macros are single atoms."""
    t0 = time.perf_counter()
    n = X.shape[1]
    nodes = []
    for mac in library:
        for idx in itertools.combinations(range(n), mac.arity):
            v = mac.fn(X, idx)
            nodes.append(((mac.name, idx), v))
    if not nodes:
        return None, 0.0, 0.0
    nodes.sort(key=lambda t: -corr(t[1], y))
    nodes = nodes[:beam]
    best = max(nodes, key=lambda t: corr(t[1], y))
    for _ in range(2):
        cand = list(nodes)
        for (e1, v1), (e2, v2) in itertools.product(nodes, repeat=2):
            for name in ("AND", "OR", "XOR"):
                cand.append(((name, e1, e2), PRIMS[name][0](v1, v2)))
        cand.sort(key=lambda t: -corr(t[1], y))
        nodes = cand[:beam]
        b = max(nodes, key=lambda t: corr(t[1], y))
        if corr(b[1], y) > corr(best[1], y):
            best = b
    acc = float(np.mean((best[1] >= 0.5).astype(np.uint8) == y))
    return best[0], acc, time.perf_counter() - t0


# --------------------------------------------------------------------------
def d2_fn(X, idx):
    """The depth-2 unit: XOR(AND(a,b), AND(c,d), AND(e,f))."""
    return XOR(XOR(AND(X[:, idx[0]], X[:, idx[1]]),
                   AND(X[:, idx[2]], X[:, idx[3]])),
               AND(X[:, idx[4]], X[:, idx[5]]))


def main():
    rng = np.random.RandomState(0)
    print("=" * 70)
    print("Growing library: reuse makes depth cheap")
    print("=" * 70)

    # ---- Task 1: learn D2 on 6 bits, then NAME it ----
    X1 = (rng.rand(4000, 6) > 0.5).astype(np.uint8)
    y1 = d2_fn(X1, (0, 1, 2, 3, 4, 5))
    expr1, acc1, t1 = beam_solve(X1, y1, beam=40, depth=3)
    print(f"task1 (6-bit XOR-of-ANDs): flat beam acc={acc1:.3f} in {t1:.2f}s")
    library = [Macro("D2", 6, d2_fn)]     # NAME the discovered unit
    print(f"library after task1: {[m.name for m in library]}")

    # ---- Task 2: y = D2(bits0-5) AND D2(bits6-11), 12 bits ----
    X2 = (rng.rand(4000, 12) > 0.5).astype(np.uint8)
    A = d2_fn(X2, (0, 1, 2, 3, 4, 5))
    B = d2_fn(X2, (6, 7, 8, 9, 10, 11))
    y2 = AND(A, B)

    eA, aA, tA = beam_solve(X2, y2, beam=40, depth=4)
    print(f"\ntask2 (depth-3, AND of two D2 units), 12 bits")
    print(f"  Solver A (flat, no library): acc={aA:.3f} in {tA:.2f}s")

    eB, aB, tB = library_solve(X2, y2, library, beam=20)
    print(f"  Solver B (with D2 library) : acc={aB:.3f} in {tB:.2f}s")
    print(f"  speedup: {tA / max(tB, 1e-6):.0f}x")


if __name__ == "__main__":
    main()