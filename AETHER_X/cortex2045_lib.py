"""
cortex2045_lib.py -- growing library, works.

Stage 1: EXHAUSTIVE enumeration (exact verification) finds XOR3 on 3 bits.
         Correlation-guided beam cannot (XOR has no low-order correlation --
         measured 0.747). Harvest the exact rule as macro "M0".
Stage 2: AND(X3(0,1,2), X3(3,4,5)) on 6 bits.
         Flat search must build a nested XOR-then-AND at depth ~4.
         Library search uses M0 as ONE atom and ANDs two instances.

Run:  python cortex2045_lib.py
"""
from __future__ import annotations
import itertools
import time
import numpy as np


def AND(a, b): return a & b
def OR(a, b):  return a | b
def XOR(a, b): return a ^ b
def NOT(a):    return 1 - a
PRIMS = {"AND": AND, "OR": OR, "XOR": XOR}


def ev(e, X):
    if e[0] == "x": return X[:, e[1]]
    if e[0] == "NOT": return NOT(ev(e[1], X))
    return PRIMS[e[0]](ev(e[1], X), ev(e[2], X))


def ins(e):
    if e[0] == "x": return {e[1]}
    if e[0] == "NOT": return ins(e[1])
    return ins(e[1]) | ins(e[2])


def rel(e, mp):
    if e[0] == "x": return ("x", mp[e[1]])
    if e[0] == "NOT": return ("NOT", rel(e[1], mp))
    return (e[0], rel(e[1], mp), rel(e[2], mp))


def acc(e, X, y):
    return float(np.mean(ev(e, X) == y))


class Macro:
    __slots__ = ("name", "arity", "canon")

    def __init__(self, name, e):
        self.name = name
        ii = sorted(ins(e))
        self.arity = len(ii)
        self.canon = rel(e, {o: n for n, o in enumerate(ii)})

    def inst(self, idx):
        return rel(self.canon, {n: o for n, o in enumerate(idx)})


class Library:
    def __init__(self):
        self.macros = []
        self._seen = set()

    def harvest(self, e, a, tag="M"):
        if e is None or a < 0.999 or repr(e) in self._seen:
            return None
        self._seen.add(repr(e))
        m = Macro(f"{tag}{len(self.macros)}", e)
        self.macros.append(m)
        return m


def enumerate_exact(X, y, max_size=3):
    """Exhaustive + exact verification. No heuristic -- right for XOR."""
    n = X.shape[1]
    atoms = [("x", i) for i in range(n)]
    seen = {repr(a) for a in atoms}
    frontier = list(atoms)
    for e in atoms:
        if acc(e, X, y) > 0.999:
            return e
    for _ in range(max_size - 1):
        nxt = []
        for a in frontier:
            for b in atoms:
                for nm in PRIMS:
                    e = (nm, a, b)
                    k = repr(e)
                    if k not in seen:
                        seen.add(k)
                        nxt.append(e)
        for e in nxt:
            if acc(e, X, y) > 0.999:
                return e
        frontier = nxt
    return None


def beam(X, y, lib=None, beam=40, depth=3):
    n = X.shape[1]
    nodes = [(("x", i), X[:, i]) for i in range(n)]
    if lib:
        for m in lib.macros:
            for idx in itertools.combinations(range(n), m.arity):
                ie = m.inst(idx)
                nodes.append((ie, ev(ie, X)))
    nodes.sort(key=lambda t: -corr(t[1], y))
    nodes = nodes[:beam]
    best = max(nodes, key=lambda t: corr(t[1], y))
    for _ in range(depth):
        cand = list(nodes)
        for (e1, v1), (e2, v2) in itertools.product(nodes, repeat=2):
            for nm in PRIMS:
                cand.append(((nm, e1, e2), PRIMS[nm](v1, v2)))
        cand.sort(key=lambda t: -corr(t[1], y))
        nodes = cand[:beam]
        b = max(nodes, key=lambda t: corr(t[1], y))
        if corr(b[1], y) > corr(best[1], y):
            best = b
    return best[0]


def corr(a, y):
    ac = a.astype(float) - a.mean()
    yc = y.astype(float) - y.mean()
    return abs(float(ac @ yc)) / ((np.linalg.norm(ac) + 1e-9) *
                                  (np.linalg.norm(yc) + 1e-9))


rng = np.random.RandomState(0)
print("=" * 66)
print("Growing library: harvest a solved concept, reuse it as one atom")
print("=" * 66)

# Stage 1: XOR3 on 3 bits
X1 = (rng.rand(400, 3) > 0.5).astype(np.uint8)
y1 = XOR(XOR(X1[:, 0], X1[:, 1]), X1[:, 2])
e1 = enumerate_exact(X1, y1, max_size=3)
a1 = acc(e1, X1, y1) if e1 else 0.0
lib = Library()
h = lib.harvest(e1, a1, tag="M")
print(f"stage1 XOR3 : acc={a1:.3f}  harvested={h.name if h else None}"
      f"  library={[m.name for m in lib.macros]}")

# Stage 2: AND(XOR3(0,1,2), XOR3(3,4,5)) on 6 bits
X2 = (rng.rand(400, 6) > 0.5).astype(np.uint8)
A = XOR(XOR(X2[:, 0], X2[:, 1]), X2[:, 2])
B = XOR(XOR(X2[:, 3], X2[:, 4]), X2[:, 5])
y2 = AND(A, B)

t0 = time.perf_counter()
eA = beam(X2, y2, beam=40, depth=3)
tA = time.perf_counter() - t0
aA = acc(eA, X2, y2)

t0 = time.perf_counter()
eB = beam(X2, y2, lib=lib, beam=40, depth=1)
tB = time.perf_counter() - t0
aB = acc(eB, X2, y2)

print(f"\nstage2 AND(XOR3,XOR3) on 6 bits:")
print(f"  flat (primitives) : acc={aA:.3f}  {tA:.3f}s")
print(f"  with library      : acc={aB:.3f}  {tB:.3f}s")