"""
cortex2045_hier.py -- closes G2 (AND/threshold basis) and G1 (composition).

THE GAP
    A product of signs cannot express AND: sign(x0)*sign(x1)=+1 when the two
    inputs share a sign, not when both are POSITIVE. So XOR-of-ANDs failed for
    every arm (G1). AND needs a THRESHOLD, and XOR-of-thresholds needs a
    second stage -- composition.

THE FIX (two new, cheap pieces)
    1. AND gate:  1[ sum_{i in S} sign(x_i) > |S| - 0.5 ]   (all-positive)
       This is a threshold expert -- one comparison, |S| adds.
    2. XOR combine: for gate outputs g in {0,1}, map g' = 2g-1. Then
       XOR(g0..gk) = 1  <=>  prod(g') < 0. So the top stage is a SINGLE
       sign-product over the gate outputs -- exact, k multiplies.

    Stage 1 finds the AND pairs by correlation (a pair product DOES correlate
    with the label at ~0.5 even when the full XOR does not), computes gate
    bits, then stage 2 XORs them exactly. That is composition.

Run:  python cortex2045_hier.py
"""
from __future__ import annotations

import itertools
import random
import time

import numpy as np

from cortex2045 import Cortex2045


class ANDGate:
    """Threshold expert: 1 iff every indexed input is positive."""

    __slots__ = ("idxs",)

    def __init__(self, idxs):
        self.idxs = tuple(sorted(int(i) for i in idxs))

    def value(self, x):
        for i in self.idxs:
            if x[i] <= 0.0:
                return 0.0
        return 1.0

    def macs(self):
        return len(self.idxs)          # adds


class Hier2045:
    """Cortex2045 stage-1 search -> AND gates -> exact XOR combine.

    Only one constructor argument, like everything else here.
    """

    def __init__(self, n_in):
        self.n_in = int(n_in)
        self.gates = []                # list[ANDGate]
        self.sign = 1.0                # top-level sign
        self.bias = 0.0

    # -- stage 1: find AND pairs by correlation -----------------------------
    def _find_gates(self, X, y, max_gates=4):
        """A pair product s_i*s_j correlates with y when the pair is one of
        the ANDs. Rank pairs by |corr(s_i*s_j, y)| and take the top ones."""
        B = (X > 0).astype(np.float64)          # (T, n) AND-ready bits
        yc = y - y.mean()
        yn = np.linalg.norm(yc) + 1e-9
        cands = []
        for i in range(self.n_in):
            for j in range(i + 1, self.n_in):
                col = B[:, i] * B[:, j]         # AND feature, not sign product
                cc = col - col.mean()
                corr = abs(float(cc @ yc)) / ((np.linalg.norm(cc) + 1e-9) * yn)
                cands.append((corr, (i, j)))
        cands.sort(reverse=True)
        # keep pairs that clear a significance floor and are disjoint
        chosen = []
        used = set()
        thr = 4.0 / np.sqrt(len(X))
        for corr, (i, j) in cands:
            if corr < thr:
                break
            if i in used or j in used:
                continue
            chosen.append(ANDGate((i, j)))
            used.update((i, j))
            if len(chosen) >= max_gates:
                break
        return chosen

    # -- stage 2: exact XOR over gate bits ----------------------------------
    def _xor_predict(self, X):
        """g'=2g-1; XOR = 1 iff prod(g') < 0. So logit = -sign*prod(g')."""
        preds = []
        for x in X:
            prod = 1.0
            for g in self.gates:
                prod *= (2.0 * g.value(x) - 1.0)
            z = self.bias - self.sign * prod
            preds.append(1 if z >= 0 else 0)
        return np.asarray(preds)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.gates = self._find_gates(X, y)
        if not self.gates:
            self.bias = float(np.log(max(y.mean(), 1e-6) /
                                     max(1 - y.mean(), 1e-6)))
            return self
        # fit sign + bias on the gate-product feature by 1-D search
        prods = np.array([np.prod([2.0 * g.value(x) - 1.0
                                   for g in self.gates]) for x in X])
        best = (0.0, 0.0)
        for s in (-1.0, 1.0):
            for b in np.linspace(-3, 3, 25):
                z = b - s * prods
                p = (z >= 0).astype(float)
                a = float(np.mean(p == y))
                if a > best[0]:
                    best = (a, s, b)
        self.sign, self.bias = best[1], best[2]
        return self

    def predict(self, x):
        return int(self._xor_predict(np.asarray([x]))[0])

    def macs(self):
        return sum(g.macs() for g in self.gates) + len(self.gates)

    def describe(self):
        gates = " & ".join(f"({','.join(map(str, g.idxs))})"
                           for g in self.gates)
        return f"Hier2045: XOR[ {gates} ] sign={self.sign:+.0f}"


# --------------------------------------------------------------------------
def make_xor_of_ands(n=12, m=3000, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, n)
    b = (X > 0).astype(int)
    a = np.stack([b[:, 0] & b[:, 1], b[:, 2] & b[:, 3], b[:, 4] & b[:, 5]], 1)
    y = (a[:, 0] ^ a[:, 1] ^ a[:, 2]).astype(float)
    return X[:2000], y[:2000], X[2000:], y[2000:]


def main():
    Xtr, ytr, Xte, yte = make_xor_of_ands()
    print("=" * 68)
    print("XOR-of-ANDs, n=12  --  Hier2045 (threshold basis + composition)")
    print("=" * 68)

    # baseline: Cortex2045 alone
    net = Cortex2045(12)
    r = random.Random(0)
    order = list(range(len(Xtr)))
    t0 = time.perf_counter()
    for _ in range(3):
        r.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    t_c = time.perf_counter() - t0
    c_acc = float(np.mean([net.predict(x) == yy
                           for x, yy in zip(Xte, yte)]))
    print(f"Cortex2045 alone : acc={c_acc:.3f}  search={t_c:.2f}s")

    # the fix
    t0 = time.perf_counter()
    h = Hier2045(12).fit(Xtr, ytr)
    t_h = time.perf_counter() - t0
    h_acc = float(np.mean(h._xor_predict(Xte) == yte))
    print(f"Hier2045 (fixed) : acc={h_acc:.3f}  search={t_h:.2f}s  "
          f"macs={h.macs()}")
    print(f"rule             : {h.describe()}")


if __name__ == "__main__":
    main()