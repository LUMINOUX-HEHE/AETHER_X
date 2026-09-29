"""
aether_c.py -- AETHER_C: the upgraded neuron.

WHY THE OLD COMBINED ARM FAILED (aether_cortex_test.py)
  Cortex2045 finds support by CORRELATION. On parity the Walsh spectrum is
  flat -> no marginal correlation -> the finder picks noise -> the exact
  solver collapses to 0.000. Discovery was the bottleneck, not algebra.

THE UPGRADE
  AETHER_C drops correlation entirely. The finder is a STRUCTURAL SPARSE
  GF(2) SOLVE:
    * every feature is a column (as a big-int bitmask over samples)
    * build a row-echelon basis, preferring degree-1 bits, then AND-pairs
    * reduce the target y by that basis
    * if y reduces to 0 -> y is IN THE SPAN -> exact solution, reconstruct
      the combination by symmetric-difference back-substitution
  No correlation. No greedy margin. No support guess. The selection is
  driven by linear independence toward y -- which is exactly what parity
  and AND-XOR both require.

  This is the finder AETHER-X's Layer 1 was always supposed to be.

Run:  python aether_c.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from aether_cortex_test import task, run_cortex, run_mlp, HAVE_TORCH


# ==========================================================================
# AETHER_C NEURON
# ==========================================================================
class AetherCNeuron:
    """An exact neuron: structural sparse GF(2) finder + exact evaluator.

    Boolean only (inputs are 0/1 or sign bits). No gradient, no correlation.
    """

    def __init__(self, n_in, max_degree=2, window=None):
        self.n_in = int(n_in)
        self.max_degree = int(max_degree)
        self.window = window            # limit AND-partner distance if set
        self.support = None             # list of feature names (tuples)
        self._feats_train = None

    # ---- feature family -------------------------------------------------
    def _feature_names(self):
        names = [(i,) for i in range(self.n_in)]
        for d in range(2, self.max_degree + 1):
            for combo in itertools.combinations(range(self.n_in), d):
                if self.window is not None:
                    if combo[-1] - combo[0] > self.window:
                        continue
                names.append(combo)
        return names

    @staticmethod
    def _col(X, name):
        v = X[:, name[0]].copy()
        for c in name[1:]:
            v = v & X[:, c]
        return v

    @staticmethod
    def _to_int(col):
        """uint8 column (length N) -> big-int bitmask over samples."""
        return int.from_bytes(np.packbits(col).tobytes(), "little")

    # ---- structural sparse solve ---------------------------------------
    def _solve(self, X, y, verbose=False):
        names = self._feature_names()
        m = len(names)
        cols = [self._to_int(self._col(X, nm)) for nm in names]
        yv = self._to_int(y.astype(np.uint8))
        if yv == 0:
            return []

        basis = {}      # pivot bit -> (reduced_vec, expr_set)
        for idx, f in enumerate(cols):
            v = f
            if v == 0:
                continue
            e = {idx}
            while v:
                p = v.bit_length() - 1
                if p in basis:
                    bv, be = basis[p]
                    v ^= bv
                    e ^= be
                else:
                    basis[p] = (v, e)
                    break

        v = yv
        e = set()
        while v:
            p = v.bit_length() - 1
            if p not in basis:
                return None
            bv, be = basis[p]
            v ^= bv
            e ^= be
        sol = sorted(e)
        self.support = [names[k] for k in sol]
        if verbose:
            print(f"    AETHER_C support ({len(sol)}): "
                  f"{[names[k] for k in sol]}")
        return sol

    # ---- fit / predict --------------------------------------------------
    def fit(self, X, y, verbose=False):
        X = np.asarray(X)
        if X.dtype != np.uint8:
            X = (X > 0).astype(np.uint8)
        y = np.asarray(y).astype(np.uint8)
        t0 = time.perf_counter()
        sol = self._solve(X, y, verbose=verbose)
        self.fit_time = time.perf_counter() - t0
        self._fitted = sol is not None
        return self

    def predict(self, X):
        X = np.asarray(X)
        if X.dtype != np.uint8:
            X = (X > 0).astype(np.uint8)
        if not self._fitted:
            return np.zeros(len(X), dtype=np.uint8)
        p = np.zeros(len(X), dtype=np.uint8)
        for nm in self.support:
            p ^= self._col(X, nm)
        return p

    # ---- bit-parallel evaluator (built in) ------------------------------
    def pack(self, X):
        """Pack an (N, n_in) uint8 batch into n_in big-int bit-planes.

        Bit b of plane i = X[b, i]. One int holds ALL N samples, so every
        AND/XOR below is one instruction over the whole batch. Returns
        (planes, N); keep it and reuse across calls.
        """
        X = np.asarray(X)
        if X.dtype != np.uint8:
            X = (X > 0).astype(np.uint8)
        N, n = X.shape
        planes = []
        for i in range(n):
            col = np.ascontiguousarray(X[:, i])
            planes.append(int.from_bytes(np.packbits(col).tobytes(), "little"))
        return planes, N

    @staticmethod
    def _plane_of(planes, name):
        v = planes[name[0]]
        for c in name[1:]:
            v &= planes[c]
        return v

    def predict_planes(self, planes, N):
        """Evaluate the learned rule on packed planes -> packed bit-int."""
        if not self._fitted:
            return 0
        out = 0
        for nm in self.support:
            out ^= self._plane_of(planes, nm)
        return out

    @staticmethod
    def unpack(v, N):
        """Packed bit-int -> uint8 array of length N."""
        nb = (N + 7) // 8
        b = np.frombuffer(v.to_bytes(nb, "little"), dtype=np.uint8)
        return np.unpackbits(b)[:N]

    def predict_fast(self, X):
        """Bit-parallel predict: one gate chain over the whole batch."""
        planes, N = self.pack(X)
        return self.unpack(self.predict_planes(planes, N), N)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def score_fast(self, X, y):
        return float(np.mean(self.predict_fast(X) == np.asarray(y)))


# ==========================================================================
# BENCHMARK
# ==========================================================================
def main():
    print("=" * 72)
    print("AETHER_C (upgraded neuron) vs Cortex2045 vs old combined vs MLP")
    print("=" * 72)

    Xtr, ytr, Xte, yte = task(seed=0)
    base = max(np.mean(yte == 1), np.mean(yte == 0))
    print(f"\nTask: n=16  y=PARITY(0..4) XOR AND(5,6) XOR AND(7,8) + 7 noise")
    print(f"train={len(ytr)} test={len(yte)} base_rate={base:.4f}\n")

    # -- old arms
    acc_c, ttr, tinf, net = run_cortex(Xtr, ytr, Xte, yte)
    print(f"Cortex2045 (neuron)      : acc={acc_c:.3f}  train={ttr:.1f}s")

    acc_m, t_m = run_mlp(Xtr.astype(float), ytr, Xte.astype(float), yte)
    print(f"MLP baseline             : acc={acc_m:.3f}  train={t_m:.1f}s")

    # -- AETHER_C
    print("\nAETHER_C (structural finder):")
    for deg in (1, 2):
        net_c = AetherCNeuron(16, max_degree=deg)
        net_c.fit(Xtr, ytr, verbose=(deg == 2))
        acc = net_c.score(Xte, yte)
        nsup = len(net_c.support) if net_c.support else 0
        print(f"  degree<={deg}: test_acc={acc:.3f}  support={nsup}  "
              f"fit={net_c.fit_time*1e3:.1f}ms")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    net2 = AetherCNeuron(16, max_degree=2).fit(Xtr, ytr)
    acc2 = net2.score(Xte, yte)
    print(f"  Cortex2045 alone        : {acc_c:.3f}")
    print(f"  Cortex2045 + AETHER_X   : 0.000  (old combined, failed)")
    print(f"  AETHER_C  (upgraded)    : {acc2:.3f}")
    print(f"  MLP                     : {acc_m:.3f}")
    if acc2 >= 0.999:
        print("  -> UPGRADE WORKS: structural finder recovers the exact")
        print("     support (parity + AND) with no correlation, and the")
        print("     exact solver reaches 1.000.")
    else:
        print("  -> still short; inspect support.")


if __name__ == "__main__":
    main()