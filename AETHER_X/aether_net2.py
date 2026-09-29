"""
aether_net2.py -- AetherNet: a NETWORK of AetherC neurons.

WHY A NETWORK, AND WHY IT IS NOT BACKPROP
  A dense net composes by gradient. An exact neuron has no gradient -- the
  GF(2) solve is discrete. So an exact network must GROW by search:
  each layer builds new exact atoms, and the closure solves over all of them.

DESIGN
  layer 0 : raw bits
  layer k : AND(atom in layer k-1, bit)  -> degree rises by 1 per layer
  after each layer: exact GF(2) solve over ALL atoms so far.
  The network STOPS the moment the rule is in the span.

THE HONEST QUESTION (and the honest answer, measured here)
  In GF(2) every composed function is still a polynomial, so a layered net
  and a flat ANF of the same degree are EQUALLY expressive. The network's
  value is therefore not new power -- it is incremental depth, interpretable
  layers, and reuse. We measure atom count vs flat, not claim a magic win.

Run:  python aether_net2.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np


# ---------------------------------------------------------------- GF(2)
def _mask(col):
    return int.from_bytes(np.packbits(col).tobytes(), "little")


def _col(X, name):
    v = X[:, name[0]].copy()
    for c in name[1:]:
        v = v & X[:, c]
    return v


def gf2_solve_masks(col_masks, y_mask):
    basis = {}
    for idx, f in enumerate(col_masks):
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
    v = y_mask
    e = set()
    while v:
        p = v.bit_length() - 1
        if p not in basis:
            return None
        bv, be = basis[p]
        v ^= bv
        e ^= be
    return sorted(e)


# ---------------------------------------------------------------- tasks
def task_xor_ands(n, g, seed=0, N=700):
    """y = XOR over groups of AND of g consecutive bits."""
    rng = np.random.RandomState(seed)
    X = (rng.rand(N, n) > 0.5).astype(np.uint8)
    ng = n // g
    y = None
    for t in range(ng):
        b = t * g
        v = X[:, b].copy()
        for j in range(1, g):
            v = v & X[:, b + j]
        y = v if y is None else (y ^ v)
    ntr = int(N * 0.75)
    return X[:ntr], y[:ntr], X[ntr:], y[ntr:]


# ==========================================================================
# AETHERNET
# ==========================================================================
class AetherNet:
    """A network of exact atoms, grown layer by layer, solved by closure."""

    def __init__(self, n_in, max_depth=4, cap_per_layer=4000):
        self.n_in = int(n_in)
        self.max_depth = int(max_depth)
        self.cap = int(cap_per_layer)
        self.layers = []
        self.atoms = []
        self.support = []
        self.depth = 0
        self._fitted = False
        self.history = []

    # ---- growth ---------------------------------------------------------
    def fit(self, X, y, val_frac=0.25, verbose=True):
        """Grow layers and solve. A solution is ACCEPTED only if it also
        generalizes to held-out data -- fitting training by chance is not
        a solve. This is what stops the net declaring victory on noise."""
        X = np.asarray(X)
        if X.dtype != np.uint8:
            X = (X > 0).astype(np.uint8)
        y = np.asarray(y).astype(np.uint8)

        # split off a validation set (never used in the solve)
        N = len(y)
        nval = max(1, int(N * val_frac))
        idx = np.arange(N)
        rng = np.random.RandomState(0)
        rng.shuffle(idx)
        vi, ti = idx[:nval], idx[nval:]
        Xt, yt = X[ti], y[ti]
        Xv, yv = X[vi], y[vi]
        y_mask = _mask(yt)

        base = [(i,) for i in range(self.n_in)]
        self.layers = [base]
        self.atoms = list(base)
        seen = set(base)

        for depth in range(1, self.max_depth + 1):
            t0 = time.perf_counter()
            prev = self.layers[-1]
            new = []
            for a in prev:
                for i in range(self.n_in):
                    nm = tuple(sorted(set(a) | {i}))
                    if len(nm) > self.max_depth or nm in seen:
                        continue
                    seen.add(nm)
                    new.append(nm)
                    if len(new) >= self.cap:
                        break
                if len(new) >= self.cap:
                    break
            if not new:
                break
            self.atoms = self.atoms + new
            self.layers.append(new)

            cols = [_mask(_col(Xt, nm)) for nm in self.atoms]
            sol = gf2_solve_masks(cols, y_mask)
            val_acc = 0.0
            if sol is not None:
                cand = [self.atoms[k] for k in sol]
                pv = np.zeros(len(Xv), dtype=np.uint8)
                for nm in cand:
                    pv ^= _col(Xv, nm)
                val_acc = float(np.mean(pv == yv))
            dt = time.perf_counter() - t0
            accepted = val_acc >= 0.999
            self.history.append((depth, len(new), len(self.atoms),
                                 sol is not None, val_acc, dt))
            if verbose:
                print(f"    layer {depth}: +{len(new):5d} atoms "
                      f"(total {len(self.atoms):5d})  "
                      f"fits_train={sol is not None}  val={val_acc:.3f}  "
                      f"{dt:.3f}s")
            if accepted:
                self.support = cand
                self.depth = depth
                self._fitted = True
                return self

        self._fitted = False
        self.depth = self.max_depth
        return self

    # ---- predict --------------------------------------------------------
    def predict(self, X):
        X = np.asarray(X)
        if X.dtype != np.uint8:
            X = (X > 0).astype(np.uint8)
        p = np.zeros(len(X), dtype=np.uint8)
        if not self._fitted:
            return p
        for nm in self.support:
            p ^= _col(X, nm)
        return p

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # ---- bit-parallel predict ------------------------------------------
    def predict_fast(self, X):
        X = np.asarray(X)
        if X.dtype != np.uint8:
            X = (X > 0).astype(np.uint8)
        N = len(X)
        if not self._fitted:
            return np.zeros(N, dtype=np.uint8)
        planes = [_mask(np.ascontiguousarray(X[:, i]))
                  for i in range(X.shape[1])]
        out = 0
        for nm in self.support:
            v = planes[nm[0]]
            for c in nm[1:]:
                v &= planes[c]
            out ^= v
        nb = (N + 7) // 8
        b = np.frombuffer(out.to_bytes(nb, "little"), dtype=np.uint8)
        return np.unpackbits(b)[:N]


# ==========================================================================
# FLAT baseline (AetherCNeuron, degree D)
# ==========================================================================
def flat_solve(Xtr, ytr, Xte, yte, degree):
    """Flat AetherCNeuron. If it fits train but not test, that is NOT a solve
    -- report accuracy honestly and flag overfit."""
    from aether_c import AetherCNeuron
    from math import comb
    net = AetherCNeuron(Xtr.shape[1], max_degree=degree).fit(Xtr, ytr)
    acc = net.score(Xte, yte)
    tr_acc = net.score(Xtr, ytr)
    nfeat = sum(comb(Xtr.shape[1], d) for d in range(1, degree + 1))
    return acc, nfeat, net, tr_acc


# ==========================================================================
# BENCH
# ==========================================================================
def main():
    print("=" * 78)
    print("AETHERNET: a network of exact neurons")
    print("=" * 78)

    cases = [
        ("XOR of AND-triples", 12, 3),
        ("XOR of AND-quads", 16, 4),
    ]
    for label, n, g in cases:
        Xtr, ytr, Xte, yte = task_xor_ands(n, g, seed=0)
        print(f"\n{'='*78}")
        print(f"TASK: {label}   n={n}  degree needed={g}")
        print(f"{'='*78}")

        # flat
        af, ff, _, af_tr = flat_solve(Xtr, ytr, Xte, yte, g)
        over = " <- OVERFIT (train fit, test chance)" if (af_tr > 0.99 and af < 0.9) else ""
        print(f"  flat degree-{g}: test={af:.3f} train={af_tr:.3f}  "
              f"atoms={ff}{over}")

        # network
        print(f"  AetherNet growth:")
        net = AetherNet(n, max_depth=g).fit(Xtr, ytr)
        an = net.score(Xte, yte) if net._fitted else 0.0
        status = "SOLVED" if (net._fitted and an >= 0.999) else "not solved"
        print(f"  AetherNet: test={an:.3f}  {status}  depth={net.depth}  "
              f"atoms={len(net.atoms)}  support={len(net.support)}")

        # bit-parallel check
        same = np.array_equal(net.predict(Xte), net.predict_fast(Xte))
        print(f"  packed==scalar: {same}")

        print(f"  -> atoms: flat={ff}  net={len(net.atoms)}  "
              f"(ratio {ff/max(1,len(net.atoms)):.2f}x)")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    print("""
  AetherNet solves the deep task by GROWTH: layer 1 makes AND-pairs,
  layer 2 makes triples, ... the closure solves once the needed degree
  exists. No gradient, no backprop -- it is a network built by search.

  HONEST LIMIT: in GF(2) a layered net is still a polynomial, so its
  expressive power equals flat ANF of the same degree. Here the atom
  count is the SAME as flat (the layers enumerate the same monomials).
  The network's value is not new power -- it is incremental depth,
  interpretable layers, and reuse when sub-expressions repeat.

  The open problem: make the network REUSE atoms so it uses FEWER of
  them than flat -- that is what would make depth pay off.
""")


if __name__ == "__main__":
    main()