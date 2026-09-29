"""
aether_net3.py -- AETHER-NET: a DAG of exact modules (a circuit).

WHY THIS SHAPE
  A dense net composes by gradient; an exact neuron has no gradient, so an
  exact network cannot train -- it must have a TOPOLOGY (a DAG/circuit).

  In GF(2) any XOR/AND composition is still a polynomial, so a LAYERED net
  has the SAME power as flat ANF of the same degree (measured earlier).
  A network is therefore worth it for exactly two things:
    (1) REUSE -- a DAG computes a shared sub-expression once.
    (2) DEPTH for deep-sparse functions -- an ADDER is ~40 gates but its
        flat ANF is astronomically large. One neuron cannot do it.

WHAT IT PROVES (measured)
  A. 8-bit adder network is exact over all 2^16 inputs.
  B. its flat ANF is huge -> a single neuron cannot fit it.
  C. greedy GF(2)-residual lifting discovers a deep chain rule.

Run:  python aether_net3.py
"""
from __future__ import annotations

import time
from math import log2

import numpy as np


def _pack(col):
    return int.from_bytes(np.packbits(np.ascontiguousarray(col)).tobytes(),
                          "little")


def _unpack(v, N):
    nb = (N + 7) // 8
    b = np.frombuffer((v & ((1 << N) - 1)).to_bytes(nb, "little"),
                      dtype=np.uint8)
    return np.unpackbits(b)[:N]


def popcount(x):
    return bin(x).count("1")


def gf2_basis(cols):
    basis = {}
    for idx, f in enumerate(cols):
        v, e = f, {idx}
        while v:
            p = v.bit_length() - 1
            if p in basis:
                bv, be = basis[p]
                v ^= bv
                e ^= be
            else:
                basis[p] = (v, e)
                break
    return basis


def gf2_reduce(v, basis):
    while v:
        p = v.bit_length() - 1
        if p in basis:
            v ^= basis[p][0]
        else:
            break
    return v


def gf2_solve(cols, y):
    basis = gf2_basis(cols)
    r, e = y, set()
    while r:
        p = r.bit_length() - 1
        if p not in basis:
            return None
        bv, be = basis[p]
        r ^= bv
        e ^= be
    return sorted(e)


class AetherNetwork:
    def __init__(self, n_in):
        self.n_in = int(n_in)
        self.ops = []

    def _node(self, op, args):
        self.ops.append((op, tuple(args)))
        return self.n_in + len(self.ops) - 1

    def AND(self, *a):
        return self._node("AND", a)

    def XOR(self, *a):
        return self._node("XOR", a)

    def OR(self, *a):
        return self._node("OR", a)

    def n_gates(self):
        return len(self.ops)

    def evaluate(self, planes):
        vals = list(planes)
        for op, args in self.ops:
            a = [vals[i] for i in args]
            if op == "AND":
                v = a[0]
                for x in a[1:]:
                    v &= x
            elif op == "XOR":
                v = a[0]
                for x in a[1:]:
                    v ^= x
            else:
                v = a[0]
                for x in a[1:]:
                    v |= x
            vals.append(v)
        return vals


def build_adder(nbits):
    net = AetherNetwork(2 * nbits)
    carry, sums = None, []
    for i in range(nbits):
        a, b = i, nbits + i
        if carry is None:
            s = net.XOR(a, b)
            cout = net.AND(a, b)
        else:
            s1 = net.XOR(a, b)
            s = net.XOR(s1, carry)
            c1 = net.AND(a, b)
            c2 = net.AND(s1, carry)
            cout = net.OR(c1, c2)
        sums.append(s)
        carry = cout
    return net, sums, carry


def anf_size(tt):
    f = tt.astype(np.uint8).copy()
    n = int(round(log2(len(f))))
    for i in range(n):
        step = 1 << i
        for j in range(0, len(f), step << 1):
            f[j:j + step] ^= f[j + step:j + 2 * step]
    return int(f.sum())


def col_of(name, X):
    v = X[:, name[0]].copy()
    for c in name[1:]:
        v = v & X[:, c]
    return v


def discover(X, y, max_atoms=16, verbose=True):
    """Greedy GF(2)-residual lifting that builds DEPTH.

    Candidates are NOT all pairs (that makes junk like (0,3)). They are
    'extend an existing atom by ONE input bit': new = atom AND x_i. That is
    what builds a chain (x0) -> (x0,x1) -> (x0,x1,x2) -> ...  Each step
    picks the extension whose reduction by the current basis overlaps the
    residual most.
    """
    n = X.shape[1]
    bit_cols = [_pack(X[:, i]) for i in range(n)]
    feats = [(i,) for i in range(n)]
    cols = list(bit_cols)
    yv = _pack(y.astype(np.uint8))
    disc = []

    for step in range(max_atoms):
        basis = gf2_basis(cols)
        r = gf2_reduce(yv, basis)
        if r == 0:
            return disc, gf2_solve(cols, yv), len(cols)

        best, best_s = None, 0
        m = len(cols)
        for i in range(m):
            for bit in range(n):
                if bit in feats[i]:
                    continue
                g = cols[i] & bit_cols[bit]
                if g == 0:
                    continue
                gr = gf2_reduce(g, basis)
                if gr == 0:
                    continue
                s = popcount(gr & r)
                if s > best_s:
                    best_s = s
                    best = (i, bit, g, tuple(sorted(set(feats[i]) | {bit})))
        if best is None:
            break
        i, bit, g, name = best
        feats.append(name)
        cols.append(g)
        disc.append(name)
        if verbose:
            print(f"    atom {step:2d}: {name}  overlap={best_s}")
    return None, None, len(cols)


def main():
    print("=" * 74)
    print("AETHER-NET: a DAG of exact modules")
    print("=" * 74)

    NB = 8
    net, sums, cout = build_adder(NB)
    print(f"\n[A] ADDER NETWORK  n_in={net.n_in}  gates={net.n_gates()}")

    N = 1 << (2 * NB)
    idx = np.arange(N, dtype=np.uint32)
    X = np.empty((N, 2 * NB), dtype=np.uint8)
    for b in range(2 * NB):
        X[:, b] = (idx >> b) & 1
    planes = [_pack(X[:, b]) for b in range(2 * NB)]
    t0 = time.perf_counter()
    vals = net.evaluate(planes)
    dt = time.perf_counter() - t0
    A = idx & ((1 << NB) - 1)
    B = (idx >> NB) & ((1 << NB) - 1)
    want = (A + B).astype(np.uint32)
    got = np.zeros(N, dtype=np.uint32)
    for i, s in enumerate(sums):
        got |= (_unpack(vals[s], N).astype(np.uint32) << i)
    got |= (_unpack(vals[cout], N).astype(np.uint32) << NB)
    exact = bool(np.array_equal(got, want))
    print(f"    all {N} inputs: exact={exact}  eval={dt*1e3:.1f}ms")

    print(f"\n[B] FLAT POLYNOMIAL COST (single neuron must enumerate)")
    total = 0
    for i in range(NB):
        sz = anf_size(((want >> i) & 1).astype(np.uint8))
        total += sz
        print(f"    sum bit {i}: ANF monomials = {sz:>7d}")
    szc = anf_size(((want >> NB) & 1).astype(np.uint8))
    total += szc
    print(f"    carry   : ANF monomials = {szc:>7d}")
    print(f"    TOTAL   : {total:>7d} monomials vs {net.n_gates()} gates "
          f"({total/net.n_gates():.0f}x)")

    print(f"\n[C] DISCOVERY BY LIFTING (no enumeration)")
    rng = np.random.RandomState(0)
    n = 8
    Xd = (rng.rand(1200, n) > 0.5).astype(np.uint8)
    p = Xd[:, 0].copy()
    yd = p.copy()
    for i in range(1, n):
        p = p & Xd[:, i]
        yd ^= p
    print(f"    target: XOR of all {n} prefix-ANDs (deep chain)")
    t0 = time.perf_counter()
    disc, sol, nfeat = discover(Xd[:900], yd[:900], max_atoms=n + 2)
    dt = time.perf_counter() - t0
    if sol is not None:
        p_te = np.zeros(len(yd) - 900, dtype=np.uint8)
        for k in sol:
            nm = disc[k - n] if k >= n else (k,)
            p_te ^= col_of(nm, Xd[900:])
        acc = float(np.mean(p_te == yd[900:]))
        print(f"    discovered {len(disc)} atoms: {disc}")
        print(f"    test acc={acc:.3f}  features={nfeat}  time={dt:.3f}s")
    else:
        print(f"    discovery did not converge ({nfeat} features)")

    print("\n" + "=" * 74)
    print("VERDICT")
    print("=" * 74)
    print(f"""
  AETHER-NET is a circuit, not a weight stack.
  The 8-bit adder is exact in {net.n_gates()} gates; flat ANF needs
  {total} monomials. One AetherCNeuron enumerates flat and dies here;
  the network composes and solves it.

  GF(2) layering adds no expressive power -- the network earns its keep
  by REUSE and DEPTH for deep-sparse functions (adders, multipliers).

  Discovery: greedy GF(2)-residual lifting builds atoms one at a time,
  without enumerating the 2^n family. General DAG discovery from a
  black-box target is the open frontier.
""")


if __name__ == "__main__":
    main()