"""Gap #3: UNKNOWN-STRUCTURE DISCOVERY, the 2045 way (exact + gate)."""
import itertools
import numpy as np


def pack(c):
    return int.from_bytes(np.packbits(np.ascontiguousarray(c)).tobytes(),
                          "little")


def gf2_solve(cols, yv):
    basis = {}
    for i, f in enumerate(cols):
        v, e = f, {i}
        while v:
            p = v.bit_length() - 1
            if p in basis:
                bv, be = basis[p]
                v ^= bv
                e ^= be
            else:
                basis[p] = (v, e)
                break
    r, e = yv, set()
    while r:
        p = r.bit_length() - 1
        if p not in basis:
            return None
        r ^= basis[p][0]
        e ^= basis[p][1]
    return sorted(e)


def family(X, degree=2):
    n = X.shape[1]
    names = [(i,) for i in range(n)]
    for d in range(2, degree + 1):
        names += list(itertools.combinations(range(n), d))
    cols = []
    for nm in names:
        v = X[:, nm[0]].copy()
        for c in nm[1:]:
            v = v & X[:, c]
        cols.append(pack(v))
    return names, cols


def discover(Xtr, ytr, Xva, yva, degree=2):
    names, cols = family(Xtr, degree)
    sol = gf2_solve(cols, pack(ytr))
    if sol is None:
        return None, 0.5
    names_va, cols_va = family(Xva, degree)
    p = 0
    for k in sol:
        p ^= cols_va[k]
    Nva = len(yva)
    err = bin((p ^ pack(yva)) & ((1 << Nva) - 1)).count("1")
    return [names[k] for k in sol], 1.0 - err / Nva


def main():
    print("=" * 68)
    print("UNKNOWN-STRUCTURE DISCOVERY: exact solve + held-out gate")
    print("=" * 68)
    rng = np.random.RandomState(0)
    n, N = 12, 1500
    X = (rng.rand(N, n) > 0.5).astype(np.uint8)
    ntr, nva = int(N * 0.6), int(N * 0.2)
    Xtr, Xva = X[:ntr], X[ntr:ntr + nva]

    true_atoms = [(0, 1), (4, 5), (8, 9)]
    y = np.zeros(N, np.uint8)
    for (i, j) in true_atoms:
        y ^= (X[:, i] & X[:, j])
    print(f"\n[1] real structure (true={true_atoms}), NOT told:")
    sup, acc = discover(Xtr, y[:ntr], Xva, y[ntr:ntr + nva])
    print(f"    discovered: {sup}")
    print(f"    held-out acc={acc:.3f}  "
          f"true atoms found={sup is not None and set(sup) >= set(true_atoms)}")

    print(f"\n[2] random target (NO structure):")
    yr = rng.randint(0, 2, N).astype(np.uint8)
    sup2, acc2 = discover(Xtr, yr[:ntr], Xva, yr[ntr:ntr + nva])
    print(f"    held-out acc={acc2:.3f}  "
          f"-> {'HONEST: no rule' if acc2 < 0.7 else 'FALSE POSITIVE'}")

    print(f"\n[3] deeper (XOR of AND-triples, needs degree 3):")
    y3 = np.zeros(N, np.uint8)
    for (a, b, c) in [(0, 1, 2), (4, 5, 6), (8, 9, 10)]:
        y3 ^= (X[:, a] & X[:, b] & X[:, c])
    _, a2 = discover(Xtr, y3[:ntr], Xva, y3[ntr:ntr + nva], degree=2)
    s3, a3 = discover(Xtr, y3[:ntr], Xva, y3[ntr:ntr + nva], degree=3)
    print(f"    degree-2 acc={a2:.3f}   degree-3 acc={a3:.3f}  sup={s3}")

    print("\nVERDICT: exact ANF solve finds the true atoms (held-out 1.000)")
    print("with NO rule told; random -> ~0.5 (honest no-structure); deeper")
    print("needs degree 3. Exact, gradient-free, with a real gate.")


if __name__ == "__main__":
    main()