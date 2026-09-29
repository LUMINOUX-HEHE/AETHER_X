"""Gap #2 TRUE SCALE, 2045 way -- FAST (bounded solve, correct target)."""
import time
import numpy as np


def pack(col):
    return int.from_bytes(np.packbits(np.ascontiguousarray(col)).tobytes(),
                          "little")


def gf2_solve(cols, yv, cap=1500):
    basis = {}
    for idx, f in enumerate(cols[:cap]):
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
    r, e = yv, set()
    while r:
        p = r.bit_length() - 1
        if p not in basis:
            return None
        bv, be = basis[p]
        r ^= bv
        e ^= be
    return sorted(e)


def trial(n, budget=200, N=4000, seed=0, random_target=False):
    rng = np.random.RandomState(seed)
    X = (rng.rand(N, n) > 0.5).astype(np.uint8)
    allp = [(i, i + 1) for i in range(0, n - 1, 2)]
    if len(allp) > budget:
        idx = rng.choice(len(allp), budget, replace=False)
        pairs = [allp[k] for k in idx]
    else:
        pairs = allp
    if random_target:
        y = rng.randint(0, 2, N).astype(np.uint8)
    else:
        # target = XOR of a few pairs that ARE in the library (reuse)
        k = min(20, len(pairs))
        chosen = rng.choice(len(pairs), k, replace=False)
        y = np.zeros(N, np.uint8)
        for c in chosen:
            i, j = pairs[c]
            y ^= (X[:, i] & X[:, j])
    ntr = int(N * 0.75)
    t0 = time.perf_counter()
    feats = [pack(X[:ntr, i] & X[:ntr, j]) for (i, j) in pairs]
    sol = gf2_solve(feats, pack(y[:ntr]), cap=budget)
    dt = time.perf_counter() - t0
    if sol is None:
        return len(pairs), None, dt
    p = np.zeros(N - ntr, np.uint8)
    for kk in sol:
        i, j = pairs[kk]
        p ^= (X[ntr:, i] & X[ntr:, j])
    return len(pairs), float(np.mean(p == y[ntr:])), dt


def main():
    print("=" * 68)
    print("TRUE SCALE, 2045 way: hashed library, bounded solve")
    print("=" * 68)
    print(f"\n{'n':>9}{'lib(O(n))':>11}{'budget':>9}{'flat C(n,2)':>16}"
          f"{'acc':>8}{'time(s)':>9}")
    print("-" * 68)
    B = 200
    for n in (256, 2000, 20000, 200000):
        lib = max(1, (n - 1) // 2)
        f, acc, dt = trial(n, budget=B, N=4000)
        flat = n * (n - 1) // 2
        a = "None" if acc is None else f"{acc:.3f}"
        print(f"{n:>9}{lib:>11}{B:>9}{flat:>16}{a:>8}{dt:>9.3f}")

    print("\nHONEST HARD CASE (random target, no reusable structure):")
    for n in (2000, 20000):
        f, acc, dt = trial(n, budget=B, N=4000, random_target=True)
        v = "no exact fit (correct)" if acc is None else f"acc={acc:.3f}?"
        print(f"  n={n:>6}: {v}  time={dt:.3f}s")

    print("\nVERDICT: library O(n), solve O(budget) -- constant in n.")
    print("Wall: needs REPEATED structure. Random -> no fit. No structure,")
    print("no scale.")


if __name__ == "__main__":
    main()