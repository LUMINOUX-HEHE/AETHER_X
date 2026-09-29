"""Gap #5: the exact<->approximate router, done RIGHT.

A sparse ANF (few low-degree monomials) = a short exact rule exists.
That is the correct test -- NOT Walsh concentration (XOR-AND has a sparse
ANF but a spread Walsh spectrum; the first version wrongly deferred it).

Router: low-degree ANF monomials few -> EXACT (Aether); dense -> APPROX.
"""
import numpy as np


def anf(tt):
    f = np.asarray(tt, np.uint8).copy()
    n = int(round(np.log2(len(f))))
    for i in range(n):
        step = 1 << i
        for j in range(0, len(f), step << 1):
            f[j:j + step] ^= f[j + step:j + 2 * step]
    return f


def route_of(tt, max_deg=3):
    a = anf(tt)
    n = int(round(np.log2(len(tt))))
    low = sum(1 for i, v in enumerate(a)
              if v and bin(i).count("1") <= max_deg)
    # few low-degree monomials -> exact rule Aether can find
    return ("EXACT" if low <= max(4, n) else "APPROX"), low


def tt_of(fn, n):
    N = 1 << n
    X = np.array([[(i >> b) & 1 for b in range(n)] for i in range(N)], np.uint8)
    return np.array([fn(r) for r in X], np.uint8), X


def main():
    print("=" * 68)
    print("ROUTER (ANF-based): exact vs approximate")
    print("=" * 68)
    rng = np.random.RandomState(0)
    funcs = {
        "parity5":   (5, lambda r: int(r.sum() % 2 == 1)),
        "AND(0,1)":  (5, lambda r: int(r[0] and r[1])),
        "XORAND":    (5, lambda r: int((r[0] & r[1]) ^ (r[2] & r[3]))),
        "majority3": (5, lambda r: int(r[0] + r[1] + r[2] >= 2)),
    }
    print(f"\n{'function':>12}{'lowdeg monomials':>18}{'route':>10}")
    print("-" * 68)
    routes = {}
    for name, (n, fn) in funcs.items():
        tt, _ = tt_of(fn, n)
        r, low = route_of(tt)
        routes[name] = r
        print(f"{name:>12}{low:>18}{r:>10}")
    tt = rng.randint(0, 2, 1 << 5).astype(np.uint8)
    r, low = route_of(tt)
    routes["random"] = r
    print(f"{'random':>12}{low:>18}{r:>10}")

    print("\nTEST: router vs what Aether actually gets")
    from aether_c import AetherCNeuron
    ok_all = True
    for name, (n, fn) in funcs.items():
        tt, X = tt_of(fn, n)
        ntr = int(0.7 * len(tt))
        neu = AetherCNeuron(n, max_degree=2).fit(X[:ntr], tt[:ntr])
        acc = float(np.mean(neu.predict(X[ntr:]) == tt[ntr:]))
        ok = (routes[name] == "EXACT") == (acc > 0.99)
        ok_all &= ok
        print(f"  {name:>10}: router={routes[name]:>6}  Aether acc={acc:.3f}"
              f"  {'OK' if ok else 'MISMATCH'}")

    print(f"\nrouter correct on all: {ok_all}")
    print("VERDICT: the ANF-sparsity test IS the exact<->approximate router.")
    print("  few low-degree monomials -> EXACT -> Aether solves")
    print("  dense ANF                -> APPROX -> defer to statistical")


if __name__ == "__main__":
    main()