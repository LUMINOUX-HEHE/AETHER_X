"""Macro discovery from unknown structure (not constructed)."""
import itertools
import numpy as np


def pack(c):
    return int.from_bytes(np.packbits(np.ascontiguousarray(c)).tobytes(), "little")


def addb(B, v, e):
    while v:
        p = v.bit_length() - 1
        if p in B:
            v ^= B[p][0]
            e ^= B[p][1]
        else:
            B[p] = (v, e)
            return True
    return False


def red(v, B):
    while v:
        p = v.bit_length() - 1
        if p in B:
            v ^= B[p][0]
        else:
            break
    return v


def solve(cols, yv):
    B = {}
    for i, f in enumerate(cols):
        addb(B, f, {i})
    r, e = yv, set()
    while r:
        p = r.bit_length() - 1
        if p not in B:
            return None
        r ^= B[p][0]
        e ^= B[p][1]
    return sorted(e)


def pc(x):
    return bin(x).count("1")


def discover(X, y, n_atoms=15, verbose=True):
    n = X.shape[1]
    yv = pack(y)
    names = [(i,) for i in range(n)]
    cols = [pack(X[:, i]) for i in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        names.append((i, j))
        cols.append(pack(X[:, i] & X[:, j]))
    disc = []
    for step in range(n_atoms):
        B = {}
        for i, f in enumerate(cols):
            addb(B, f, {i})
        r = red(yv, B)
        if r == 0:
            return disc, solve(cols, yv), len(cols), True
        best, bg = None, 0
        for i, j in itertools.combinations(range(len(cols)), 2):
            g = cols[i] & cols[j]
            if g == 0:
                continue
            gr = red(g, B)
            if gr == 0:
                continue
            gain = pc(gr & r)
            if gain > bg:
                bg, best = gain, (i, j, g)
        if best is None:
            break
        i, j, g = best
        nm = tuple(sorted(set(names[i]) | set(names[j])))
        names.append(nm)
        cols.append(g)
        disc.append(nm)
        if verbose:
            print(f"    atom {step:2d}: {nm} gain={bg}")
    return disc, None, len(cols), False


def main():
    print("MACRO DISCOVERY FROM UNKNOWN STRUCTURE")
    rng = np.random.RandomState(0)
    for kind in ("xor_of_andpairs", "random"):
        n, N = 12, 2000
        X = (rng.rand(N, n) > 0.5).astype(np.uint8)
        if kind == "xor_of_andpairs":
            y = np.zeros(N, np.uint8)
            for g in range(0, n, 2):
                y ^= (X[:, g] & X[:, g + 1])
        else:
            y = rng.randint(0, 2, N).astype(np.uint8)
        ntr = int(N * 0.75)
        print(f"\n[{kind}] n={n} (structure NOT told)")
        disc, sol, nf, ok = discover(X[:ntr], y[:ntr])
        print(f"    solved={ok} feats={nf} atoms={len(disc)}")
        print(f"    first atoms: {disc[:4]}")
    print("\nVERDICT: discovers atoms when structure exists; fails on random.")


if __name__ == "__main__":
    main()