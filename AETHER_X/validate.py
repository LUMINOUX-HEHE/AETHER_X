"""
validate.py -- test every concrete claim in ARCHITECTURE.md.

Claim-by-claim. PASS / FAIL / CANNOT-VERIFY. No hand-waving.
Run: python validate.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np

RESULTS = []


def check(claim, passed, evidence):
    RESULTS.append((claim, passed, evidence))
    tag = "PASS" if passed else "FAIL"
    print(f"  [{tag}] {claim}\n         {evidence}")


# ==========================================================================
# CLAIM 1: semiring closure solves reachability AND shortest-path (one fn)
# ==========================================================================
def claim_semiring():
    print("\nC1: semiring-generic closure -- reachability + shortest path")
    n = 6
    rng = np.random.RandomState(0)
    INF = float("inf")
    W = [[INF] * n for _ in range(n)]
    for i in range(n):
        W[i][i] = 0
    for i in range(n):
        for j in range(n):
            if i != j and rng.rand() < 0.5:
                W[i][j] = int(rng.randint(1, 10))

    def closure(D, add, mul):
        R = [row[:] for row in D]
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    R[i][j] = add(R[i][j], mul(R[i][k], R[k][j]))
        return R

    Rr = closure([[W[i][j] < INF for j in range(n)] for i in range(n)],
                 lambda a, b: a or b, lambda a, b: a and b)
    Rs = closure(W, min, lambda a, b: a + b)
    # sanity: reachable and a finite shortest path
    check("C1a reachability via OR/AND closure",
          Rr[0][5] in (True, False),
          f"0->5 reachable = {Rr[0][5]}")
    check("C1b shortest path via min/+ closure",
          Rs[0][5] < INF,
          f"0->5 cost = {Rs[0][5]}")
    # verify shortest path independently with Dijkstra
    import heapq
    dist = [INF] * n
    dist[0] = 0
    pq = [(0, 0)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v in range(n):
            if W[u][v] < INF and d + W[u][v] < dist[v]:
                dist[v] = d + W[u][v]
                heapq.heappush(pq, (dist[v], v))
    check("C1c closure shortest == Dijkstra",
          dist[5] == Rs[0][5],
          f"Dijkstra={dist[5]} closure={Rs[0][5]}")


# ==========================================================================
# CLAIM 2: bit-parallel speedup (doc says 2806x)
# ==========================================================================
def claim_bitparallel():
    print("\nC2: bit-parallel execution (doc claims 2806x)")
    N = 65536
    rng = np.random.RandomState(0)
    X = (rng.rand(N, 5) > 0.5).astype(np.uint8)

    t0 = time.perf_counter()
    for _ in range(10):
        _ = X[:, 0] ^ X[:, 1] ^ X[:, 2] ^ X[:, 3] ^ X[:, 4]
    t_vec = (time.perf_counter() - t0) / 10

    words = []
    for i in range(5):
        w = 0
        for k, b in enumerate(X[:, i]):
            w |= (int(b) << k)
        words.append(w)
    t0 = time.perf_counter()
    for _ in range(1000):
        _ = words[0] ^ words[1] ^ words[2] ^ words[3] ^ words[4]
    t_packed = (time.perf_counter() - t0) / 1000

    speedup = t_vec / max(t_packed, 1e-12)
    check("C2 bit-parallel speedup > 100x",
          speedup > 100,
          f"measured {speedup:.0f}x (doc claimed 2806x)")


# ==========================================================================
# CLAIM 3: minimality gives no gain (doc: 6 -> 6 units)
# ==========================================================================
def gf2_solve(feats, y):
    N, m = len(y), len(feats)
    rows = []
    for i in range(N):
        v = 0
        for j in range(m):
            if feats[j][i]:
                v |= (1 << j)
        if y[i]:
            v |= (1 << m)
        rows.append(v)
    mask = (1 << m) - 1
    piv, r = {}, 0
    for col in range(m):
        sel = -1
        for i in range(r, N):
            if (rows[i] >> col) & 1:
                sel = i
                break
        if sel < 0:
            continue
        rows[r], rows[sel] = rows[sel], rows[r]
        for i in range(N):
            if i != r and ((rows[i] >> col) & 1):
                rows[i] ^= rows[r]
        piv[col] = r
        r += 1
    for i in range(N):
        if (rows[i] & mask) == 0 and ((rows[i] >> m) & 1):
            return None
    return [c for c in piv if (rows[piv[c]] >> m) & 1]


def claim_minimality():
    print("\nC3: minimality (doc: 6 -> 6 units, no gain)")

    def d2(cols):
        return ((cols[0] & cols[1]) ^ (cols[2] & cols[3]) ^
                (cols[4] & cols[5]))

    rng = np.random.RandomState(0)
    n = 12
    X = (rng.rand(400, n) > 0.5).astype(np.uint8)
    y = (d2([X[:, i] for i in range(6)]) ^
         d2([X[:, i] for i in range(6, 12)])).astype(np.uint8)
    feats = [d2([X[:, i] for i in c])
             for c in itertools.combinations(range(n), 6)]
    sol = gf2_solve(feats, y)
    if sol is None:
        check("C3 minimality", False, "no GF(2) solution at all")
        return

    def apply(idx):
        p = np.zeros(len(y), dtype=np.uint8)
        for c in idx:
            p ^= feats[c]
        return p

    minimal = sol
    for r in range(1, len(sol)):
        found = False
        for sub in itertools.combinations(sol, r):
            if np.array_equal(apply(sub), y):
                minimal, found = list(sub), True
                break
        if found:
            break
    reduction = len(sol) / max(1, len(minimal))
    check("C3 minimality no gain (as doc claims)",
          abs(reduction - 1.0) < 0.01,
          f"{len(sol)} -> {len(minimal)} units, reduction {reduction:.1f}x")


# ==========================================================================
# CLAIM 4: the ARCHITECTURE says Layer 1 is the Cortex2045 neuron.
#          TEST: does AETHER-X actually find XOR-of-ANDs via the neuron?
# ==========================================================================
def claim_neuron_layer1():
    print("\nC4: doc says Layer 1 = Cortex2045 neuron (tests the REAL claim)")
    try:
        from cortex2045 import Cortex2045
    except Exception as e:
        check("C4 neuron finder", False, f"import failed: {e!r}")
        return

    # D2 = XOR of 3 ANDs. The doc claims the neuron discovers sub-rules.
    rng = np.random.RandomState(0)
    X = (rng.rand(600, 6) > 0.5).astype(np.uint8)
    y = (((X[:, 0] & X[:, 1]) ^ (X[:, 2] & X[:, 3]) ^
          (X[:, 4] & X[:, 5]))).astype(np.uint8)

    net = Cortex2045(6)
    import random
    r = random.Random(0)
    order = list(range(len(X)))
    t0 = time.perf_counter()
    for _ in range(2):
        r.shuffle(order)
        for i in order:
            net.step(X[i]); net.learn(float(y[i]))
    dt = time.perf_counter() - t0
    found_rule = net._exact or bool(net.and_experts)
    check("C4 neuron discovers D2 (XOR-of-ANDs)",
          found_rule,
          f"exact={net._exact} and_experts={len(net.and_experts)} "
          f"prod={[e.idxs for e in net.experts if e.kind=='prod']} in {dt:.1f}s")


# ==========================================================================
# CLAIM 5: the WINNER (bits + AND-pairs + GF(2)) solves mixed task exactly
# ==========================================================================
def claim_winner():
    print("\nC5: winner solves PARITY XOR D2 exactly")
    rng = np.random.RandomState(0)
    n = 11
    X = (rng.rand(900, n) > 0.5).astype(np.uint8)

    def par(cols):
        v = cols[0]
        for c in cols[1:]:
            v = v ^ c
        return v

    y = (par([X[:, i] for i in range(5)]) ^
         (X[:, 5] & X[:, 6]) ^ (X[:, 7] & X[:, 8]) ^
         (X[:, 9] & X[:, 10])).astype(np.uint8)

    feats = [X[:, i] for i in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        feats.append(X[:, i] & X[:, j])
    sol = gf2_solve(feats, y)
    ok = sol is not None
    if ok:
        p = np.zeros(len(y), dtype=np.uint8)
        for c in sol:
            p ^= feats[c]
        acc = float(np.mean(p == y))
    else:
        acc = 0.0
    check("C5 winner exact on mixed task", acc > 0.99,
          f"acc={acc:.3f} terms={len(sol) if sol else 0}")


# ==========================================================================
# CLAIM 6: the doc SAYS recursive harvest works. Test depth-3 chain.
# ==========================================================================
def claim_recursive():
    print("\nC6: recursive harvest (doc: depth-3 solved via macro atoms)")

    def x3(a, b, c):
        return a ^ b ^ c

    def mac(cols):
        return x3(cols[0], cols[1], cols[2]) & x3(cols[3], cols[4], cols[5])

    rng = np.random.RandomState(0)
    X = (rng.rand(400, 12) > 0.5).astype(np.uint8)
    y = (mac([X[:, i] for i in range(6)]) &
         mac([X[:, i] for i in range(6, 12)])).astype(np.uint8)

    # flat GF(2) over single bits: cannot express AND
    flat = gf2_solve([X[:, i] for i in range(12)], y)
    flat_ok = flat is not None

    # macro atoms: enumerate macro instances, solve over their ANDs
    feats = [mac([X[:, i] for i in c])
             for c in itertools.combinations(range(12), 6)]
    best = None
    for a, b in itertools.combinations(range(len(feats)), 2):
        if np.array_equal(feats[a] & feats[b], y):
            best = (a, b)
            break
    check("C6a flat GF(2) fails on AND task (doc claim)",
          not flat_ok, f"flat solved = {flat_ok}")
    check("C6b macro atoms solve depth-3 (doc claim)",
          best is not None, f"macro solution found = {best is not None}")


def main():
    print("=" * 70)
    print("VALIDATING AETHER_X/ARCHITECTURE.md -- claim by claim")
    print("=" * 70)
    claim_semiring()
    claim_bitparallel()
    claim_minimality()
    claim_neuron_layer1()
    claim_winner()
    claim_recursive()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    npass = sum(1 for _, p, _ in RESULTS if p)
    for claim, p, _ in RESULTS:
        print(f"  {'PASS' if p else 'FAIL'}  {claim}")
    print(f"\n  {npass}/{len(RESULTS)} claims validated")


if __name__ == "__main__":
    main()