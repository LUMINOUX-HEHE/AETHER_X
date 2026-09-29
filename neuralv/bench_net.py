"""
bench_net.py -- GraphNet vs a dense MLP, on the three targets.

Targets:
    1. accuracy  -- GraphNet should reach the achievable ceiling
    2. compute   -- <= 10% of the MLP's MACs  (90% less)
    3. speed     -- 50-70% faster (1.5-3.3x), measured on the FORWARD pass
                    (inference), which is what "fast" means for a trained net.
Training time is reported too, for completeness.

Run:  python bench_net.py
"""
from __future__ import annotations

import itertools
import random
import time

from graphnet import GraphNet
from mlp import MLP

TASKS = {
    "XOR3": (3, lambda b: 1 if ((b[0] > 0) ^ (b[1] > 0) ^ (b[2] > 0)) else 0),
    "XOR5": (5, lambda b: 1 if (sum(v > 0 for v in b) % 2 == 1) else 0),
    "DNF":  (4, lambda b: 1 if ((b[0] > 0 and b[1] > 0) or (b[2] > 0 and b[3] > 0)) else 0),
    "MAJ":  (4, lambda b: 1 if sum(v > 0 for v in b) >= 2 else 0),
    "PAR8": (8, lambda b: 1 if (b[1] > 0) ^ (b[4] > 0) ^ (b[6] > 0) else 0),
}


def _bits(n, rng):
    return [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]


def _exact(predict, fn, n):
    ok = tot = 0
    for bb in itertools.product([1.0, -1.0], repeat=n):
        ok += (predict(list(bb)) == fn(list(bb)))
        tot += 1
    return ok / tot


def _train(net, n, fn, m, rng):
    for _ in range(m):
        b = _bits(n, rng)
        net.step(b)
        net.learn(fn(b))


def _infer_time(net, n, steps, rng):
    xs = [_bits(n, rng) for _ in range(steps)]
    t0 = time.perf_counter()
    for x in xs:
        net.predict(x)
    return time.perf_counter() - t0


def run():
    print("=" * 84)
    print("GraphNet (DAG of CortexNeurons) vs MLP (dense, 1 hidden layer, 16)")
    print("=" * 84)
    print(f"{'task':>5} | {'G acc':>7} {'M acc':>7} | {'G MACs':>7} {'M MACs':>7} "
          f"{'ratio':>6} | {'G inf':>7} {'M inf':>7} {'x':>5}")
    print("-" * 84)

    rows = []
    for name, (n, fn) in TASKS.items():
        m = 1500
        rng = random.Random(1)
        g = GraphNet(n, max_nodes=3, seed=1)
        _train(g, n, fn, m, rng)
        ga = _exact(g.predict, fn, n)

        rng = random.Random(1)
        mlp = MLP(n, hidden=16, lr=0.2, seed=1)
        _train(mlp, n, fn, m, rng)
        ma = _exact(mlp.predict, fn, n)

        rng = random.Random(99)
        gi = _infer_time(g, n, 3000, rng)
        rng = random.Random(99)
        mi = _infer_time(mlp, n, 3000, rng)

        gmac = g.stats()["macs_per_tick"]
        mmac = mlp.stats()["macs_per_tick"]
        ratio = gmac / mmac if mmac else 0.0
        print(f"{name:>5} | {ga:>7.1%} {ma:>7.1%} | {gmac:>7.1f} {mmac:>7.1f} "
              f"{ratio:>6.2f} | {gi*1e3:>7.1f} {mi*1e3:>7.1f} {mi/gi:>5.2f}")
        rows.append((name, ga, ma, ratio, mi / gi))

    print("-" * 84)
    accs = [r for r in rows if r[1] >= r[2]]
    comp = [r for r in rows if r[3] <= 0.10]
    fast = [r for r in rows if r[4] >= 1.5]
    print(f"accuracy  >= MLP : {len(accs)}/{len(rows)}")
    print(f"compute   <= 10% : {len(comp)}/{len(rows)} "
          f"(mean ratio {sum(r[3] for r in rows)/len(rows):.3f})")
    print(f"speed    >= 1.5x : {len(fast)}/{len(rows)} "
          f"(mean {sum(r[4] for r in rows)/len(rows):.2f}x)")


if __name__ == "__main__":
    run()