"""bench_cortex.py -- rigorous benchmark for CortexNeuron (cortex.py)."""
from __future__ import annotations
import itertools, random, sys, time
import numpy as np
from cortex import CortexNeuron
import neuron2045 as N1


def _bits(n, rng):
    return [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]


TASKS = {
    "AND": lambda b: 1 if (b[0] > 0 and b[1] > 0) else 0,
    "OR":  lambda b: 1 if (b[0] > 0 or b[1] > 0) else 0,
    "XOR3": lambda b: 1 if ((b[0] > 0) ^ (b[1] > 0) ^ (b[2] > 0)) else 0,
    "MAJ": lambda b: 1 if sum(1 for v in b if v > 0) >= 2 else 0,
    "DNF": lambda b: 1 if ((b[0] > 0 and b[1] > 0) or (b[2] > 0 and b[3] > 0)) else 0,
}


def make_bool(fn, n, m, rng, noise=0.0, drop=0.0, pos_rate=0.5):
    X, y, guard = [], [], 0
    while len(X) < m and guard < m * 200:
        guard += 1
        b = _bits(n, rng)
        lab = fn(b)
        if pos_rate < 0.5 and lab == 1 and rng.random() > pos_rate:
            continue
        x = []
        for v in b:
            if drop and rng.random() < drop:
                x.append(0.0); continue
            x.append(v + (rng.gauss(0.0, noise) if noise else 0.0))
        X.append(x); y.append(lab)
    return X, y


def rule_ref(fn, X, y):
    # achievable reference: apply the rule to the OBSERVED (noisy/dropped)
    # inputs and compare against the label (which came from clean bits).
    ok = 0
    for x, yi in zip(X, y):
        b = [1 if v > 0 else -1 for v in x]
        ok += (fn(b) == yi)
    return ok / len(y)


def train(net, X, y, epochs=1):
    idx = list(range(len(X)))
    for _ in range(epochs):
        random.shuffle(idx)
        for i in idx:
            net.step(X[i]); net.learn(y[i])


def acc(net, X, y):
    return sum(net.predict(x) == yi for x, yi in zip(X, y)) / len(y)


def exact(net, fn, n):
    ok = tot = 0
    for bits in itertools.product([1.0, -1.0], repeat=n):
        x = list(bits); ok += (net.predict(x) == fn(x)); tot += 1
    return ok / tot


def bool_suite():
    print("\n" + "=" * 84)
    print("1. BOOLEAN TASKS -- exact truth-table accuracy, one constructor arg")
    print("=" * 84)
    conds = [("clean", 0.0, 0.0, 0.5), ("noise0.2", 0.2, 0.0, 0.5),
             ("noise0.5", 0.5, 0.0, 0.5), ("drop0.2", 0.0, 0.2, 0.5),
             ("drop0.5", 0.0, 0.5, 0.5), ("imb90/10", 0.0, 0.0, 0.111),
             ("imb99/1", 0.0, 0.0, 0.0101)]
    print(f"{'task':>5} {'condition':>10} | {'score':>7} {'ceiling':>8}")
    print("-" * 40)
    for task, fn in TASKS.items():
        n = 4
        for cname, noise, drop, posr in conds:
            rng = random.Random(hash((task, cname)) & 0xFFFF)
            Xtr, ytr = make_bool(fn, n, 2000, rng, noise, drop, posr)
            net = CortexNeuron(n); train(net, Xtr, ytr)
            if noise or drop:
                a = acc(net, Xtr, ytr); ceil = rule_ref(fn, Xtr, ytr)
            else:
                a = exact(net, fn, n); ceil = 1.0
            print(f"{task:>5} {cname:>10} | {a:>7.1%} {ceil:>8.1%}")


def parity_suite():
    print("\n" + "=" * 84)
    print("2. SPARSE PARITY -- hidden k-subset")
    print("=" * 84)
    print(f"{'n':>3} {'k':>2} {'noise':>5} | {'acc':>7} {'subset':>6} {'experts':>7} {'E/tick':>7}")
    print("-" * 46)
    for n in (8, 16, 24, 32):
        for k in (2, 3, 4, 6):
            for noise in (0.0, 0.1, 0.2):
                rng = random.Random(n * 100 + k * 10 + int(noise * 10))
                hid = tuple(sorted(rng.sample(range(n), k)))
                def sample():
                    b = _bits(n, rng); p = 1.0
                    for i in hid: p *= b[i]
                    if noise and rng.random() < noise: p = -p
                    return b, (1 if p > 0 else 0)
                net = CortexNeuron(n)
                for _ in range(4000):
                    x, y = sample(); net.step(x); net.learn(y)
                ok = 0
                for _ in range(2000):
                    x, y = sample(); ok += (net.predict(x) == y)
                found = any(set(e.idxs) == set(hid) for e in net.experts)
                print(f"{n:>3} {k:>2} {noise:>5.1f} | {ok/2000:>7.1%} {str(found):>6} "
                      f"{len(net.experts):>7} {net.stats()['energy_per_tick']:>7.2f}", flush=True)


def seed_suite():
    print("\n" + "=" * 84)
    print("3. SEED ROBUSTNESS -- exact accuracy over 5 seeds")
    print("=" * 84)
    hid = (1, 4, 6)
    def par8(b):
        p = 1.0
        for i in hid: p *= b[i]
        return 1 if p > 0 else 0
    for name, n, fn in [("XOR3",3,TASKS["XOR3"]),("DNF",4,TASKS["DNF"]),
                        ("MAJ",4,TASKS["MAJ"]),("PAR8",8,par8)]:
        accs = []
        for s in range(5):
            r = random.Random(s); Xtr, ytr = make_bool(fn, n, 3000, r)
            net = CortexNeuron(n); train(net, Xtr, ytr)
            accs.append(exact(net, fn, n))
        print(f"  {name:>6}: min={min(accs):.0%}  all={[f'{a:.0%}' for a in accs]}")


def train_size_suite():
    print("\n" + "=" * 84)
    print("4. TRAIN-SIZE SWEEP -- samples needed (XOR3, clean, exact test)")
    print("=" * 84)
    print(f"  {'train m':>8} {'exact':>7}")
    for m in (20, 50, 100, 300, 1000, 3000):
        r = random.Random(1000 + m); Xtr, ytr = make_bool(TASKS["XOR3"], 3, m, r)
        net = CortexNeuron(3); train(net, Xtr, ytr)
        print(f"  {m:>8} {exact(net, TASKS['XOR3'], 3):>7.1%}")


def energy_suite():
    print("\n" + "=" * 84)
    print("5. ENERGY vs v1 (neuron2045) -- AND clean, same stream")
    print("=" * 84)
    r = random.Random(0)
    m = N1.Neuron2045(n_in=4, max_synapses=8, max_delay=0, threshold=0.4, lr=0.05, weight_decay=0.0)
    for _ in range(2000):
        x = [r.choice([0.0, 0.0, 1.0, -1.0]) for _ in range(4)]
        m.step(x); m.learn(1.0 if (x[0] > 0 and x[1] > 0) else 0.0)
    e1 = N1.energy(m) / m.ticks
    r2 = random.Random(0); net = CortexNeuron(4)
    for _ in range(2000):
        x = _bits(4, r2); net.step(x); net.learn(1 if (x[0] > 0 and x[1] > 0) else 0)
    print(f"  v1 neuron2045   : E/tick={e1:>6.2f}  (needs ~8 config knobs)")
    print(f"  v2 CortexNeuron : E/tick={net.stats()['energy_per_tick']:>6.2f}  "
          f"(n_in=4 only), experts={len(net.experts)}")


def wallclock_suite():
    print("\n" + "=" * 84)
    print("6. WALL-CLOCK -- 4000 ticks, n=8")
    print("=" * 84)
    r = random.Random(0); net = CortexNeuron(8); t = time.time()
    for _ in range(4000):
        x = _bits(8, r); net.step(x); net.learn(1 if x[0] > 0 else 0)
    print(f"  CortexNeuron(8): {time.time()-t:>6.2f}s for 4000 ticks")


def failure_suite():
    print("\n" + "=" * 84)
    print("7. FAILURE REPORT -- where does it drop below the achievable ceiling?")
    print("=" * 84)
    cases = [("XOR3 clean", 3, TASKS["XOR3"], 0.0, 0.0, 0.5),
             ("XOR3 noise0.5", 3, TASKS["XOR3"], 0.5, 0.0, 0.5),
             ("DNF clean", 4, TASKS["DNF"], 0.0, 0.0, 0.5),
             ("AND imb99/1", 4, TASKS["AND"], 0.0, 0.0, 0.0101),
             ("MAJ drop0.5", 4, TASKS["MAJ"], 0.0, 0.5, 0.5)]
    for name, n, fn, noise, drop, posr in cases:
        r = random.Random(21); Xtr, ytr = make_bool(fn, n, 2000, r, noise, drop, posr)
        net = CortexNeuron(n); train(net, Xtr, ytr)
        a = acc(net, Xtr, ytr); ceil = rule_ref(fn, Xtr, ytr)
        flag = "AT/BELOW CHANCE" if a <= 0.55 else ""
        print(f"  {name:>14} | acc={a:>6.1%} ceiling={ceil:>6.1%} {flag}")


def main():
    t0 = time.time()
    bool_suite(); seed_suite(); train_size_suite(); energy_suite()
    wallclock_suite(); failure_suite()
    if "parity" in sys.argv:
        parity_suite()
    else:
        print("\n(parity scaling omitted -- run: python bench_cortex.py parity)")
    print(f"\ntotal wall-clock: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
