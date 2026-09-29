"""
compare_neurons.py -- deep comparison: CortexNeuron vs GatedColumn.

Tests
  A. single task (parity n8k3): does the column hurt when one cell suffices?
  B. sequential 4 rules, blocked order: retention
  C. sequential 4 rules, interleaved order: retention
  D. noise sweep on a single rule
  E. cost: wall-clock, energy proxy, cells/experts
  F. capacity pressure: 5 rules, max_cells=3
  G. overlapping blocks: contradictory context (expected to fail)
"""
import random, itertools, time
import numpy as np
from cortex import CortexNeuron
from column import GatedColumn, BLOCKS, N_IN, _make_sample, _exact

HID = (1, 4, 6)
def par8(b):
    p = 1.0
    for i in HID:
        p *= b[i]
    return 1 if p > 0 else 0

def bits(n, r):
    return [1.0 if r.random() < 0.5 else -1.0 for _ in range(n)]

def acc_sample(predict, fn, n, rng, N=2000):
    ok = 0
    for _ in range(N):
        x = bits(n, rng)
        ok += (predict(x) == fn(x))
    return ok / N

print("="*72)
print("A. SINGLE TASK: parity n=8 k=3 (does the column add overhead?)")
print("="*72)
for seed in range(3):
    r = random.Random(seed)
    Xtr = [bits(8, r) for _ in range(4000)]
    ytr = [par8(x) for x in Xtr]
    rng = random.Random(999)
    # CortexNeuron
    c = CortexNeuron(8)
    t = time.time()
    for x, y in zip(Xtr, ytr):
        c.step(x); c.learn(y)
    ct = time.time() - t
    ca = acc_sample(c.predict, par8, 8, rng)
    # GatedColumn (n=8, no block padding needed -- dims 0..7)
    rng2 = random.Random(999)
    col = GatedColumn(n_in=8)
    t = time.time()
    for x, y in zip(Xtr, ytr):
        col.step_learn(x, y)
    qt = time.time() - t
    qa = acc_sample(col.predict, par8, 8, rng2)
    print(f"  seed{seed}: CortexNeuron acc={ca:.3f} t={ct:.2f}s exp={len(c.experts)}"
          f" | GatedColumn acc={qa:.3f} t={qt:.2f}s cells={len(col.cells)}")

print()
print("="*72)
print("B. SEQUENTIAL 4 RULES, BLOCKED (each 2500 ticks, no task label)")
print("="*72)
for seed in range(3):
    rng = random.Random(seed)
    random.seed(seed); np.random.seed(seed)
    # single CortexNeuron(n=20): trained on all blocks in sequence -> forgets
    c = CortexNeuron(20)
    for name, start, width, fn in BLOCKS:
        r2 = random.Random(seed*100+start)
        for _ in range(2500):
            x, y = _make_sample(start, width, fn, r2)
            c.step(x); c.learn(y)
    def cpred(x): return c.predict(x)
    c_ret = [_exact(st, w, f, cpred) for nm, st, w, f in BLOCKS]
    # column
    rng = random.Random(seed)
    random.seed(seed); np.random.seed(seed)
    col = GatedColumn(n_in=N_IN)
    for name, start, width, fn in BLOCKS:
        r2 = random.Random(seed*100+start)
        for _ in range(2500):
            x, y = _make_sample(start, width, fn, r2)
            col.step_learn(x, y)
    q_ret = [_exact(st, w, f, col.predict) for nm, st, w, f in BLOCKS]
    print(f"  seed{seed}: CortexNeuron retention={[f'{a:.0%}' for a in c_ret]}")
    print(f"           GatedColumn  retention={[f'{a:.0%}' for a in q_ret]} cells={len(col.cells)}")

print()
print("="*72)
print("C. SEQUENTIAL 4 RULES, INTERLEAVED (switch every 200 ticks, 3 rounds)")
print("="*72)
for seed in range(3):
    random.seed(seed); np.random.seed(seed)
    c = CortexNeuron(20)
    rng = random.Random(seed)
    for rnd in range(3*len(BLOCKS)):
        nm, st, w, fn = BLOCKS[rnd % len(BLOCKS)]
        for _ in range(200):
            x, y = _make_sample(st, w, fn, rng)
            c.step(x); c.learn(y)
    c_ret = [_exact(st, w, f, c.predict) for nm, st, w, f in BLOCKS]
    random.seed(seed); np.random.seed(seed)
    col = GatedColumn(n_in=N_IN)
    rng = random.Random(seed)
    for rnd in range(3*len(BLOCKS)):
        nm, st, w, fn = BLOCKS[rnd % len(BLOCKS)]
        for _ in range(200):
            x, y = _make_sample(st, w, fn, rng)
            col.step_learn(x, y)
    q_ret = [_exact(st, w, f, col.predict) for nm, st, w, f in BLOCKS]
    print(f"  seed{seed}: CortexNeuron retention={[f'{a:.0%}' for a in c_ret]}")
    print(f"           GatedColumn  retention={[f'{a:.0%}' for a in q_ret]} cells={len(col.cells)}")

print()
print("="*72)
print("D. NOISE SWEEP -- single rule XOR3, feature noise 0..0.4")
print("="*72)
def xor3(x): return 1 if ((x[0]>0)^(x[1]>0)^(x[2]>0)) else 0
print(f"  {'noise':>6} {'CortexNeuron':>13} {'GatedColumn':>12}")
for noise in (0.0, 0.1, 0.2, 0.3, 0.4):
    rng = random.Random(7)
    Xtr, ytr = [], []
    for _ in range(3000):
        b = bits(3, rng)
        xn = [v + (rng.gauss(0, noise) if noise else 0.0) for v in b]
        Xtr.append(xn); ytr.append(xor3(b))
    c = CortexNeuron(3)
    for x, y in zip(Xtr, ytr): c.step(x); c.learn(y)
    col = GatedColumn(n_in=3)
    for x, y in zip(Xtr, ytr): col.step_learn(x, y)
    rng2 = random.Random(77)
    ca = acc_sample(c.predict, lambda b: xor3(b), 3, rng2)
    rng3 = random.Random(77)
    qa = acc_sample(col.predict, lambda b: xor3(b), 3, rng3)
    print(f"  {noise:>6.1f} {ca:>13.3f} {qa:>12.3f}")

print()
print("="*72)
print("E. COST -- parity n8k3, 4000 ticks")
print("="*72)
r = random.Random(0)
Xtr = [bits(8, r) for _ in range(4000)]
ytr = [par8(x) for x in Xtr]
c = CortexNeuron(8); t = time.time()
for x, y in zip(Xtr, ytr): c.step(x); c.learn(y)
ct = time.time()-t
col = GatedColumn(n_in=8); t = time.time()
for x, y in zip(Xtr, ytr): col.step_learn(x, y)
qt = time.time()-t
print(f"  CortexNeuron: {ct:.2f}s  experts={len(c.experts)}  E/tick={c.stats()['energy_per_tick']:.2f}")
print(f"  GatedColumn : {qt:.2f}s  cells={len(col.cells)}  ratio={qt/ct:.1f}x")
