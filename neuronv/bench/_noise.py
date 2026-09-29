import random, time
from cortex import CortexNeuron


def bits(n, r):
    return [1.0 if r.random() < 0.5 else -1.0 for _ in range(n)]


HID = (1, 4, 6)


def par8(b):
    p = 1.0
    for i in HID:
        p *= b[i]
    return 1 if p > 0 else 0


print("PARITY n8k3 under label noise (train 2000, test 2000, 3 seeds)")
print(f"{'noise':>6} {'acc':>7} {'sub_found':>10} {'experts':>8} {'time':>7}")
for noise in (0.0, 0.05, 0.1, 0.2, 0.3):
    accs = []
    for seed in range(3):
        rng = random.Random(seed)
        Xtr = [bits(8, rng) for _ in range(2000)]
        ytr = [par8(x) for x in Xtr]
        if noise:
            ytr = [1 - y if rng.random() < noise else y for y in ytr]
        cn = CortexNeuron(8)
        t = time.time()
        for x, y in zip(Xtr, ytr):
            cn.step(x)
            cn.learn(y)
        dt = time.time() - t
        rng2 = random.Random(999 + seed)
        ok = 0
        for _ in range(2000):
            x = bits(8, rng2)
            ok += (cn.predict(x) == par8(x))
        found = any(e.kind == "prod" and set(e.idxs) == set(HID) for e in cn.experts)
        accs.append((ok / 2000, found, len(cn.experts), dt))
    a = sum(x[0] for x in accs) / 3
    f = sum(1 for x in accs if x[1])
    ex = sum(x[2] for x in accs) / 3
    tm = max(x[3] for x in accs)
    print(f"{noise:>6.2f} {a:>7.3f} {f:>10} {ex:>8.1f} {tm:>6.1f}s", flush=True)