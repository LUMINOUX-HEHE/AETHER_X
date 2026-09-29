import random, time
from cortex import CortexNeuron


def bits(n, r):
    return [1.0 if r.random() < 0.5 else -1.0 for _ in range(n)]


print("A. DENSE-LINEAR n=20, 5 seeds")
for seed in range(5):
    r = random.Random(100 + seed)
    w_true = [r.uniform(-1, 1) for _ in range(20)]

    def target(x, w_true=w_true):
        return 1 if sum(w * xi for w, xi in zip(w_true, x)) >= 0 else 0

    rng = random.Random(seed)
    Xtr = [bits(20, rng) for _ in range(4000)]
    ytr = [target(x) for x in Xtr]
    cn = CortexNeuron(20)
    t = time.time()
    for x, y in zip(Xtr, ytr):
        cn.step(x)
        cn.learn(y)
    dt = time.time() - t
    rng2 = random.Random(999 + seed)
    ok = sum(cn.predict(x) == target(x) for x in [bits(20, rng2) for _ in range(2000)])
    print(f"  seed{seed}: acc={ok/2000:.3f} t={dt:.2f}s experts={len(cn.experts)}")

print()
print("B. PARITY n8k3, 3 seeds")
HID = (1, 4, 6)


def par8(b):
    p = 1.0
    for i in HID:
        p *= b[i]
    return 1 if p > 0 else 0


for seed in range(3):
    rng = random.Random(seed)
    Xtr = [bits(8, rng) for _ in range(4000)]
    ytr = [par8(x) for x in Xtr]
    cn = CortexNeuron(8)
    for x, y in zip(Xtr, ytr):
        cn.step(x)
        cn.learn(y)
    rng2 = random.Random(999 + seed)
    ok = sum(cn.predict(x) == par8(x) for x in [bits(8, rng2) for _ in range(2000)])
    print(f"  seed{seed}: acc={ok/2000:.3f} experts={len(cn.experts)}")

print()
print("C. LINEAR-TASK LABEL NOISE")
for noise in (0.0, 0.05, 0.15):
    r = random.Random(42)
    w_true = [r.uniform(-1, 1) for _ in range(20)]

    def target(x, w_true=w_true):
        return 1 if sum(w * xi for w, xi in zip(w_true, x)) >= 0 else 0

    rng = random.Random(0)
    Xtr = [bits(20, rng) for _ in range(4000)]
    ytr = [target(x) for x in Xtr]
    if noise:
        ytr = [1 - y if rng.random() < noise else y for y in ytr]
    cn = CortexNeuron(20)
    for x, y in zip(Xtr, ytr):
        cn.step(x)
        cn.learn(y)
    rng2 = random.Random(5)
    ok = 0
    for _ in range(2000):
        x = bits(20, rng2)
        ok += (cn.predict(x) == target(x))
    print(f"  label_noise={noise}: acc={ok/2000:.3f} experts={len(cn.experts)}")