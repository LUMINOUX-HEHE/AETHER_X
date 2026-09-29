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

r = random.Random(0)
Xtr = [bits(8, r) for _ in range(4000)]
ytr = [par8(x) for x in Xtr]
cn = CortexNeuron(8)
t = time.time()
for x, y in zip(Xtr, ytr):
    cn.step(x); cn.learn(y)
ct = time.time() - t
rng = random.Random(999)
ok = 0
for _ in range(3000):
    x = bits(8, rng)
    ok += (cn.predict(x) == par8(x))
print(f"PARITY n8k3: acc={ok/3000:.3f} t={ct:.2f}s experts={len(cn.experts)}")
print("   ", cn.describe())

r = random.Random(42)
w_true = [r.uniform(-1, 1) for _ in range(20)]
def target(x):
    return 1 if sum(w * xi for w, xi in zip(w_true, x)) >= 0 else 0
rng = random.Random(0)
Xtr = [bits(20, rng) for _ in range(4000)]
ytr = [target(x) for x in Xtr]
cn = CortexNeuron(20)
t = time.time()
for x, y in zip(Xtr, ytr):
    cn.step(x); cn.learn(y)
ct = time.time() - t
rng2 = random.Random(5)
ok = 0
for _ in range(2000):
    x = bits(20, rng2)
    ok += (cn.predict(x) == target(x))
print(f"DENSE LINEAR n=20: acc={ok/2000:.3f} t={ct:.2f}s experts={len(cn.experts)}")
print("   ", cn.describe())
