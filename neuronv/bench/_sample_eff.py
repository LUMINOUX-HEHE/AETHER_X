import random
from cortex import CortexNeuron


def bits(n, r):
    return [1.0 if r.random() < 0.5 else -1.0 for _ in range(n)]


HID = (1, 4, 6)


def par8(b):
    p = 1.0
    for i in HID:
        p *= b[i]
    return 1 if p > 0 else 0


print("Sample efficiency on parity n8k3 (samples -> accuracy):")
for m in (16, 24, 32, 48, 64, 100, 200):
    rng = random.Random(m)
    Xtr = [bits(8, rng) for _ in range(m)]
    ytr = [par8(x) for x in Xtr]
    cn = CortexNeuron(8)
    for x, y in zip(Xtr, ytr):
        cn.step(x)
        cn.learn(y)
    rng2 = random.Random(999)
    ok = 0
    for _ in range(2000):
        x = bits(8, rng2)
        ok += (cn.predict(x) == par8(x))
    found = any(e.kind == "prod" and set(e.idxs) == set(HID) for e in cn.experts)
    print(f"  m={m:>4}: acc={ok/2000:.3f} subset_found={found} experts={len(cn.experts)}")