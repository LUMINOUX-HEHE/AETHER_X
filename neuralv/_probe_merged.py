"""Does merged Cortex2045 (AND expert inside it) solve XOR-of-ANDs alone?"""
import random
import time
import numpy as np
from cortex2045 import Cortex2045

rng = np.random.RandomState(0)
X = rng.randn(3000, 12)
b = (X > 0).astype(int)
a = np.stack([b[:, 0] & b[:, 1], b[:, 2] & b[:, 3], b[:, 4] & b[:, 5]], 1)
y = (a[:, 0] ^ a[:, 1] ^ a[:, 2]).astype(float)
Xtr, ytr, Xte, yte = X[:2000], y[:2000], X[2000:], y[2000:]

net = Cortex2045(12)
r = random.Random(0)
order = list(range(len(Xtr)))
t0 = time.perf_counter()
for _ in range(3):
    r.shuffle(order)
    for i in order:
        net.step(Xtr[i])
        net.learn(ytr[i])
acc = np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)])
print(f"Cortex2045 (merged) XOR-of-ANDs: acc={acc:.3f}  "
      f"time={time.perf_counter()-t0:.2f}s")
print(f"  prod experts={len(net.experts)}  and experts={len(net.and_experts)}")
for e in net.and_experts:
    print(f"  AND expert gates={e.gates} w={e.w:+.3f} macs={e.macs}")