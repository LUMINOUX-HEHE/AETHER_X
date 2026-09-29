"""Regression: merged Cortex2045 must still solve parity5 (AND expert dormant)."""
import random
import numpy as np
from cortex2045 import Cortex2045

rng = np.random.RandomState(0)
X = rng.randn(2800, 5)
y = (np.prod(np.sign(X), 1) > 0).astype(float)
Xtr, ytr, Xte, yte = X[:2000], y[:2000], X[2000:], y[2000:]
n = Cortex2045(5)
r = random.Random(0)
o = list(range(len(Xtr)))
for _ in range(8):
    r.shuffle(o)
    for i in o:
        n.step(Xtr[i])
        n.learn(ytr[i])
acc = float(np.mean([n.predict(x) == yy for x, yy in zip(Xte, yte)]))
print(f"parity5 after merge: acc={acc:.3f}  "
      f"prod={len(n.experts)} and={len(n.and_experts)} exact={n._exact}")