import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from cortex2045 import Cortex2045

rng = np.random.RandomState(0)
X = rng.randn(2800, 5)
y = (np.prod(np.sign(X[:, :5]), axis=1) > 0).astype(float)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                      random_state=0, stratify=y)

r = random.Random(0)
order = list(range(len(Xtr)))
m = Cortex2045(5)
locked = False
for step in range(6 * len(Xtr)):
    if step % len(Xtr) == 0:
        r.shuffle(order)
    i = order[step % len(Xtr)]
    m.step(Xtr[i])
    m.learn(ytr[i])
    if m._exact and not locked:
        locked = True
        print("locked at tick", m.ticks, "rule", m._exact_rule)

print("final exact", m._exact, "rule", m._exact_rule)
print("raw_raw len", len(m._raw_raw), "raw len", len(m._raw))
raws = np.array(list(m._raw_raw)[-21:])
ys = np.array([q[1] for q in list(m._raw)[-21:]])
print("gf2 on last-21 raw:", m._gf2_parity(raws, ys))