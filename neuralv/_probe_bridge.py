"""Bridge test: 2045 discovers supports -> RuleLayer refines -> load back."""
import random
import numpy as np
from cortex2045 import Cortex2045

rng = np.random.RandomState(0)
n, k = 6, 3
X = rng.randn(4000, n)
sub = rng.choice(n, k, replace=False)
y = (np.prod(np.sign(X[:, sub]), axis=1) > 0).astype(float)
Xtr, ytr, Xte, yte = X[:3000], y[:3000], X[3000:], y[3000:]

net = Cortex2045(n)
r = random.Random(0)
order = list(range(len(Xtr)))
for _ in range(8):
    r.shuffle(order)
    for i in order:
        net.step(Xtr[i])
        net.learn(ytr[i])

acc0 = np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)])
print(f"2045 discovered supports : {net._rule_supports()}  test={acc0:.3f}")

rl = net.fit_rule_layer(Xtr, ytr, steps=500)
print(f"RuleLayer formula        : {rl.formula()}")
print(f"RuleLayer macs/sample    : {rl.macs()}")

net.load_rule_layer(rl)
acc1 = np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)])
print(f"after coeffs loaded back : test={acc1:.3f}")