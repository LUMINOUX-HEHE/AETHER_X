"""(a) Under label noise 0.1 / 0.2, does 2045 recover the TRUE support?

Bayes ceiling = 1 - noise (the true rule is still the majority predictor,
since noise < 0.5). If 2045's accuracy is at the ceiling, the support is
effectively right even when the printed subset differs.

parity5 true support : {0,1,2,3,4} as one 5-way product
radial true support  : {(0,0), (1,1)} i.e. x0^2, x1^2
"""
import random
import numpy as np
from cortex2045 import Cortex2045

SEEDS = [0, 1, 2]


def parity_data(n, k, noise, seed, m=1500):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, n)
    sub = tuple(sorted(rng.choice(n, k, replace=False).tolist()))
    y = (np.prod(np.sign(X[:, list(sub)]), axis=1) > 0).astype(float)
    if noise:
        f = rng.rand(m) < noise
        y[f] = 1 - y[f]
    return X[:1100], y[:1100], X[1100:], y[1100:], sub


def radial_data(noise, seed, m=1500):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, 2)
    r = X[:, 0] ** 2 + X[:, 1] ** 2
    y = (r > np.median(r)).astype(float)
    if noise:
        f = rng.rand(m) < noise
        y[f] = 1 - y[f]
    return X[:1100], y[:1100], X[1100:], y[1100:], ((0, 0), (1, 1))


def train(X, y, seed):
    net = Cortex2045(X.shape[1])
    r = random.Random(seed)
    order = list(range(len(X)))
    for _ in range(6):
        r.shuffle(order)
        for i in order:
            net.step(X[i])
            net.learn(y[i])
    return net


def acc(net, X, y):
    return float(np.mean([net.predict(x) == yy for x, yy in zip(X, y)]))


print("=" * 88)
print("(a) support recovery under label noise  (Cortex2045 alone)")
print("=" * 88)
print(f"{'task':>9} {'noise':>5} {'bayes':>6} | {'recovered support':>32} "
      f"{'ok':>4} {'acc':>6}")
print("-" * 88)

for noise in (0.0, 0.1, 0.2):
    for seed in SEEDS:
        Xtr, ytr, Xte, yte, sub = parity_data(5, 5, noise, seed)
        net = train(Xtr, ytr, seed)
        sup = net._rule_supports()
        got = sup[0] if sup else None
        ok = (set(got) == set(sub)) if got else False
        print(f"{'parity5':>9} {noise:>5.1f} {1-noise:>6.2f} | "
              f"{str(got):>32} {str(ok):>4} {acc(net, Xte, yte):>6.3f}")

for noise in (0.0, 0.1, 0.2):
    for seed in SEEDS:
        Xtr, ytr, Xte, yte, true_sup = radial_data(noise, seed)
        net = train(Xtr, ytr, seed)
        sup = tuple(net._rule_supports())
        ok = set(sup) == set(true_sup)
        print(f"{'radial':>9} {noise:>5.1f} {1-noise:>6.2f} | "
              f"{str(sup):>32} {str(ok):>4} {acc(net, Xte, yte):>6.3f}")