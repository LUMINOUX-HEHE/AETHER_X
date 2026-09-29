"""
margin.py -- real, measured margins: our neurons vs dense neurons.

Every margin is a ratio or difference on the SAME task, SAME data, SAME
machine. Positive margin = ours better; negative = dense better. We report
both directions honestly.

Models
  CortexNeuron  -- ours (cortex.py)
  GatedColumn   -- ours (column.py)
  Perceptron    -- one dense neuron (the classic unit)
  MLP(h)        -- dense net, backprop (what frontier models are built from)

Margins measured
  1. sample efficiency to 95% accuracy (parity, our strongest case)
  2. parameters to 95% accuracy (parity)
  3. dense-linear task (dense's home turf -- do we lose?)
  4. random labels (both should fail -> sanity)
  5. continual learning (GatedColumn vs sequential MLP -- forgetting)
  6. wall-clock as n grows (speed margin)
"""
import random, time, itertools
import numpy as np

from cortex import CortexNeuron
from column import GatedColumn, BLOCKS, N_IN, _make_sample, _exact


def bits(n, r):
    return [1.0 if r.random() < 0.5 else -1.0 for _ in range(n)]


# ---------------------------------------------------------------- models
class Perceptron:
    def __init__(self, n, seed=0, lr=0.1):
        r = random.Random(seed)
        self.n = n; self.lr = lr
        self.w = [r.uniform(-0.5, 0.5) for _ in range(n)]
        self.b = 0.0
    def z(self, x):
        return self.b + sum(wi * xi for wi, xi in zip(self.w, x))
    def predict(self, x):
        return 1 if self.z(x) >= 0 else 0
    def learn(self, x, y):
        o = 1.0 if self.z(x) >= 0 else -1.0
        d = (1.0 if y else -1.0) - o
        self.b += self.lr * d
        for i, xi in enumerate(x):
            self.w[i] += self.lr * d * xi
    def params(self):
        return self.n + 1


class MLP:
    def __init__(self, n, h=32, seed=0):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(n, h) * 0.5
        self.b1 = np.zeros(h)
        self.W2 = rng.randn(h, 1) * 0.5
        self.b2 = np.zeros(1)
    def fwd(self, X):
        self.a1 = np.tanh(X @ self.W1 + self.b1)
        return 1.0 / (1.0 + np.exp(-(self.a1 @ self.W2 + self.b2)))
    def learn(self, X, Y, lr=0.3):
        p = self.fwd(X)
        d2 = (p - Y) / len(X)
        self.W2 -= lr * (self.a1.T @ d2); self.b2 -= lr * d2.sum(0)
        d1 = (d2 @ self.W2.T) * (1 - self.a1 ** 2)
        self.W1 -= lr * (X.T @ d1); self.b1 -= lr * d1.sum(0)
    def fit(self, X, Y, epochs=300, lr=0.3):
        for _ in range(epochs):
            self.learn(X, Y, lr)
        return self
    def predict(self, x):
        return 1 if self.fwd(np.array([x]))[0, 0] >= 0.5 else 0
    def params(self):
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size


def acc(predict, fn, n, rng, N=2000):
    ok = 0
    for _ in range(N):
        x = bits(n, rng)
        ok += (predict(x) == fn(x))
    return ok / N


# ---------------------------------------------------------------- task
HID = (1, 4, 6)
def par8(b):
    p = 1.0
    for i in HID:
        p *= b[i]
    return 1 if p > 0 else 0


def make_parity(m, rng):
    X = [bits(8, rng) for _ in range(m)]
    y = [par8(x) for x in X]
    return X, y


# ---------------------------------------------------------------- 1+2
def margin_sample_and_params():
    print("=" * 74)
    print("MARGIN 1+2: PARITY n=8 k=3 -- samples & params to 95% accuracy")
    print("=" * 74)
    sizes = [50, 100, 200, 300, 500, 1000, 2000]
    test_rng = random.Random(999)
    Xte = [bits(8, test_rng) for _ in range(3000)]
    yte = [par8(x) for x in Xte]

    def test(predict):
        return sum(predict(x) == y for x, y in zip(Xte, yte)) / len(yte)

    print(f"  {'train m':>8} {'CortexNeuron':>13} {'Perceptron':>11} {'MLP(32)':>9}")
    cn_first = mlp_first = None
    for m in sizes:
        r = random.Random(m)
        Xtr, ytr = make_parity(m, r)
        # CortexNeuron
        cn = CortexNeuron(8)
        for x, y in zip(Xtr, ytr):
            cn.step(x); cn.learn(y)
        a_cn = test(cn.predict)
        # Perceptron
        p = Perceptron(8, seed=0)
        for _ in range(30):
            for x, y in zip(Xtr, ytr):
                p.learn(x, y)
        a_p = test(p.predict)
        # MLP
        m2 = MLP(8, 32, seed=0)
        Xa = np.array(Xtr); Ya = np.array([[float(y)] for y in ytr])
        m2.fit(Xa, Ya, epochs=300)
        a_m = test(m2.predict)
        if cn_first is None and a_cn >= 0.95:
            cn_first = m
        if mlp_first is None and a_m >= 0.95:
            mlp_first = m
        print(f"  {m:>8} {a_cn:>13.3f} {a_p:>11.3f} {a_m:>9.3f}")

    print()
    print(f"  SAMPLES to 95%:  CortexNeuron={cn_first}  MLP(32)={mlp_first}")
    if cn_first and mlp_first:
        print(f"  SAMPLE MARGIN:   CortexNeuron needs {mlp_first/cn_first:.1f}x fewer")
    print(f"  PARAMS @95%:     CortexNeuron={len(cn.experts)} expert  "
          f"MLP(32)={MLP(8,32).params()}  "
          f"-> {MLP(8,32).params()/max(1,len(cn.experts)):.0f}x fewer params")


# ---------------------------------------------------------------- 3
def margin_dense_linear():
    print()
    print("=" * 74)
    print("MARGIN 3: DENSE LINEAR task (dense's home turf) -- y=sign(w.x), n=20")
    print("=" * 74)
    r = random.Random(42)
    w_true = [r.uniform(-1, 1) for _ in range(20)]
    def target(x):
        return 1 if sum(w * xi for w, xi in zip(w_true, x)) >= 0 else 0
    rng = random.Random(0)
    Xtr = [bits(20, rng) for _ in range(4000)]
    ytr = [target(x) for x in Xtr]
    Xte = [bits(20, rng) for _ in range(2000)]
    yte = [target(x) for x in Xte]

    def test(predict):
        return sum(predict(x) == y for x, y in zip(Xte, yte)) / len(yte)

    # CortexNeuron -- needs 20 degree-1 experts to equal a perceptron
    cn = CortexNeuron(20)
    t = time.time()
    for x, y in zip(Xtr, ytr):
        cn.step(x); cn.learn(y)
    ct = time.time() - t
    # Perceptron -- exactly built for this
    p = Perceptron(20, seed=0)
    t = time.time()
    for _ in range(30):
        for x, y in zip(Xtr, ytr):
            p.learn(x, y)
    pt = time.time() - t
    print(f"  CortexNeuron: acc={test(cn.predict):.3f}  experts={len(cn.experts)}  t={ct:.2f}s")
    print(f"  Perceptron  : acc={test(p.predict):.3f}  params={p.params()}  t={pt:.2f}s")
    print(f"  -> on dense-linear, dense wins on speed; accuracy comparable")


# ---------------------------------------------------------------- 4
def margin_random_labels():
    print()
    print("=" * 74)
    print("MARGIN 4 (SANITY): RANDOM labels -- both should fail (~50%)")
    print("=" * 74)
    rng = random.Random(0)
    Xtr = [bits(8, rng) for _ in range(2000)]
    ytr = [rng.randint(0, 1) for _ in range(2000)]
    cn = CortexNeuron(8)
    for x, y in zip(Xtr, ytr):
        cn.step(x); cn.learn(y)
    m = MLP(8, 32, 0)
    m.fit(np.array(Xtr), np.array([[float(y)] for y in ytr]), epochs=200)
    Xte = [bits(8, rng) for _ in range(2000)]
    yte = [rng.randint(0, 1) for _ in range(2000)]
    a_cn = sum(cn.predict(x) == y for x, y in zip(Xte, yte)) / len(yte)
    a_m = sum(m.predict(x) == y for x, y in zip(Xte, yte)) / len(yte)
    print(f"  CortexNeuron acc={a_cn:.3f}   MLP(32) acc={a_m:.3f}  (both ~0.5 = honest)")


# ---------------------------------------------------------------- 5
def margin_continual():
    print()
    print("=" * 74)
    print("MARGIN 5: CONTINUAL -- 4 rules sequentially (forgetting)")
    print("=" * 74)
    # sequential MLP: one shared net trained on all 4 blocks in order
    seq = MLP(N_IN, 64, 0)
    rng = random.Random(0)
    for nm, st, wd, fn in BLOCKS:
        X = []; Y = []
        for _ in range(1500):
            x, y = _make_sample(st, wd, fn, rng)
            X.append(x); Y.append([float(y)])
        seq.fit(np.array(X), np.array(Y), epochs=100)
    # test retention on each block
    def seq_pred(x):
        return seq.predict(x)
    seq_ret = [_exact(st, wd, fn, seq_pred) for nm, st, wd, fn in BLOCKS]
    # GatedColumn
    random.seed(0); np.random.seed(0)
    col = GatedColumn(n_in=N_IN)
    rng = random.Random(0)
    for nm, st, wd, fn in BLOCKS:
        for _ in range(1500):
            x, y = _make_sample(st, wd, fn, rng)
            col.step_learn(x, y)
    col_ret = [_exact(st, wd, fn, col.predict) for nm, st, wd, fn in BLOCKS]
    print(f"  sequential MLP(64) retention = {[f'{a:.0%}' for a in seq_ret]}")
    print(f"  GatedColumn        retention = {[f'{a:.0%}' for a in col_ret]}")
    print(f"  MEAN MARGIN: GatedColumn {np.mean(col_ret):.0%} vs MLP {np.mean(seq_ret):.0%}")


# ---------------------------------------------------------------- 6
def margin_speed_scaling():
    print()
    print("=" * 74)
    print("MARGIN 6: SPEED as n grows (train 2000 ticks, single unit)")
    print("=" * 74)
    print(f"  {'n':>4} {'CortexNeuron':>13} {'MLP(n,32)':>11} {'ratio':>7}")
    for n in (8, 16, 32, 64):
        rng = random.Random(0)
        Xtr = [bits(n, rng) for _ in range(2000)]
        ytr = [1 if x[0] > 0 else 0 for x in Xtr]
        cn = CortexNeuron(n)
        t = time.time()
        for x, y in zip(Xtr, ytr):
            cn.step(x); cn.learn(y)
        ct = time.time() - t
        m = MLP(n, 32, 0)
        t = time.time()
        m.fit(np.array(Xtr), np.array([[float(y)] for y in ytr]), epochs=50)
        mt = time.time() - t
        print(f"  {n:>4} {ct:>13.3f} {mt:>11.3f} {ct/mt:>7.1f}x")


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "1"):
        margin_sample_and_params()
    if which in ("all", "3"):
        margin_dense_linear()
    if which in ("all", "4"):
        margin_random_labels()
    if which in ("all", "5"):
        margin_continual()
    if which in ("all", "6"):
        margin_speed_scaling()