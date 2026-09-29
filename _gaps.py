import random, time
from cortex import CortexNeuron


def bits(n, r):
    return [1.0 if r.random() < 0.5 else -1.0 for _ in range(n)]


print("GAP A. SAMPLE EFFICIENCY on parity (samples to 95%)")
HID = (1, 4, 6)


def par8(b):
    p = 1.0
    for i in HID:
        p *= b[i]
    return 1 if p > 0 else 0


for m in (50, 100, 200, 300):
    rng = random.Random(m)
    Xtr = [bits(8, rng) for _ in range(m)]
    ytr = [par8(x) for x in Xtr]
    cn = CortexNeuron(8)
    for x, y in zip(Xtr, ytr):
        cn.step(x)
        cn.learn(y)
    rng2 = random.Random(999)
    ok = sum(cn.predict(x) == par8(x) for x in [bits(8, rng2) for _ in range(2000)])
    print(f"  m={m:>4}: acc={ok/2000:.3f}")

print()
print("GAP B. HIGH-DEGREE PARITY n=24 k=6")
rng = random.Random(0)
hid = tuple(sorted(rng.sample(range(24), 6)))


def par24(b):
    p = 1.0
    for i in hid:
        p *= b[i]
    return 1 if p > 0 else 0


cn = CortexNeuron(24)
t = time.time()
for _ in range(4000):
    x = bits(24, rng)
    cn.step(x)
    cn.learn(par24(x))
dt = time.time() - t
rng2 = random.Random(9)
ok = sum(cn.predict(x) == par24(x) for x in [bits(24, rng2) for _ in range(1000)])
print(f"  n=24 k=6: acc={ok/1000:.3f} t={dt:.1f}s experts={len(cn.experts)}")

print()
print("GAP C. SPEED as n grows, dense-linear task")


class Perceptron:
    def __init__(s, n, lr=0.1):
        s.n = n
        s.lr = lr
        s.w = [0.0] * n
        s.b = 0.0

    def z(s, x):
        return s.b + sum(w * xi for w, xi in zip(s.w, x))

    def predict(s, x):
        return 1 if s.z(x) >= 0 else 0

    def learn(s, x, y):
        o = 1.0 if s.z(x) >= 0 else -1.0
        d = (1.0 if y else -1.0) - o
        s.b += s.lr * d
        for i, xi in enumerate(x):
            s.w[i] += s.lr * d * xi


for n in (20, 50, 100):
    r = random.Random(1)
    w_true = [r.uniform(-1, 1) for _ in range(n)]

    def tgt(x, w_true=w_true):
        return 1 if sum(w * xi for w, xi in zip(w_true, x)) >= 0 else 0

    rng = random.Random(0)
    X = [bits(n, rng) for _ in range(3000)]
    y = [tgt(x) for x in X]
    cn = CortexNeuron(n)
    t = time.time()
    for x, yy in zip(X, y):
        cn.step(x)
        cn.learn(yy)
    ct = time.time() - t
    p = Perceptron(n)
    t = time.time()
    for _ in range(30):
        for x, yy in zip(X, y):
            p.learn(x, yy)
    pt = time.time() - t
    print(f"  n={n:>3}: CortexNeuron {ct:>6.2f}s  Perceptron {pt:>6.2f}s  ratio={ct/pt:>6.1f}x")