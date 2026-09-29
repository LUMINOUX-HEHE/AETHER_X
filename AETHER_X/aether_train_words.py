"""TRAIN on real English (char n-gram, exact counts), then test generation."""
import random, string, numpy as np
random.seed(0)
np.random.seed(0)

W = [w.strip().lower() for w in open("words_alpha.txt")]
W = [w for w in W if 2 <= len(w) <= 10 and w.isalpha()]
random.shuffle(W)
real = set(W)
train, test = W[:40000], W[40000:42000]
print("train", len(train), "test", len(test))

A = string.ascii_lowercase
K = 3
PAD = "^" * (K - 1)          # always K-1 chars of context
trans = {}
for w in train:
    s = PAD + w + "$"
    for i in range(len(s) - K + 1):
        ctx, c = s[i:i + K - 1], s[i + K - 1]
        d = trans.setdefault(ctx, {})
        d[c] = d.get(c, 0) + 1

print("contexts:", len(trans))

def nextc(ctx, temp=0.8):
    d = trans.get(ctx)
    if not d:
        return None
    cs = list(d)
    p = np.array([d[c] for c in cs], float) ** (1 / temp)
    p /= p.sum()
    return str(np.random.choice(cs, p=p))

def gen(maxlen=10):
    ctx, w = PAD, ""
    for _ in range(maxlen):
        c = nextc(ctx[-K + 1:])
        if c is None or c == "$":
            break
        w += c
        ctx += c
    return w

# TEST 1: next-char accuracy on held-out REAL words
ok = tot = 0
for w in test[:2000]:
    s = PAD + w + "$"
    for i in range(len(s) - K + 1):
        ctx, c = s[i:i + K - 1], s[i + K - 1]
        d = trans.get(ctx)
        if d:
            tot += 1
            ok += (max(d, key=d.get) == c)
print(f"next-char acc (held-out words): {ok/max(1,tot):.3f}")

# TEST 2: generation realism
g = [gen() for _ in range(5000)]
print(f"generated REAL-word rate      : {sum(x in real for x in g)/len(g):.3f}")
print("samples:", [x for x in g[:15] if x][:12])

r = ["".join(random.choice(A) for _ in range(random.randint(2, 10)))
     for _ in range(5000)]
print(f"random-letter REAL rate       : {sum(x in real for x in r)/len(r):.3f}")