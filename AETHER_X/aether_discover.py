"""TIER-1 gap: DISCOVERY. Learn the rule from (bits,label); no rule given."""
import re
from collections import Counter
import numpy as np
from aether_c import AetherCNeuron

text = open("corpus.txt", encoding="utf-8", errors="ignore").read().lower()
text = re.sub(r"[^a-z\s]", " ", text)
toks = text.split()
freq = Counter(toks)
vocab = [w for w, c in freq.most_common() if c >= 50]
w2i = {w: i for i, w in enumerate(vocab)}
V = len(vocab)

co = np.zeros((V, V))
ids = np.array([w2i.get(w, -1) for w in toks])
for d in range(1, 5):
    a, b = ids[:-d], ids[d:]
    m = (a >= 0) & (b >= 0)
    np.add.at(co, (a[m], b[m]), 1.0)
    np.add.at(co, (b[m], a[m]), 1.0)
row, col, tot = co.sum(1, keepdims=True), co.sum(0, keepdims=True), co.sum()
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log((co * tot) / (row * col + 1e-12) + 1e-12)
U, S, _ = np.linalg.svd(np.maximum(pmi, 0), full_matrices=False)
E = U[:, :100] * S[:100]
E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
print("embedding:", E.shape)

CATS = {"royal": ["king", "queen", "prince", "crown"],
        "sea": ["ship", "boat", "sea", "water", "captain"],
        "love": ["love", "dear", "heart", "affection"]}
def centroid(ws):
    vs = [E[w2i[w]] for w in ws if w in w2i]
    if not vs:
        return np.zeros(E.shape[1])
    c = np.mean(vs, 0); n = np.linalg.norm(c)
    return c / (n + 1e-9) if n > 1e-9 else c
CENT = {k: centroid(v) for k, v in CATS.items()}
NAMES = [k for k in CATS if np.linalg.norm(CENT[k]) > 1e-9]
print("categories:", NAMES)

def sbits(w, thr=0.20):
    if w not in w2i:
        return None
    v = E[w2i[w]]
    return [1 if float(v @ CENT[c]) >= thr else 0 for c in NAMES]

rng = np.random.RandomState(0)
pool = [w for w in vocab if len(w) > 2]
rng.shuffle(pool)
X, y = [], []
HIDDEN = [0, 2]
for w in pool:
    b = sbits(w)
    if b and sum(b) > 0:
        lab = 0
        for i in HIDDEN:
            lab ^= b[i]
        X.append(b); y.append(lab)
X = np.array(X, np.uint8); y = np.array(y, np.uint8)
print("data:", len(y), "hidden rule =", NAMES[0], "XOR", NAMES[2])

ntr = int(len(y) * 0.7)
neuron = AetherCNeuron(len(NAMES), max_degree=2)
neuron.fit(X[:ntr], y[:ntr])
acc = float(np.mean(neuron.predict(X[ntr:]) == y[ntr:]))
rec = [tuple(NAMES[i] for i in nm) for nm in neuron.support]
print("DISCOVERED:", rec)
print("test acc:", round(acc, 3))
found = set(nm[0] for nm in neuron.support if len(nm) == 1)
print("true indices:", set(HIDDEN), " discovered:", found)
print("EXACT RULE FOUND:", found == set(HIDDEN))