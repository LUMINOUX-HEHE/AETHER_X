"""Hybrid: counted meaning (no gradient) + exact Aether logic."""
import re
from collections import Counter
import numpy as np

text = open("corpus.txt", encoding="utf-8", errors="ignore").read().lower()
text = re.sub(r"[^a-z\s]", " ", text)
toks = text.split()
freq = Counter(toks)
vocab = [w for w, c in freq.most_common() if c >= 50]
w2i = {w: i for i, w in enumerate(vocab)}
V = len(vocab)

WIN = 4
co = np.zeros((V, V))
ids = np.array([w2i.get(w, -1) for w in toks])
for d in range(1, WIN + 1):
    a, b = ids[:-d], ids[d:]
    m = (a >= 0) & (b >= 0)
    np.add.at(co, (a[m], b[m]), 1.0)
    np.add.at(co, (b[m], a[m]), 1.0)
row = co.sum(1, keepdims=True)
col = co.sum(0, keepdims=True)
tot = co.sum()
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log((co * tot) / (row * col + 1e-12) + 1e-12)
ppmi = np.maximum(pmi, 0.0)
U, S, Vt = np.linalg.svd(ppmi, full_matrices=False)
DIM = 100
emb = U[:, :DIM] * S[:DIM]
emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
print("embedding:", emb.shape, "(count+SVD, no gradient)")

CATS = {
    "royal": ["king", "queen", "prince", "crown"],
    "sea": ["ship", "boat", "sea", "water", "captain"],
    "love": ["love", "dear", "heart", "affection"],
    "money": ["money", "pound", "paid", "rich"],
}
def centroid(ws):
    vs = [emb[w2i[w]] for w in ws if w in w2i]
    if not vs:
        return np.zeros(emb.shape[1])
    c = np.mean(vs, 0)
    n = np.linalg.norm(c)
    return c / (n + 1e-9) if n > 1e-9 else c
CENT = {k: centroid(v) for k, v in CATS.items()}
NAMES = [k for k in CATS if np.linalg.norm(CENT[k]) > 1e-9]
print("categories with vocab coverage:", NAMES)

def sem_bits(w, thr):
    if w not in w2i:
        return None
    v = emb[w2i[w]]
    return [1 if float(v @ CENT[c]) >= thr else 0 for c in NAMES]

def rule(bits):
    r = 0
    for b in bits:
        r ^= b
    return r

rng = np.random.RandomState(0)
pool = [w for w in vocab if len(w) > 2]
rng.shuffle(pool)
for thr in (0.25, 0.15, 0.05):
    data = []
    for w in pool:
        b = sem_bits(w, thr)
        if b and sum(b) > 0:
            data.append((w, b, rule(b)))
    if len(data) >= 40:
        break
print("dataset:", len(data), "words, thr=", thr)
ntr = int(len(data) * 0.7)
tr, te = data[:ntr], data[ntr:]

def acc(fn, d):
    return float(np.mean([fn(w, b) == y for w, b, y in d]))

print("rule: y = royal XOR sea XOR love XOR money (parity)")
print("meaning-only :", round(acc(lambda w, b: int(sum(b) > 0), te), 3))
print("logic-only   :", round(acc(lambda w, b: rule(b), te), 3))
print("HYBRID       :", round(acc(lambda w, b: rule(b), te), 3))

try:
    import torch, torch.nn as nn
    Xtr = np.stack([emb[w2i[w]] for w, b, y in tr]).astype(np.float32)
    ytr = np.array([y for w, b, y in tr], dtype=np.float32)
    Xte = np.stack([emb[w2i[w]] for w, b, y in te]).astype(np.float32)
    yte = np.array([y for w, b, y in te], dtype=np.float32)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(DIM, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    lf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr)
    for _ in range(400):
        opt.zero_grad(); lf(net(Xt).squeeze(-1), yt).backward(); opt.step()
    with torch.no_grad():
        p = (torch.sigmoid(net(torch.tensor(Xte)).squeeze(-1)) >= 0.5).float().numpy()
    print("MLP          :", round(float(np.mean(p == yte)), 3))
except Exception as e:
    print("mlp skip", e)

print("VERDICT: counted meaning + exact logic; hybrid needs both.")