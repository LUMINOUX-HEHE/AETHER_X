"""FAST decision run: mixed parity+smooth, n=24, small, one seed."""
import random, time
import numpy as np
import torch, torch.nn as nn
from cortex2045 import Cortex2045
from rule_layer import RuleLayer
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

torch.set_num_threads(2)
SEED = 0


def make(m=1200, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, 24)
    par = (np.prod(np.sign(X[:, 0:4]), 1) > 0).astype(int)
    s = np.tanh(1.2*X[:,4] + 0.8*X[:,5] - X[:,6] + 0.5*np.sin(3*X[:,7]))
    y = (par ^ (s > 0).astype(int)).astype(float)
    return X[:900], y[:900], X[900:], y[900:]


def acc(p, y):
    return float(np.mean((np.asarray(p) >= 0.5).astype(float) == y))


Xtr, ytr, Xte, yte = make()

# --- Cortex2045 ---
net = Cortex2045(24)
r = random.Random(SEED)
order = list(range(len(Xtr)))
t0 = time.perf_counter()
for _ in range(5):
    r.shuffle(order)
    for i in order:
        net.step(Xtr[i]); net.learn(ytr[i])
a1 = acc([net.predict(x) for x in Xte], yte)
sups = net._rule_supports()
print(f"Cortex2045     acc={a1:.3f}  macs={net.macs/max(1,net.ticks):.1f}  "
      f"search={time.perf_counter()-t0:.2f}s  sup={sups}", flush=True)

# --- MLP ---
t0 = time.perf_counter()
mlp = MLPClassifier((64,64), max_iter=500, random_state=SEED).fit(Xtr, ytr)
a2 = acc(mlp.predict(Xte), yte)
print(f"MLP tuned      acc={a2:.3f}  train={time.perf_counter()-t0:.2f}s", flush=True)

# --- MLP + RuleLayer ---
if not sups:
    sups = [tuple(range(4))]
class MR(nn.Module):
    def __init__(s):
        super().__init__()
        s.rules = RuleLayer(24, sups, sign_basis=True)
        with torch.no_grad(): s.rules.coeffs.fill_(3.0)
        s.mlp = nn.Sequential(nn.Linear(24,64), nn.ReLU(),
                              nn.Linear(64,64), nn.ReLU(), nn.Linear(64,1))
    def forward(s, x): return s.rules(x) + s.mlp(x).squeeze(-1)
torch.manual_seed(SEED)
net2 = MR()
Xt = torch.tensor(Xtr, dtype=torch.float32)
yt = torch.tensor(ytr, dtype=torch.float32)
Xe = torch.tensor(Xte, dtype=torch.float32)
opt = torch.optim.Adam(net2.parameters(), lr=1e-2)
lf = nn.BCEWithLogitsLoss()
t0 = time.perf_counter()
for _ in range(200):
    opt.zero_grad(); lf(net2(Xt), yt).backward(); opt.step()
with torch.no_grad():
    a3 = acc((torch.sigmoid(net2(Xe)) >= 0.5).float().numpy(), yte)
print(f"MLP+RuleLayer  acc={a3:.3f}  train={time.perf_counter()-t0:.2f}s", flush=True)

# --- GBDT ---
t0 = time.perf_counter()
gb = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr)
a4 = acc(gb.predict(Xte), yte)
print(f"GBDT           acc={a4:.3f}  train={time.perf_counter()-t0:.2f}s", flush=True)

best = max([("Cortex2045",a1),("MLP",a2),("MLP+Rule",a3),("GBDT",a4)],
           key=lambda t: t[1])
print(f"WINNER: {best[0]} ({best[1]:.3f})")

