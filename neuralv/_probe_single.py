"""Single CortexNeuron vs GraphNet on the same non-boolean tasks."""
from __future__ import annotations
import random
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from cortex import CortexNeuron
from graphnet import GraphNet

def data():
    d = load_breast_cancer()
    X, y = d.data.astype(float), d.target.astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), ytr, sc.transform(Xte), yte

Xtr, ytr, Xte, yte = data()

# single neuron
rng = random.Random(0); order = list(range(len(Xtr)))
n = CortexNeuron(Xtr.shape[1])
for _ in range(10):
    rng.shuffle(order)
    for i in order:
        n.step(Xtr[i]); n.learn(ytr[i])
acc = np.mean([n.predict(x) == yy for x, yy in zip(Xte, yte)])
print(f"single CortexNeuron : test_acc={acc:.4f} experts={len(n.experts)} "
      f"degree={n.degree} macs/tick={n.stats().get('macs_per_tick', n.macs/max(1,n.ticks)):.1f}")

# graph net
rng = random.Random(0); order = list(range(len(Xtr)))
g = GraphNet(Xtr.shape[1], max_nodes=8, seed=0)
for _ in range(10):
    rng.shuffle(order)
    for i in order:
        g.step(Xtr[i]); g.learn(ytr[i])
acc = np.mean([g.predict(x) == yy for x, yy in zip(Xte, yte)])
print(f"GraphNet            : test_acc={acc:.4f} nodes={len(g.nodes)} "
      f"macs/tick={g.stats()['macs_per_tick']:.1f}")