"""Quick probe: can GraphNet learn a continuous non-boolean task at all?"""
from __future__ import annotations
import random
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from graphnet import GraphNet

d = load_breast_cancer()
X, y = d.data, d.target.astype(float)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

rng = random.Random(0)
order = list(range(len(Xtr)))
rng.shuffle(order)
net = GraphNet(X.shape[1], max_nodes=8, seed=0)
for epoch in range(8):
    for i in order:
        net.step(Xtr[i])
        net.learn(ytr[i])
    acc = np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)])
    print(f"epoch {epoch}: test_acc={acc:.4f} nodes={len(net.nodes)} macs/tick={net.stats()['macs_per_tick']:.1f}")