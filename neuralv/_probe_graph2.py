"""Focused diagnostic: is the wrapper hurt by FROZEN + UNDERTRAINED nodes?

Baseline: one CortexNeuron trained on the full stream -> ~94.4%.
If max_nodes=1 with the tiny node budget scores far below that, and more
node epochs/samples recovers it, the wrapper's failure is the node budget,
not the neuron.
"""
from __future__ import annotations
import random
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import graphnet
from graphnet import GraphNet
from cortex import CortexNeuron


def data(seed=0):
    d = load_breast_cancer()
    X, y = d.data.astype(float), d.target.astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), ytr, sc.transform(Xte), yte


Xtr, ytr, Xte, yte = data()

# ---- baseline: single continuously-trained neuron ----
for ep in (6, 10):
    rng = random.Random(0)
    order = list(range(len(Xtr)))
    n = CortexNeuron(Xtr.shape[1])
    for _ in range(ep):
        rng.shuffle(order)
        for i in order:
            n.step(Xtr[i]); n.learn(ytr[i])
    acc = np.mean([n.predict(x) == yy for x, yy in zip(Xte, yte)])
    print(f"single neuron (ep={ep:>2})                 : {acc:.4f}", flush=True)


def gn(max_nodes, node_epochs, fit_samples, n_epoch=6, seed=0):
    graphnet._NODE_EPOCHS = node_epochs
    graphnet._NODE_FIT_SAMPLES = fit_samples
    rng = random.Random(seed)
    order = list(range(len(Xtr)))
    net = GraphNet(Xtr.shape[1], max_nodes=max_nodes, seed=seed)
    for _ in range(n_epoch):
        rng.shuffle(order)
        for i in order:
            net.step(Xtr[i]); net.learn(ytr[i])
    acc = float(np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)]))
    return acc, len(net.nodes), net.stats()["macs_per_tick"]


for max_nodes, ne, fs in [(1, 1, 256), (1, 4, 512), (8, 1, 256), (8, 4, 512)]:
    acc, nodes, macs = gn(max_nodes, ne, fs)
    print(f"GraphNet max={max_nodes} ep={ne:>2} fit={fs:>4} : "
          f"{acc:.4f}  nodes={nodes} macs={macs:.1f}", flush=True)