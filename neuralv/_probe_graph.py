"""Diagnose GraphNet's underperformance: sweep epochs and max_nodes.

Hypothesis: each node is trained on a HARD (r>0) target for very few epochs,
so added nodes are weak/redundant and the wrapper nets a loss vs one neuron.
"""
from __future__ import annotations
import random
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import graphnet
from graphnet import GraphNet


def data(seed=0):
    d = load_breast_cancer()
    X, y = d.data.astype(float), d.target.astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), ytr, sc.transform(Xte), yte


def run(max_nodes, epochs, round_every, seed=0, n_epoch=10):
    graphnet._NODE_EPOCHS = epochs
    graphnet._ROUND_EVERY = round_every
    Xtr, ytr, Xte, yte = data()
    rng = random.Random(seed)
    order = list(range(len(Xtr)))
    net = GraphNet(Xtr.shape[1], max_nodes=max_nodes, seed=seed)
    for _ in range(n_epoch):
        rng.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    acc = float(np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)]))
    return acc, len(net.nodes), net.stats()["macs_per_tick"]


print(f"{'max_nodes':>9} {'ep':>3} {'round':>5} | {'acc':>7} {'nodes':>5} {'macs':>7}")
print("-" * 48)
for max_nodes in (1, 2, 4, 8):
    for epochs in (1, 4, 16):
        for round_every in (32, 128):
            acc, nodes, macs = run(max_nodes, epochs, round_every)
            print(f"{max_nodes:>9} {epochs:>3} {round_every:>5} | "
                  f"{acc:>7.4f} {nodes:>5} {macs:>7.1f}")