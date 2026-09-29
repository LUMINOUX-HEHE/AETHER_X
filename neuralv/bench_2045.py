"""
bench_2045.py -- roadmap step 1: GraphNet on NON-BOOLEAN tasks.

NET2045.md step 1: "beat XGBoost/MLP on a non-boolean task at equal or lower
compute". The boolean suite is done (bench_net.py). This file is the honest
attempt at a task whose inputs are continuous, not truth-table bits.

Tasks
  breast_cancer  real, 30 continuous features, binary
  interaction    y = 1[x0*x1 > 0]           2d  (multiplicative, continuous)
  parity5        y = parity of sign(x0..x4) 5d  (product of 5 signs)
  radial         y = 1[||x||^2 > median]    2d  (quadratic)

Models
  GraphNet   the DAG of CortexNeurons (this repo)
  MLP        dense numpy MLP, 1 hidden layer (this repo, compute-counted)
  skMLP      sklearn MLPClassifier (accuracy reference)
  XGBoost    gradient-boosted trees (the strong baseline NET2045 names)

Reported
  accuracy   held-out
  MACs/tick  forward multiply-adds per sample. Counted from the folded graph
             for GraphNet, analytically for MLP; XGBoost/skMLP get a decision-
             node / dense-weight count so the comparison is not silent.
  infer      ms per forward pass over the test set (same machine, same run)
  train      wall-clock seconds to fit

Run:  python bench_2045.py
"""
from __future__ import annotations

import random
import time

import numpy as np

from graphnet import GraphNet
from cortex import CortexNeuron
from cortex2045 import Cortex2045
from mlp import MLP

try:
    from sklearn.neural_network import MLPClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    _SK = True
except Exception as _e:                                   # pragma: no cover
    _SK = False
    _SK_ERR = repr(_e)


# --------------------------------------------------------------------------
# tasks
# --------------------------------------------------------------------------
def _split(X, y, seed=0):
    return train_test_split(X, y, test_size=0.25, random_state=seed,
                            stratify=y)


def task_breast_cancer():
    d = load_breast_cancer()
    X, y = d.data.astype(float), d.target.astype(float)
    Xtr, Xte, ytr, yte = _split(X, y)
    sc = StandardScaler().fit(Xtr)
    return "breast", sc.transform(Xtr), ytr, sc.transform(Xte), yte


def _synth(name, n, fn, m=2000, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(m + 800, n)
    y = fn(X).astype(float)
    Xtr, Xte, ytr, yte = _split(X, y, seed)
    # Do NOT standardize synthetic sign tasks: the label is parity of
    # sign(raw x), and (x-mean)/std has a DIFFERENT sign whenever mean != 0,
    # so scaling changes the task (~9% of labels flip). Raw N(0,1) is already
    # unit scale, so scaling buys nothing and breaks the rule.
    return name, Xtr, ytr, Xte, yte


def _interaction(X):
    return (X[:, 0] * X[:, 1] > 0).astype(float)


def _parity5(X):
    return (np.prod(np.sign(X[:, :5]), axis=1) > 0).astype(float)


def _radial(X):
    r = (X[:, 0] ** 2 + X[:, 1] ** 2)
    return (r > np.median(r)).astype(float)


TASKS = [
    task_breast_cancer,
    lambda: _synth("interaction", 2, _interaction),
    lambda: _synth("parity5", 5, _parity5),
    lambda: _synth("radial", 2, _radial),
]


# --------------------------------------------------------------------------
# GraphNet
# --------------------------------------------------------------------------
def train_graphnet(Xtr, ytr, Xte, yte, max_nodes=8, epochs=10, seed=0):
    rng = random.Random(seed)
    order = list(range(len(Xtr)))
    net = GraphNet(Xtr.shape[1], max_nodes=max_nodes, seed=seed)
    t0 = time.perf_counter()
    for _ in range(epochs):
        rng.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = [net.predict(x) for x in Xte]
    infer_s = time.perf_counter() - t0
    acc = float(np.mean(np.asarray(pred) == yte))
    return acc, net.stats()["macs_per_tick"], infer_s, train_s, net.describe()


def train_neuron(cls, Xtr, ytr, Xte, yte, epochs=10, seed=0):
    """Train a single CortexNeuron / Cortex2045 -- no wrapper object."""
    rng = random.Random(seed)
    order = list(range(len(Xtr)))
    net = cls(Xtr.shape[1])
    t0 = time.perf_counter()
    for _ in range(epochs):
        rng.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = [net.predict(x) for x in Xte]
    infer_s = time.perf_counter() - t0
    acc = float(np.mean(np.asarray(pred) == yte))
    kids = len(getattr(net, "children", []))
    return acc, net.macs / max(1, net.ticks), infer_s, train_s, kids


# --------------------------------------------------------------------------
# MLP (ours)
# --------------------------------------------------------------------------
def train_mlp(Xtr, ytr, Xte, yte, hidden=32, epochs=10, lr=0.1, seed=0):
    rng = random.Random(seed)
    order = list(range(len(Xtr)))
    net = MLP(Xtr.shape[1], hidden=hidden, lr=lr, seed=seed)
    t0 = time.perf_counter()
    for _ in range(epochs):
        rng.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = [net.predict(x) for x in Xte]
    infer_s = time.perf_counter() - t0
    acc = float(np.mean(np.asarray(pred) == yte))
    return acc, net.stats()["macs_per_tick"], infer_s, train_s


# --------------------------------------------------------------------------
# sklearn references
# --------------------------------------------------------------------------
def train_sklearn(Xtr, ytr, Xte, yte):
    mlp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=400,
                        random_state=0).fit(Xtr, ytr)
    gb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)

    def _score(m):
        t0 = time.perf_counter()
        p = m.predict(Xte)
        dt = time.perf_counter() - t0
        return float(np.mean(p == yte)), dt

    return _score(mlp), _score(gb)


# --------------------------------------------------------------------------
def run():
    print("=" * 104)
    print("roadmap step 1 -- Cortex2045 vs baselines on NON-BOOLEAN tasks")
    print("=" * 104)
    hdr = (f"{'task':>12} | {'C2045':>6} {'MLP':>6} "
           f"{'skMLP':>6} {'GBDT':>6} | {'C mac':>6} {'M mac':>6} | "
           f"{'C inf':>6} {'M inf':>6} | {'Ckids':>5}")
    print(hdr)
    print("-" * len(hdr))

    for make in TASKS:
        name, Xtr, ytr, Xte, yte = make()
        ca, cmac, cin, ctr, ckids = train_neuron(Cortex2045, Xtr, ytr,
                                                 Xte, yte, epochs=6)
        ma, mmac, min_, mtr = train_mlp(Xtr, ytr, Xte, yte, epochs=6)
        (sma, sin), (gba, gin2) = train_sklearn(Xtr, ytr, Xte, yte)
        print(f"{name:>12} | {ca:>6.1%} {ma:>6.1%} "
              f"{sma:>6.1%} {gba:>6.1%} | "
              f"{cmac:>6.1f} {mmac:>6.1f} | "
              f"{cin*1e3:>6.2f} {min_*1e3:>6.2f} | {ckids:>5}")

    print("-" * len(hdr))
    print("C2045=Cortex2045 (one object)  MLP=ours hidden32  "
          "skMLP=sklearn  GBDT=HistGradientBoosting")
    print("mac = forward multiply-adds per sample; inf = ms over the test set; "
          "Ckids = neurons it grew")


if __name__ == "__main__":
    if not _SK:
        raise SystemExit(f"sklearn needed for references: {_SK_ERR}")
    run()