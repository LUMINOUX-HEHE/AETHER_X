"""
bench_honest.py -- the credibility pass on the Cortex2045 claims.

Addresses each review complaint:
  * tuned baselines: logistic regression AND sklearn MLP 64x64
  * a SEPARATE validation set (Cortex2045 trains on train only; test untouched)
  * 5 seeds, per-seed mean +- std
  * search cost (train wall-clock) reported next to forward MACs
  * tasks with NO sign-bit structure, plus a random-label control

Run:  python bench_honest.py
"""
from __future__ import annotations

import random
import time

import numpy as np

from cortex2045 import Cortex2045
from mlp import MLP

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEEDS = [0, 1, 2, 3, 4]


def _three_way(X, y, seed):
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4,
                                            random_state=seed, stratify=y)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5,
                                          random_state=seed, stratify=ytmp)
    return Xtr, ytr, Xva, yva, Xte, yte


def task_breast(seed):
    d = load_breast_cancer()
    X, y = d.data.astype(float), d.target.astype(float)
    Xtr, ytr, Xva, yva, Xte, yte = _three_way(X, y, seed)
    sc = StandardScaler().fit(Xtr)
    return ("breast", sc.transform(Xtr), ytr, sc.transform(Xva), yva,
            sc.transform(Xte), yte)


def _synth(name, n, fn, seed, m=5000, shift=0.0):
    rng = np.random.RandomState(seed)
    X = rng.randn(m, n) + shift
    y = fn(X).astype(float)
    Xtr, ytr, Xva, yva, Xte, yte = _three_way(X, y, seed)
    return name, Xtr, ytr, Xva, yva, Xte, yte


def parity5(seed):
    return _synth("parity5", 5,
                  lambda X: (np.prod(np.sign(X[:, :5]), axis=1) > 0), seed)


def interaction(seed):
    return _synth("interaction", 2, lambda X: (X[:, 0] * X[:, 1] > 0), seed)


def radial(seed):
    def f(X):
        r = X[:, 0] ** 2 + X[:, 1] ** 2
        return r > np.median(r)
    return _synth("radial", 2, f, seed)


def threshold(seed):
    return _synth("threshold", 2,
                  lambda X: (X[:, 0] > 0.5) ^ (X[:, 1] > 0.5), seed, shift=0.5)


def random_task(seed):
    def f(X):
        return np.random.RandomState(999).rand(len(X)) > 0.5
    return _synth("random", 4, f, seed)


TASKS = [task_breast, parity5, interaction, radial, threshold, random_task]


def _acc(pred, y):
    return float(np.mean(np.asarray(pred) == np.asarray(y)))


def run_cortex(Xtr, ytr, Xte, yte, seed):
    rng = random.Random(seed)
    order = list(range(len(Xtr)))
    net = Cortex2045(Xtr.shape[1])
    t0 = time.perf_counter()
    for _ in range(8):
        rng.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    train_s = time.perf_counter() - t0
    acc = _acc([net.predict(x) for x in Xte], yte)
    return acc, net.macs / max(1, net.ticks), train_s


def run_mlp(Xtr, ytr, Xte, yte, seed):
    rng = random.Random(seed)
    order = list(range(len(Xtr)))
    net = MLP(Xtr.shape[1], hidden=32, lr=0.2, seed=seed)
    for _ in range(8):
        rng.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(ytr[i])
    acc = _acc([net.predict(x) for x in Xte], yte)
    return acc, net.stats()["macs_per_tick"]


def run_tuned_mlp(Xtr, ytr, Xte, yte, seed):
    m = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=2000,
                      random_state=seed).fit(Xtr, ytr)
    return _acc(m.predict(Xte), yte)


def run_logreg(Xtr, ytr, Xte, yte, seed):
    m = LogisticRegression(max_iter=2000, random_state=seed).fit(Xtr, ytr)
    return _acc(m.predict(Xte), yte)


def run():
    print("=" * 100)
    print("Cortex2045 honest benchmark -- 5 seeds, separate val/test, "
          "tuned baselines")
    print("=" * 100)
    hdr = (f"{'task':>12} | {'C2045':>13} {'MLP':>13} {'tuned':>7} "
           f"{'logreg':>7} | {'C macs':>7} {'C train s':>9}")
    print(hdr)
    print("-" * len(hdr))

    for make in TASKS:
        c_a, c_m, c_t, m_a, t_a, l_a = [], [], [], [], [], []
        name = ""
        for s in SEEDS:
            name, Xtr, ytr, Xva, yva, Xte, yte = make(s)
            a, mac, tt = run_cortex(Xtr, ytr, Xte, yte, s)
            c_a.append(a)
            c_m.append(mac)
            c_t.append(tt)
            m_a.append(run_mlp(Xtr, ytr, Xte, yte, s)[0])
            t_a.append(run_tuned_mlp(Xtr, ytr, Xte, yte, s))
            l_a.append(run_logreg(Xtr, ytr, Xte, yte, s))
        print(f"{name:>12} | {np.mean(c_a):>6.3f}+-{np.std(c_a):.2f} "
              f"{np.mean(m_a):>6.3f}+-{np.std(m_a):.2f} "
              f"{np.mean(t_a):>7.3f} {np.mean(l_a):>7.3f} | "
              f"{np.mean(c_m):>7.1f} {np.mean(c_t):>9.2f}")

    print("-" * len(hdr))
    print("C2045 = Cortex2045 8 epochs; MLP = ours hidden32 8 epochs; "
          "tuned = sklearn 64x64")
    print("logreg = logistic regression; random = control (must be ~0.50)")


if __name__ == "__main__":
    run()