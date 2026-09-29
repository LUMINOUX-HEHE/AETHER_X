"""Verify Cortex2045: no regression vs single CortexNeuron on flat data,
and children grow only when degree escalation stalls."""
from __future__ import annotations
import random
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from cortex import CortexNeuron
from cortex2045 import Cortex2045


def data(seed=0):
    d = load_breast_cancer()
    X, y = d.data.astype(float), d.target.astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), ytr, sc.transform(Xte), yte


Xtr, ytr, Xte, yte = data()


def acc_of(model):
    return float(np.mean([model.predict(x) == yy for x, yy in zip(Xte, yte)]))


for ep in (6, 10):
    for name, ctor in (("CortexNeuron", CortexNeuron),
                       ("Cortex2045  ", Cortex2045)):
        rng = random.Random(0)
        order = list(range(len(Xtr)))
        m = ctor(Xtr.shape[1])
        for _ in range(ep):
            rng.shuffle(order)
            for i in order:
                m.step(Xtr[i]); m.learn(ytr[i])
        kids = len(getattr(m, "children", []))
        print(f"ep={ep:>2} {name}: acc={acc_of(m):.4f} "
              f"children={kids} experts={len(m.experts)} "
              f"macs/tick={m.macs / max(1, m.ticks):.1f}", flush=True)