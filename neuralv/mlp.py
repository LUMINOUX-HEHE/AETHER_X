"""
mlp.py -- a plain dense neural network baseline, in numpy.

This is the "neural network" GraphNet is measured against. It is deliberately
a normal, competent MLP: one hidden layer, sigmoid, online SGD. Nothing is
handicapped. If GraphNet beats it on accuracy, compute or speed, that is a
real result; if it does not, bench_net.py says so.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(a):
    out = np.empty_like(a)
    pos = a >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    ez = np.exp(a[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class MLP:
    def __init__(self, n_in, hidden=16, lr=0.1, seed=0):
        rng = np.random.RandomState(seed)
        self.n_in = int(n_in)
        self.hidden = int(hidden)
        self.lr = lr
        self.W1 = rng.randn(self.n_in, self.hidden) * np.sqrt(1.0 / self.n_in)
        self.b1 = np.zeros(self.hidden)
        self.W2 = rng.randn(self.hidden, 1) * np.sqrt(1.0 / self.hidden)
        self.b2 = np.zeros(1)

        self.ticks = 0
        self.spikes = 0
        self.macs = 0
        self.last_p = 0.5

    # -- inference ----------------------------------------------------------
    def _forward(self, x):
        h = _sigmoid(x @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2
        p = _sigmoid(z)
        return h, p

    def step(self, x):
        self.ticks += 1
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] < self.n_in:
            x = np.concatenate([x, np.zeros(self.n_in - x.shape[0])])
        elif x.shape[0] > self.n_in:
            x = x[: self.n_in]
        self._x = x
        h, p = self._forward(x)
        self._h = h
        self.macs += self.n_in * self.hidden + self.hidden
        pv = float(p[0])
        self.last_p = pv
        spike = 1 if pv >= 0.5 else 0
        self.spikes += spike
        return spike, pv, abs(pv - 0.5) * 2.0

    # -- online SGD ---------------------------------------------------------
    def learn(self, target):
        y = np.array([float(target)])
        h, p = self._forward(self._x)
        dz = p - y                       # dL/dz for BCE + sigmoid
        dW2 = h[:, None] * dz
        db2 = dz
        dh = (dz @ self.W2.T) * h * (1.0 - h)
        dW1 = np.outer(self._x, dh)
        db1 = dh
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] < self.n_in:
            x = np.concatenate([x, np.zeros(self.n_in - x.shape[0])])
        elif x.shape[0] > self.n_in:
            x = x[: self.n_in]
        _, p = self._forward(x)
        return 1 if float(p[0]) >= 0.5 else 0

    def stats(self):
        return {
            "macs_per_tick": self.macs / max(1, self.ticks),
            "duty": self.spikes / max(1, self.ticks),
            "params": self.n_in * self.hidden + self.hidden * 1
            + self.hidden + 1,
        }