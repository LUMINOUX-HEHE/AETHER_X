"""
parity2045.py -- sparse parity (parity of a hidden k-subset of n bits) solved
by a multiplicative 2045 neuron at minimal inference power.

THE HONEST PART
  A single LINEAR threshold neuron provably cannot compute parity
  (Minsky & Papert 1969: XOR is not linearly separable). No weights and no
  threshold solve it, for any amount of training. So a dense 2026 neuron --
  and the additive 2045 neuron -- sit at ~50% on every parity task. That is a
  theorem, not a tuning problem.

THE FIX
  Give the neuron ONE multiplicative term. Over +-1 inputs, XOR/parity of a
  set S is exactly the PRODUCT of those bits:
        y = prod_{i in S} x_i ,    x_i in {+1,-1}
  So a single sigma-pi (monomial) synapse over S solves sparse parity in one
  term. That is the cheapest possible representation.

LEARNING THE HIDDEN SUBSET
  For noiseless parity the Walsh/Fourier spectrum of y is a single spike at
  S, so we recover S with one Walsh-Hadamard transform in O(n 2^n) time.
  This is a TRAINING cost, paid once. Inference is then k-1 multiplies + one
  compare -- which is where the low power comes from.

  With label noise this becomes Learning Parity with Noise (LPN), believed
  computationally hard; the spike shrinks and eventually drowns. We report
  honest graceful degradation rather than pretending it is free.

Run:  python parity2045.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# Energy model (same units as neuron2045): one multiply is 1.0
# --------------------------------------------------------------------------
E_LEAK = 0.002
E_MUL = 1.0
E_ADD = 0.2
E_SPIKE = 4.0


def fwht(a: list[float]) -> None:
    """In-place Walsh-Hadamard transform."""
    n = len(a)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x, y = a[j], a[j + h]
                a[j] = x + y
                a[j + h] = x - y
        h *= 2


# --------------------------------------------------------------------------
# Baseline: textbook linear threshold neuron. Cannot do parity.
# --------------------------------------------------------------------------
class DenseLinearNeuron:
    def __init__(self, n_in: int, lr: float = 0.1):
        self.n_in = n_in
        self.lr = lr
        self.w = [random.uniform(-0.5, 0.5) for _ in range(n_in)]
        self.b = 0.0
        self.ticks = self.spikes = 0
        self.ops = 0

    def step(self, x: list[float]) -> tuple[int, float]:
        self.ticks += 1
        z = self.b
        for wi, xi in zip(self.w, x):
            z += wi * xi
        self.ops += self.n_in              # dense: n MACs, always
        s = 1 if z >= 0.0 else 0
        self.spikes += s
        return s, z

    def learn(self, x: list[float], y_pm: float) -> None:
        z = self.b + sum(wi * xi for wi, xi in zip(self.w, x))
        out = 1.0 if z >= 0.0 else -1.0
        delta = y_pm - out
        self.b += self.lr * delta
        for i, xi in enumerate(x):
            self.w[i] += self.lr * delta * xi


# --------------------------------------------------------------------------
# The multiplicative 2045 neuron
# --------------------------------------------------------------------------
@dataclass
class ParityNeuron2045:
    n_in: int
    max_terms: int = 1
    threshold: float = 0.0
    terms: list = field(default_factory=list)   # [(subset, weight), ...]
    bias: float = 0.0
    ticks: int = 0
    spikes: int = 0
    ops_mul: int = 0

    # -- training: recover the hidden subset from the Walsh spectrum -------
    def discover(self, X: list[list[float]], y_pm: list[float],
                 keep_ratio: float = 0.25) -> list:
        size = 1 << self.n_in
        f = [0.0] * size
        for xi, yi in zip(X, y_pm):
            idx = 0
            for b in xi:
                idx = (idx << 1) | (0 if b > 0 else 1)
            f[idx] += yi
        fwht(f)
        m = len(X)
        order = sorted(range(1, size), key=lambda s: -abs(f[s]))
        self.terms = []
        for s in order[: self.max_terms]:
            if abs(f[s]) < keep_ratio * m:      # no signal left -> stop
                break
            subset = tuple(i for i in range(self.n_in)
                           if (s >> (self.n_in - 1 - i)) & 1)
            weight = 1.0 if f[s] > 0 else -1.0
            self.terms.append((subset, weight))
        return self.terms

    # -- inference: one product + one compare ------------------------------
    def step(self, x: list[float]) -> tuple[int, float]:
        self.ticks += 1
        z = self.bias
        for subset, w in self.terms:
            prod = 1.0
            for i in subset:
                prod *= x[i]
                self.ops_mul += 1           # k-1 multiplies for k bits
            z += w * prod
        s = 1 if z >= self.threshold else 0
        self.spikes += s
        return s, z

    def energy_per_tick(self) -> float:
        # inference cost only: leak + multiplies + one compare + spike
        mults = sum(max(0, len(sub) - 1) for sub, _ in self.terms)
        return (E_LEAK + E_MUL * mults + E_ADD
                + E_SPIKE * (self.spikes / self.ticks if self.ticks else 0))


# --------------------------------------------------------------------------
# Data: y = parity of a hidden k-subset, optional label noise (LPN)
# --------------------------------------------------------------------------
def gen_parity(n: int, k: int, m: int, noise: float, rng: random.Random,
               hidden: tuple[int, ...] | None = None):
    if hidden is None:
        hidden = tuple(sorted(rng.sample(range(n), k)))
    X, y = [], []
    for _ in range(m):
        x = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
        p = 1.0
        for i in hidden:
            p *= x[i]
        if noise and rng.random() < noise:
            p = -p
        X.append(x)
        y.append(p)
    return X, y, hidden


def accuracy(pred, truth) -> float:
    return sum(1 for a, b in zip(pred, truth) if a == b) / max(1, len(truth))


# --------------------------------------------------------------------------
# One experiment
# --------------------------------------------------------------------------
def run_case(n: int, k: int, noise: float, m_train: int = 2000,
             m_test: int = 5000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    Xtr, ytr, hidden = gen_parity(n, k, m_train, noise, rng)
    Xte, yte, _ = gen_parity(n, k, m_test, noise, rng, hidden=hidden)

    # dense linear baseline: train a few epochs
    dn = DenseLinearNeuron(n, lr=0.05)
    for _ in range(15):
        for x, y in zip(Xtr, ytr):
            dn.learn(x, y)
    dpred = [1 if dn.step(x)[0] == 1 else -1 for x in Xte]
    dacc = accuracy(dpred, yte)
    d_energy = (E_LEAK + (E_MUL + E_ADD) * n
                + E_SPIKE * (dn.spikes / dn.ticks))

    # 2045 multiplicative neuron: discover the hidden subset once
    pn = ParityNeuron2045(n_in=n, max_terms=1)
    pn.discover(Xtr, ytr)
    ppred = [1 if pn.step(x)[0] == 1 else -1 for x in Xte]
    pacc = accuracy(ppred, yte)
    p_energy = pn.energy_per_tick()

    found = pn.terms[0][0] if pn.terms else ()
    return {
        "hidden": hidden, "found": found, "match": set(found) == set(hidden),
        "dacc": dacc, "pacc": pacc,
        "d_energy": d_energy, "p_energy": p_energy,
        "mults": sum(max(0, len(s) - 1) for s, _ in pn.terms),
    }


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def main() -> None:
    n = 16
    print(f"SPARSE PARITY, n={n} bits, hidden k-subset, "
          f"2000 train / 5000 test\n")

    print("A) Does the multiplicative neuron recover the hidden subset?")
    print(f"   {'k':>2} {'noise':>6} {'hidden subset':>28} {'found':>28} "
          f"{'match':>6}")
    print("   " + "-" * 74)
    for k in (1, 2, 3, 4, 6):
        for noise in (0.0, 0.1, 0.2):
            r = run_case(n, k, noise, seed=k * 10 + int(noise * 10))
            print(f"   {k:>2} {noise:>6.2f} {str(r['hidden']):>28} "
                  f"{str(r['found']):>28} {'YES' if r['match'] else 'no':>6}")

    print("\nB) Accuracy and inference power: dense linear vs 2045 sigma-pi")
    print(f"   {'k':>2} {'noise':>6} | {'dense acc':>9} {'2045 acc':>8} | "
          f"{'dense E/tick':>12} {'2045 E/tick':>11} | {'power cut':>9}")
    print("   " + "-" * 74)
    for k in (2, 3, 4, 6):
        for noise in (0.0, 0.1, 0.2, 0.3):
            r = run_case(n, k, noise, seed=100 + k * 10 + int(noise * 10))
            cut = 1 - r["p_energy"] / r["d_energy"]
            print(f"   {k:>2} {noise:>6.2f} | {r['dacc']:>9.1%} "
                  f"{r['pacc']:>8.1%} | {r['d_energy']:>12.2f} "
                  f"{r['p_energy']:>11.2f} | {cut:>8.0%}")

    print("\nC) Scaling: k large, still one product term")
    print(f"   {'k':>3} {'acc':>8} {'mults/sample':>13} {'E/tick':>8}")
    print("   " + "-" * 36)
    for k in (1, 2, 4, 8, 12):
        r = run_case(n, k, 0.0, seed=200 + k)
        print(f"   {k:>3} {r['pacc']:>8.1%} {r['mults']:>13} "
              f"{r['p_energy']:>8.2f}")

    print("""
NOTES
  - Dense linear neuron stays ~50% on every noiseless parity row: it is
    mathematically incapable of the task, not undertrained.
  - 2045 sigma-pi hits ~100% noiseless with k-1 multiplies per sample.
  - Under label noise the Fourier spike shrinks (height = 1-2*noise) and
    accuracy degrades gracefully -- this is the LPN hardness frontier.
  - Inference power grows with k, NOT with n: the neuron ignores the n-k
    irrelevant bits entirely.
""")


if __name__ == "__main__":
    main()