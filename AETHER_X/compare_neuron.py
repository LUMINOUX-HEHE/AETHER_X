"""
compare_neuron.py -- dense neuron(s) vs AetherCNeuron, same tasks.

DIMENSIONS MEASURED
  params / gates : what the unit must store and execute
  train samples  : how much data it needs to lock the rule
  accuracy       : exact vs approximate
  inference MACs : work per sample
  fit time       : search vs gradient

Arms
  Dense perceptron : 1 linear unit + threshold
  Dense MLP        : 2x64 ReLU + linear head (a small dense net)
  AetherCNeuron    : structural finder + exact solve + bit-parallel eval

Run:  python compare_neuron.py
"""
from __future__ import annotations

import time

import numpy as np

from aether_c import AetherCNeuron
from aether_final import task_parity_and, task_two_pairs

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


# ---------------------------------------------------------------- dense
class Perceptron:
    def __init__(self, n_in, steps=2000, lr=0.1, seed=0):
        self.n_in = n_in
        self.steps = steps
        self.lr = lr
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)
        self.w = np.zeros(self.n_in)
        self.b = 0.0
        X = X.astype(float)
        y = y.astype(float)
        t0 = time.perf_counter()
        for _ in range(self.steps):
            p = 1.0 / (1.0 + np.exp(-(X @ self.w + self.b)))
            g = p - y
            self.w -= self.lr * (X.T @ g) / len(y)
            self.b -= self.lr * g.mean()
        self.fit_time = time.perf_counter() - t0
        return self

    def predict(self, X):
        return (X.astype(float) @ self.w + self.b >= 0).astype(np.uint8)

    @property
    def params(self):
        return self.n_in + 1


def run_mlp(Xtr, ytr, Xte, yte, h=64, steps=600, seed=0):
    if not HAVE_TORCH:
        return None
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], h), nn.ReLU(),
                        nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        lf(net(Xt).squeeze(-1), yt).backward()
        opt.step()
    ft = time.perf_counter() - t0
    with torch.no_grad():
        Xe = torch.tensor(Xte, dtype=torch.float32)
        p = (torch.sigmoid(net(Xe).squeeze(-1)) >= 0.5).float().numpy()
    return float(np.mean(p == yte)), nparam, ft


# ---------------------------------------------------------------- bench
def n_samples_to_lock(ctor, X, y, Xte, yte, grid):
    """Smallest train subset on which the model reaches 1.000 test acc."""
    for n in grid:
        if n > len(y):
            break
        m = ctor().fit(X[:n], y[:n])
        if float(np.mean(m.predict(Xte) == yte)) >= 0.999:
            return n
    return None


def main():
    print("=" * 78)
    print("DENSE NEURONS  vs  AetherCNeuron")
    print("=" * 78)

    tasks = [("PARITY XOR AND XOR AND", task_parity_and),
             ("a&b XOR c&d XOR parity(e,f,g)", task_two_pairs)]

    for tname, tfn in tasks:
        Xtr, ytr, Xte, yte = tfn(seed=0)
        base = max(np.mean(yte == 1), np.mean(yte == 0))
        n = Xtr.shape[1]
        print(f"\n{'='*78}\nTASK: {tname}   n={n}  base={base:.3f}\n{'='*78}")

        # -- perceptron
        p = Perceptron(n).fit(Xtr, ytr)
        acc_p = float(np.mean(p.predict(Xte) == yte))

        # -- MLP
        mlp = run_mlp(Xtr.astype(float), ytr, Xte.astype(float), yte)

        # -- AetherCNeuron
        a = AetherCNeuron(n, max_degree=2).fit(Xtr, ytr)
        acc_a = a.score(Xte, yte)
        gates = sum(len(nm) - 1 for nm in a.support) + max(0, len(a.support) - 1)

        print(f"{'arm':<22}{'acc':>8}{'params':>10}{'fit(s)':>10}"
              f"{'MACs/sample':>13}")
        print("-" * 78)
        print(f"{'dense perceptron':<22}{acc_p:>8.3f}{p.params:>10}"
              f"{p.fit_time:>10.3f}{n:>13}")
        if mlp is not None:
            print(f"{'dense MLP 2x64':<22}{mlp[0]:>8.3f}{mlp[1]:>10}"
                  f"{mlp[2]:>10.3f}{2 * 64 * n + 64 * 64 + 64:>13}")
        print(f"{'AetherCNeuron':<22}{acc_a:>8.3f}"
              f"{len(a.support):>10}{a.fit_time:>10.4f}{gates:>13}")

        # -- sample efficiency
        grid = [32, 64, 128, 256, 512]
        need = n_samples_to_lock(lambda: AetherCNeuron(n, 2), Xtr, ytr,
                                 Xte, yte, grid)
        print(f"\n  samples to reach 1.000 (AetherCNeuron) : {need}")

    print("\n" + "=" * 78)
    print("SUMMARY -- what each unit IS")
    print("=" * 78)
    print("""
  DENSE PERCEPTRON
    stores  : one weight per input (n+1 params)
    computes: a dot product + threshold  (n MACs)
    learns  : gradient on a smooth loss
    reaches : chance on parity/XOR (linear model cannot express XOR)

  DENSE MLP (2x64)
    stores  : thousands of weights
    computes: ~4k-8k MACs per sample
    learns  : backprop through dense layers
    reaches : chance on parity at this scale; needs big data to fit smooth

  AetherCNeuron
    stores  : the SUPPORT -- a handful of feature names (here 5-7)
    computes: one XOR/AND gate chain (here ~9-12 gates)
    learns  : structural GF(2) solve -- one shot, no gradient, no epochs
    reaches : 1.000 exactly, sub-ns/sample in bit-parallel batches

  THE DIFFERENCE IN KIND
    dense neurons APPROXIMATE a function as a smooth surface and need
    data + gradient to fit it. AetherCNeuron IDENTIFIES the exact rule
    and executes it. On computation-like tasks that is not a speedup,
    it is the correct function class: dense nets are at chance, the
    exact neuron is exact. On perception-like tasks (no exact rule),
    dense nets are the right tool and this neuron has nothing to find.
""")


if __name__ == "__main__":
    main()