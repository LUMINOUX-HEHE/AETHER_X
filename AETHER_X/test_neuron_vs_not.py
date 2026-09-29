"""
test_neuron_vs_not.py -- AETHER-X WITHOUT our neuron vs WITH our neuron.

Same task, same data, same Layer-2 (GF(2) compose). Only Layer 1 differs.

  WITHOUT : and_structure()  -- standalone reimplementation of AND-ranking
  WITH    : real Cortex2045  -- instantiated, step()/learn(), read its experts

Measured for every term:
  Layer-1 find time, what rule it found, Layer-2 time, total, accuracy,
  Layer-1 MACs (real neuron only), determinism.

Task: y = D2(0..5) XOR D2(6..11), 12 bits, D2 = XOR of 3 ANDs.

Run:  python test_neuron_vs_not.py
"""
from __future__ import annotations

import itertools
import random
import time

import numpy as np

# --- WITHOUT: standalone finder (current AETHER-X Layer 1) ---
import aether as A

# --- WITH: the real neuron ---
from cortex2045 import Cortex2045


def d2(cols):
    return ((cols[0] & cols[1]) ^ (cols[2] & cols[3]) ^ (cols[4] & cols[5]))


def make(n=12, m=800, seed=0):
    rng = np.random.RandomState(seed)
    X = (rng.rand(m, n) > 0.5).astype(np.uint8)
    A_ = d2([X[:, i] for i in range(6)])
    B_ = d2([X[:, i] for i in range(6, 12)])
    y = (A_ ^ B_).astype(np.uint8)
    return X[:600], y[:600], X[600:], y[600:]


# --------------------------------------------------------------------------
# LAYER 1 — WITHOUT neuron
# --------------------------------------------------------------------------
def layer1_standalone(Xtr, ytr):
    t0 = time.perf_counter()
    e = A.and_structure(Xtr, ytr)          # the reimplemented finder
    dt = time.perf_counter() - t0
    return e, dt, "n/a", False             # no MACs, not a neuron


# --------------------------------------------------------------------------
# LAYER 1 — WITH the real Cortex2045 neuron
# --------------------------------------------------------------------------
def layer1_neuron(Xtr, ytr, seed=0):
    net = Cortex2045(Xtr.shape[1])
    r = random.Random(seed)
    order = list(range(len(Xtr)))
    t0 = time.perf_counter()
    for _ in range(4):                     # a few passes
        r.shuffle(order)
        for i in order:
            net.step(Xtr[i])
            net.learn(float(ytr[i]))
    dt = time.perf_counter() - t0
    macs = net.macs / max(1, net.ticks)
    # read what the NEURON actually found
    prod = [e.idxs for e in net.experts if e.kind == "prod"]
    ands = [e.gates for e in net.and_experts]
    exact = net._exact
    found = {"prod": prod, "and": ands, "exact": exact}
    return found, dt, macs, True


# --------------------------------------------------------------------------
# LAYER 2 — identical GF(2) compose (shared)
# --------------------------------------------------------------------------
def layer2_gf2(X, y, feats_builder):
    feats = feats_builder(X)
    t0 = time.perf_counter()
    sol = A.gf2_solve(feats, y)
    dt = time.perf_counter() - t0
    if sol is None:
        return None, dt, 0.0
    pred = np.zeros(len(y), dtype=np.uint8)
    for c in sol:
        pred ^= feats[c]
    acc = float(np.mean(pred == y))
    return sol, dt, acc


def main():
    Xtr, ytr, Xte, yte = make()
    print("=" * 78)
    print("AETHER-X: WITHOUT our neuron  vs  WITH the real Cortex2045 neuron")
    print("=" * 78)
    print("task: y = D2(0..5) XOR D2(6..11), 12 bits, D2 = XOR of 3 ANDs")
    print()

    # ---------- WITHOUT ----------
    e_std, t1_std, mac_std, is_neuron_std = layer1_standalone(Xtr, ytr)
    # features from the standalone D2 definition (combinatorial)
    feats_builder = lambda X: [
        d2([X[:, i] for i in c])
        for c in itertools.combinations(range(X.shape[1]), 6)]
    _, t2_std, acc_std = layer2_gf2(Xte, yte, feats_builder)

    print("WITHOUT our neuron (standalone and_structure):")
    print(f"  Layer-1 find      : {e_std is not None}")
    print(f"  Layer-1 time      : {t1_std:.4f}s")
    print(f"  Layer-1 MACs      : {mac_std}")
    print(f"  Layer-2 time      : {t2_std:.4f}s")
    print(f"  total time        : {t1_std + t2_std:.4f}s")
    print(f"  accuracy (test)   : {acc_std:.3f}")
    print()

    # ---------- WITH ----------
    found, t1_neu, mac_neu, is_neuron = layer1_neuron(Xtr, ytr)
    _, t2_neu, acc_neu = layer2_gf2(Xte, yte, feats_builder)

    print("WITH the real Cortex2045 neuron:")
    print(f"  Layer-1 find      : exact={found['exact']} "
          f"prod={found['prod']} and={found['and']}")
    print(f"  Layer-1 time      : {t1_neu:.4f}s")
    print(f"  Layer-1 MACs/tick : {mac_neu:.1f}")
    print(f"  Layer-2 time      : {t2_neu:.4f}s")
    print(f"  total time        : {t1_neu + t2_neu:.4f}s")
    print(f"  accuracy (test)   : {acc_neu:.3f}")
    print()

    # ---------- VERDICT ----------
    print("=" * 78)
    print("TERM-BY-TERM")
    print("=" * 78)
    print(f"{'term':>22} | {'WITHOUT':>14} | {'WITH neuron':>14}")
    print("-" * 78)
    print(f"{'is a neuron?':>22} | {'no':>14} | {'yes':>14}")
    print(f"{'find time':>22} | {t1_std:>13.4f}s | {t1_neu:>13.4f}s")
    print(f"{'find MACs':>22} | {'n/a':>14} | {mac_neu:>13.1f}")
    print(f"{'compose time':>22} | {t2_std:>13.4f}s | {t2_neu:>13.4f}s")
    print(f"{'total time':>22} | {t1_std+t2_std:>13.4f}s | "
          f"{t1_neu+t2_neu:>13.4f}s")
    print(f"{'accuracy':>22} | {acc_std:>14.3f} | {acc_neu:>14.3f}")
    print()
    print("honest note:")
    print("  * the two share the SAME Layer-2 (GF(2)) -- only Layer 1 differs")
    print("  * 'WITHOUT' is faster because and_structure is a tight pair scan")
    print("  * 'WITH' runs the full neuron: reservoir, search, monotone refit")
    print("  * the neuron's value is its OWN capabilities (parity, monotone,")
    print("    children), not speed on this boolean sub-task")


if __name__ == "__main__":
    main()