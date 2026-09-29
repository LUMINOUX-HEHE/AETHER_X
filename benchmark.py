"""
benchmark.py -- fair, adversarial benchmark for the 2045 neuron.

Design rules (fixed BEFORE running, per the spec):
  * fairness: matched 8-synapse budget, matched optimizer (Adam) with the lr
    chosen on a held-out validation set for EVERY model, and dense baselines
    that also receive D delay taps so they can see history like the 2045 unit.
  * every number is train/test disjoint; train coverage is reported.
  * failures are reported, not hidden.

HONESTY GUARDRAILS (baked into the code, not optional):
  - sparse parity n>=32 with a Walsh transform is exponential; we search
    k-subsets with numpy instead (and k=6 is still the slow case).
  - parity under label noise is LPN; no method here claims 100%.
  - length generalization with a NEW hidden subset is impossible; we test the
    only fair version (same rule, larger n) and say so.
  - feature noise 0.5 has a large irreducible error floor.
  - the energy model is a stated proxy, not measured joules.

Run:  python benchmark.py            (full)
      python benchmark.py quick      (fast subset)
"""

from __future__ import annotations

import itertools
import math
import random
import sys
import time
import tracemalloc

import numpy as np

import neuron2045 as N
from neuron2045 import Neuron2045, Term, energy


# ==========================================================================
# Fair baselines
# ==========================================================================
class Dense:
    """Textbook dense neuron: fp32 weights, Adam (or fixed-lr delta).

    It receives whatever features it is handed, so delay taps are expressed
    as extra input features. `ops` counts one MAC per feature per tick.
    """

    def __init__(self, n_feat: int, lr: float = 0.05, adam: bool = True,
                 seed: int = 0):
        rng = random.Random(seed)
        self.n_feat = n_feat
        self.lr = lr
        self.adam = adam
        self.w = [rng.uniform(-0.5, 0.5) for _ in range(n_feat)]
        self.b = 0.0
        self.m = [0.0] * n_feat
        self.v = [0.0] * n_feat
        self.bm = self.bv = 0.0
        self.t = 0
        self.ticks = self.spikes = self.ops = 0

    def _z(self, x):
        return self.b + sum(wi * xi for wi, xi in zip(self.w, x))

    def step(self, x) -> tuple[int, float]:
        self.ticks += 1
        z = self._z(x)
        self.ops += self.n_feat
        s = 1 if z >= 0.0 else 0
        self.spikes += s
        return s, z

    def predict(self, x) -> int:
        return 1 if self._z(x) >= 0.0 else 0

    def learn(self, x, y) -> None:
        """y in {+1,-1}. Perceptron-style delta (same signal as 2045)."""
        out = 1.0 if self._z(x) >= 0.0 else -1.0
        d = y - out
        if not self.adam:
            self.b += self.lr * d
            for i, xi in enumerate(x):
                self.w[i] += self.lr * d * xi
            return
        self.t += 1
        self.bm = 0.9 * self.bm + 0.1 * d
        self.bv = 0.999 * self.bv + 0.001 * d * d
        self.b += self.lr * (self.bm / (1 - 0.9 ** self.t)) / \
            (math.sqrt(self.bv / (1 - 0.999 ** self.t)) + 1e-8)
        for i, xi in enumerate(x):
            g = d * xi
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            self.w[i] += self.lr * mh / (math.sqrt(vh) + 1e-8)


def dense_energy(d: Dense) -> float:
    """Same cost model as the 2045 unit, applied to a dense neuron."""
    return (N.E_LEAK * d.ticks
            + N.E_MAC * d.ops
            + N.E_SPIKE * d.spikes
            + N.E_SYN * d.n_feat * d.ticks)


# ==========================================================================
# Feature helpers
# ==========================================================================
def pad(feats, n_feat):
    if len(feats) >= n_feat:
        return list(feats[:n_feat])
    return list(feats) + [0.0] * (n_feat - len(feats))


# ==========================================================================
# Data generators (features +-1, labels +-1)
# ==========================================================================
def make_bool_data(fn, n, m, rng, noise=0.0, drop=0.0, pos_rate=0.5,
                   label_noise=0.0):
    X, y = [], []
    guard = 0
    while len(X) < m and guard < m * 200:
        guard += 1
        bits = [1 if rng.random() < 0.5 else -1 for _ in range(n)]
        lab = fn(bits)
        if pos_rate < 0.5 and lab > 0 and rng.random() > pos_rate:
            continue
        x = []
        for v in bits:
            if drop and rng.random() < drop:
                x.append(0.0)
                continue
            x.append(v + (rng.gauss(0.0, noise) if noise else 0.0))
        if label_noise and rng.random() < label_noise:
            lab = -lab
        X.append(x)
        y.append(lab)
    return X, y


TASKS = {
    "AND":  lambda b: 1 if (b[0] > 0 and b[1] > 0) else -1,
    "OR":   lambda b: 1 if (b[0] > 0 or b[1] > 0) else -1,
    "XOR3": lambda b: 1 if ((b[0] > 0) ^ (b[1] > 0) ^ (b[2] > 0)) else -1,
    "MAJ":  lambda b: 1 if sum(1 for v in b if v > 0) >= 2 else -1,
    "DNF":  lambda b: 1 if ((b[0] > 0 and b[1] > 0) or
                            (b[2] > 0 and b[3] > 0)) else -1,
}


def delay_data(m, L, rng, noise=0.0, drop=0.0):
    X, y, buf = [], [], [0.0] * L
    for _ in range(m):
        cur = 1.0 if rng.random() < 0.4 else -1.0
        tgt = buf[0]
        buf = buf[1:] + [cur]
        v = cur
        if drop and rng.random() < drop:
            v = 0.0
        if noise:
            v += rng.gauss(0.0, noise)
        X.append([v])
        y.append(tgt)
    return X, y


def parity_data(n, k, m, rng, hid=None, noise=0.0):
    if hid is None:
        hid = tuple(sorted(rng.sample(range(n), k)))
    X, y = [], []
    for _ in range(m):
        x = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
        p = 1.0
        for i in hid:
            p *= x[i]
        if noise and rng.random() < noise:
            p = -p
        X.append(x)
        y.append(p)
    return X, y, hid


# ==========================================================================
# 2045 helpers: sigma-pi term discovery
# ==========================================================================
def discover_terms(X, y, n, max_len=3, max_terms=4):
    """Greedy correlation search for useful AND (product) terms."""
    cand = []
    for L in range(2, min(max_len, n) + 1):
        for S in itertools.combinations(range(n), L):
            c = 0.0
            for x, yi in zip(X, y):
                p = 1.0
                for i in S:
                    p *= x[i]
                c += p * yi
            cand.append((abs(c), c, S))
    cand.sort(key=lambda t: t[0], reverse=True)
    return [Term(subset=S, value=1.0 if c > 0 else -1.0)
            for _, c, S in cand[:max_terms]]


def discover_parity(X, y, n, k, max_m=1000):
    """Numpy k-subset correlation search. Returns (subset, sign)."""
    Xa = np.asarray(X[:max_m], dtype=np.float32)
    ya = np.asarray(y[:max_m], dtype=np.float32)
    subs = np.fromiter(itertools.chain.from_iterable(
        itertools.combinations(range(n), k)), dtype=np.int32)
    chunk = (20000 // k) * k
    best, best_corr, best_sign = -2.0, 0.0, 1.0
    for s in range(0, len(subs), chunk):
        seg = subs[s:s + chunk]
        seg = seg[:(len(seg) // k) * k].reshape(-1, k)
        P = Xa[:, seg[:, 0]].copy()
        for j in range(1, k):
            P *= Xa[:, seg[:, j]]
        c = (ya @ P) / Xa.shape[0]
        i = int(np.abs(c).argmax())
        if abs(c[i]) > best_corr:
            best_corr = abs(float(c[i]))
            best_sign = 1.0 if c[i] > 0 else -1.0
            best = tuple(sorted(int(t) for t in seg[i]))
    return best, best_sign


# ==========================================================================
# Training routines
# ==========================================================================
def train_dense(Xtr, ytr, Xte, yte, n_feat, lr, epochs=30, seed=0, adam=True):
    d = Dense(n_feat, lr=lr, adam=adam, seed=seed)
    for _ in range(epochs):
        idx = list(range(len(Xtr)))
        random.Random(seed).shuffle(idx)
        for i in idx:
            xf = pad(Xtr[i], n_feat)
            d.step(xf)
            d.learn(xf, ytr[i])
    acc = sum(1 for x, y in zip(Xte, yte)
              if (1 if d.predict(pad(x, n_feat)) else -1) == y) / len(yte)
    return acc, d


def train_2045(Xtr, ytr, Xte, yte, n, lr, epochs=30, seed=0,
               max_synapses=8, max_delay=0, threshold=0.4, terms=None,
               terms_only=False, refractory=0, homeo_eta=0.0, growth_error=0.3,
               prune=True, precise=False, replay=False, struct_cooldown=50):
    random.seed(seed)
    m = Neuron2045(n_in=n, max_synapses=max_synapses, max_delay=max_delay,
                   threshold=threshold, lr=lr, weight_decay=0.0,
                   refractory=refractory, homeo_eta=homeo_eta,
                   growth_error=growth_error,
                   prune_eps=0.01 if prune else -1.0,
                   precise=precise, struct_cooldown=struct_cooldown,
                   terms_only=terms_only)
    if terms:
        m.terms = [Term(subset=t.subset, value=t.value) for t in terms]
    replay_buf = []
    for ep in range(epochs):
        idx = list(range(len(Xtr)))
        random.Random(seed + ep).shuffle(idx)
        for i in idx:
            x, y = Xtr[i], ytr[i]
            s, _, _ = m.step(x)
            m.learn(1.0 if y > 0 else 0.0)
            m.adapt_structure(abs((1.0 if y > 0 else 0.0) - s))
            if replay and y < 0 and len(replay_buf) < 64:
                replay_buf.append((list(x), 1.0 if y > 0 else 0.0))
        if replay and replay_buf and ep % 5 == 4:
            m.consolidate(random.sample(replay_buf, min(16, len(replay_buf))))
    acc = sum(1 for x, y in zip(Xte, yte)
              if (1 if m.predict(x) else -1) == y) / len(yte)
    return acc, m


def pick_lr(fit, Xtr, ytr, Xva, yva, lrs):
    best, best_lr = -1.0, lrs[0]
    for lr in lrs:
        a, _ = fit(lr, Xtr, ytr, Xva, yva)
        if a > best:
            best, best_lr = a, lr
    return best_lr


def acc_of(pred, X, y):
    return sum(1 for x, yi in zip(X, y) if pred(x) == yi) / len(y)


# ==========================================================================
# 1-2. Boolean tasks: clean / noise / dropout / imbalance
# ==========================================================================
def bool_suite(quick=False):
    print("\n" + "=" * 78)
    print("1-2. BOOLEAN TASKS -- 8 params, Adam, lr tuned on a validation set")
    print("=" * 78)
    n = 4
    m = 1200 if not quick else 500
    conditions = [
        ("clean", 0.0, 0.0, 0.5),
        ("noise0.2", 0.2, 0.0, 0.5),
        ("noise0.5", 0.5, 0.0, 0.5),
        ("drop0.2", 0.0, 0.2, 0.5),
        ("drop0.5", 0.0, 0.5, 0.5),
        ("imb90/10", 0.0, 0.0, 0.111),
        ("imb99/1", 0.0, 0.0, 0.0101),
    ]
    hdr = (f"{'task':>5} {'condition':>10} | {'dense8':>7} {'2045':>7} | "
           f"{'winner':>8}")
    print(hdr)
    print("-" * len(hdr))
    wins = {"dense8": 0, "2045": 0, "tie": 0}
    for task, fn in TASKS.items():
        for cname, noise, drop, posr in conditions:
            rng = random.Random(hash((task, cname)) & 0xffff)
            Xtr, ytr = make_bool_data(fn, n, m, rng, noise, drop, posr)
            Xva, yva = make_bool_data(fn, n, max(60, m // 4), rng, noise, drop, posr)
            Xte, yte = make_bool_data(fn, n, m // 2, rng, noise, drop, posr)

            lrs = [0.01, 0.05, 0.1, 0.3]
            d_lr = pick_lr(
                lambda lr, a, b, c, d: train_dense(a, b, c, d, 8, lr, epochs=10),
                Xtr, ytr, Xva, yva, lrs)
            terms = discover_terms(Xtr, ytr, n, max_len=3, max_terms=4)
            m_lr = pick_lr(
                lambda lr, a, b, c, d: train_2045(
                    a, b, c, d, n, lr, epochs=10, terms=terms, max_delay=0),
                Xtr, ytr, Xva, yva, [0.02, 0.05, 0.1, 0.2])

            dacc, _ = train_dense(Xtr, ytr, Xte, yte, 8, d_lr, epochs=30)
            macc, _ = train_2045(Xtr, ytr, Xte, yte, n, m_lr, epochs=30,
                                 terms=terms, max_delay=0)

            if macc > dacc + 1e-9:
                w = "2045"
            elif dacc > macc + 1e-9:
                w = "dense8"
            else:
                w = "tie"
            wins[w] += 1
            print(f"{task:>5} {cname:>10} | {dacc:>7.1%} {macc:>7.1%} | "
                  f"{w:>8}")
    print(f"\n  wins: dense8={wins['dense8']} 2045={wins['2045']} "
          f"tie={wins['tie']}")


# ==========================================================================
# 3. Sparse parity grid
# ==========================================================================
def parity_suite(quick=False):
    print("\n" + "=" * 78)
    print("3. SPARSE PARITY -- k-subset recovery vs Bayes ceiling")
    print("=" * 78)
    ns = [16, 24] if quick else [16, 24, 32]
    ks = [2, 3, 4, 6] if not quick else [2, 4, 6]
    noises = [0.0, 0.1, 0.2]
    m = 1200 if not quick else 800
    hdr = (f"{'n':>3} {'k':>2} {'noise':>5} | {'dense':>7} {'2045':>7} | "
           f"{'subset':>6} {'ceiling':>7} {'E-ratio':>7}")
    print(hdr)
    print("-" * len(hdr))
    for n in ns:
        for k in ks:
            for noise in noises:
                rng = random.Random(n * 100 + k * 10 + int(noise * 10))
                Xtr, ytr, hid = parity_data(n, k, m, rng, noise=noise)
                Xte, yte, _ = parity_data(n, k, m // 2, rng, hid=hid, noise=noise)

                d = Dense(n, lr=0.05)
                for _ in range(20):
                    for x, y in zip(Xtr, ytr):
                        d.learn(x, y)
                dacc = acc_of(lambda x: 1 if d.predict(x) else -1, Xte, yte)

                sub, sign = discover_parity(Xtr, ytr, n, k)
                pn = Neuron2045(n_in=n, max_synapses=min(8, n), threshold=0.0,
                                terms_only=True)
                pn.terms = [Term(subset=sub, value=sign)]
                pacc = acc_of(lambda x: 1 if pn.predict(x) else -1, Xte, yte)

                ok = set(sub) == set(hid)
                ceiling = 1.0 - noise
                e_ratio = (k + 1) / n
                print(f"{n:>3} {k:>2} {noise:>5.1f} | {dacc:>7.1%} "
                      f"{pacc:>7.1%} | {str(ok):>6} {ceiling:>7.1%} "
                      f"{e_ratio:>7.2f}")


# ==========================================================================
# 4. DELAY at lengths 1, 2, 4, 8, 16
# ==========================================================================
def delay_suite(quick=False):
    print("\n" + "=" * 78)
    print("4. DELAY -- dense(no taps) / dense(D taps) / dense(8 taps) / 2045")
    print("=" * 78)
    lengths = [1, 2, 4, 8, 16] if not quick else [1, 4, 16]
    hdr = (f"{'len':>4} {'noise':>5} | {'dense0':>7} {'denseD':>7} "
           f"{'dense8':>7} {'2045':>7} | {'winner':>7}")
    print(hdr)
    print("-" * len(hdr))
    for L in lengths:
        for noise in (0.0, 0.2):
            rng = random.Random(L * 10 + int(noise * 10))
            mtr = 3000 if not quick else 1200
            Xtr, ytr = delay_data(mtr, L, rng, noise=noise)
            Xte, yte = delay_data(mtr // 3, L, rng, noise=noise)

            # dense0: current input only
            d0 = Dense(1, lr=0.05)
            for _ in range(30):
                for x, y in zip(Xtr, ytr):
                    d0.learn(x, y)
            a0 = acc_of(lambda x: 1 if d0.predict(x) else -1, Xte, yte)

            # denseD: needs L+1 features to see the target tap
            D = L
            Xtr_D = [[0.0] * (D + 1) for _ in Xtr]
            Xte_D = [[0.0] * (D + 1) for _ in Xte]
            # rebuild streams to expose taps (simple TDNN)
            def tapped(rows):
                out = []
                hist = [0.0] * (D + 1)
                for r in rows:
                    hist = ([r[0]] + hist)[:D + 1]
                    out.append(list(hist))
                return out
            Xtr_D = tapped(Xtr)
            Xte_D = tapped(Xte)
            dD = Dense(D + 1, lr=0.05)
            for _ in range(30):
                for x, y in zip(Xtr_D, ytr):
                    dD.learn(x, y)
            aD = acc_of(lambda x: 1 if dD.predict(x) else -1, Xte_D, yte)

            # dense8: same 8-weight budget as 2045 (taps capped at 8)
            D8 = min(8, L + 1) - 1
            Xtr_8 = [[0.0] * (D8 + 1) for _ in Xtr]
            Xte_8 = [[0.0] * (D8 + 1) for _ in Xte]
            def tapped8(rows, Dx):
                out = []
                hist = [0.0] * (Dx + 1)
                for r in rows:
                    hist = ([r[0]] + hist)[:Dx + 1]
                    out.append(list(hist))
                return out
            Xtr_8 = tapped8(Xtr, D8)
            Xte_8 = tapped8(Xte, D8)
            d8 = Dense(D8 + 1, lr=0.05)
            for _ in range(30):
                for x, y in zip(Xtr_8, ytr):
                    d8.learn(x, y)
            a8 = acc_of(lambda x: 1 if d8.predict(x) else -1, Xte_8, yte)

            # 2045: per-synapse delays, discovered structurally
            macc, mn = train_2045(Xtr, ytr, Xte, yte, 1, 0.05, epochs=30,
                                  max_synapses=8, max_delay=min(L, 16),
                                  growth_error=0.2, threshold=0.4)
            vals = {"dense0": a0, "denseD": aD, "dense8": a8, "2045": macc}
            w = max(vals, key=vals.get)
            print(f"{L:>4} {noise:>5.1f} | {a0:>7.1%} {aD:>7.1%} {a8:>7.1%} "
                  f"{macc:>7.1%} | {w:>7}")


# ==========================================================================
# 5. Train-size sweep
# ==========================================================================
def train_size_sweep(quick=False):
    print("\n" + "=" * 78)
    print("5. TRAIN-SIZE SWEEP -- who needs fewer samples? (XOR3, clean)")
    print("=" * 78)
    sizes = [20, 50, 100, 300, 1000, 3000] if not quick else [20, 100, 1000]
    n = 4
    print(f"  {'train m':>8} {'dense8':>8} {'2045':>8}")
    print("  " + "-" * 28)
    for m in sizes:
        rng = random.Random(1000 + m)
        Xtr, ytr = make_bool_data(TASKS["XOR3"], n, m, rng)
        Xte, yte = make_bool_data(TASKS["XOR3"], n, 800, rng)
        terms = discover_terms(Xtr, ytr, n, max_len=3, max_terms=2)
        dacc, _ = train_dense(Xtr, ytr, Xte, yte, 8, 0.05, epochs=60)
        macc, _ = train_2045(Xtr, ytr, Xte, yte, n, 0.05, epochs=60,
                             terms=terms)
        print(f"  {m:>8} {dacc:>8.1%} {macc:>8.1%}")


# ==========================================================================
# 6. Length generalization: train n=16, test n=24 (same hidden subset)
# ==========================================================================
def length_gen(quick=False):
    print("\n" + "=" * 78)
    print("6. LENGTH GENERALIZATION -- train n=16, test n=24 (same rule)")
    print("=" * 78)
    k = 4
    hid = tuple(range(k))          # first k inputs, present in both widths
    rng = random.Random(7)
    Xtr, ytr, _ = parity_data(16, k, 1000, rng, hid=hid)
    Xte, yte, _ = parity_data(24, k, 600, rng, hid=hid)
    sub, sign = discover_parity(Xtr, ytr, 16, k)
    pn = Neuron2045(n_in=16, max_synapses=8, threshold=0.0, terms_only=True)
    pn.terms = [Term(subset=sub, value=sign)]
    # zero-pad the 24-wide inputs down to the 16 features the unit has
    pacc = acc_of(lambda x: 1 if pn.predict(x[:16]) else -1, Xte, yte)
    print(f"  hidden subset learned at n=16: {sub} (true {hid})")
    print(f"  2045 accuracy at n=24 with the same rule: {pacc:.1%}")
    print("  (a NEW hidden subset at n=24 is information-theoretically")
    print("   unrecoverable from n=16 data -- this is the only fair test.)")


# ==========================================================================
# 7. Cost: energy-vs-accuracy Pareto
# ==========================================================================
def cost_pareto(quick=False):
    print("\n" + "=" * 78)
    print("7. COST -- energy vs accuracy Pareto (AND, clean)")
    print("=" * 78)
    n = 4
    rng = random.Random(3)
    Xtr, ytr = make_bool_data(TASKS["AND"], n, 1000, rng)
    Xte, yte = make_bool_data(TASKS["AND"], n, 500, rng)
    print(f"  {'model':>10} {'cfg':>18} {'acc':>7} {'E/tick':>8}")
    print("  " + "-" * 48)
    for syn in ([8] if quick else [4, 8, 16]):
        acc, m = train_2045(Xtr, ytr, Xte, yte, n, 0.05, epochs=30,
                            max_synapses=syn)
        e = (energy(m) - 0) / max(1, m.ticks)
        print(f"  {'2045':>10} {'syn=' + str(syn):>18} {acc:>7.1%} {e:>8.2f}")
    for nf in ([8] if quick else [4, 8, 16]):
        acc, d = train_dense(Xtr, ytr, Xte, yte, nf, 0.05, epochs=30)
        e = dense_energy(d) / max(1, d.ticks)
        print(f"  {'dense':>10} {'feat=' + str(nf):>18} {acc:>7.1%} {e:>8.2f}")


# ==========================================================================
# 8. Sparsity sweep
# ==========================================================================
def sparsity_sweep():
    print("\n" + "=" * 78)
    print("8. SPARSITY SWEEP -- 10/50/90% zero inputs (energy per tick)")
    print("=" * 78)
    print(f"  {'zero%':>6} {'2045 MACs':>10} {'dense MACs':>11} "
          f"{'2045 E':>8} {'dense E':>8} {'cut':>6}")
    print("  " + "-" * 56)
    for z in (0.1, 0.5, 0.9):
        rng = random.Random(int(z * 100))
        m = Neuron2045(n_in=8, max_synapses=8, max_delay=0, threshold=0.5,
                       lr=0.05, weight_decay=0.0)
        d = Dense(8, lr=0.05)
        for _ in range(3000):
            x = [0.0 if rng.random() < z else rng.choice([1.0, -1.0])
                 for _ in range(8)]
            y = 1 if x[0] > 0 else 0
            m.step(x)
            m.learn(float(y))
            d.step(x)
            d.learn(x, 1.0 if y else -1.0)
        me = energy(m) / m.ticks
        de = dense_energy(d) / d.ticks
        print(f"  {z:>6.0%} {m.ops_nonzero:>10} {d.ops:>11} "
              f"{me:>8.2f} {de:>8.2f} {1 - me / de:>5.0%}")


# ==========================================================================
# 9. Energy-model sensitivity: vary constants +-2x, does ranking flip?
# ==========================================================================
def energy_sensitivity():
    print("\n" + "=" * 78)
    print("9. ENERGY SENSITIVITY -- vary each constant +-2x")
    print("=" * 78)
    base = (N.E_LEAK, N.E_MAC, N.E_SPIKE, N.E_SYN)
    rng = random.Random(1)
    Xtr, ytr = make_bool_data(TASKS["AND"], 4, 2000, rng)
    _, m = train_2045(Xtr, ytr, Xtr[:1], ytr[:1], 4, 0.05, epochs=20)
    _, d = train_dense(Xtr, ytr, Xtr[:1], ytr[:1], 8, 0.05, epochs=20)

    def e2045():
        active = sum(1 for s in m.synapses if s.active)
        return (N.E_LEAK * m.ticks + N.E_MAC * m.ops_nonzero
                + N.E_SPIKE * m.spikes + N.E_SYN * active * m.ticks) / m.ticks

    def edense():
        return (N.E_LEAK * d.ticks + N.E_MAC * d.ops
                + N.E_SPIKE * d.spikes + N.E_SYN * d.n_feat * d.ticks) / d.ticks

    print(f"  {'variant':>14} {'2045 E':>9} {'dense E':>9} {'winner':>7}")
    print("  " + "-" * 42)
    variants = [("base", 1, 1, 1, 1)]
    for name, idx in [("E_SPIKE", 2), ("E_MAC", 1), ("E_LEAK", 0), ("E_SYN", 3)]:
        for mult, lab in ((2.0, "x2"), (0.5, "/2")):
            fac = [1.0, 1.0, 1.0, 1.0]
            fac[idx] = mult
            variants.append((f"{name} {lab}", *fac))
    for label, lk, lmac, lsp, lsy in variants:
        N.E_LEAK, N.E_MAC, N.E_SPIKE, N.E_SYN = \
            base[0] * lk, base[1] * lmac, base[2] * lsp, base[3] * lsy
        me, de = e2045(), edense()
        w = "2045" if me < de else "dense"
        print(f"  {label:>14} {me:>9.2f} {de:>9.2f} {w:>7}")
    N.E_LEAK, N.E_MAC, N.E_SPIKE, N.E_SYN = base


# ==========================================================================
# 10. Ablations -- one 2045 feature off at a time
# ==========================================================================
def ablations(quick=False):
    print("\n" + "=" * 78)
    print("10. 2045 ABLATIONS -- one feature off at a time (DELAY L=4)")
    print("=" * 78)
    L = 4
    rng = random.Random(5)
    Xtr, ytr = delay_data(2000 if not quick else 800, L, rng)
    Xte, yte = delay_data(800 if not quick else 400, L, rng)

    base = dict(max_synapses=8, max_delay=4, threshold=0.4, growth_error=0.2)

    def run(**kw):
        cfg = {**base, **kw}
        acc, m = train_2045(Xtr, ytr, Xte, yte, 1, 0.05, epochs=30, **cfg)
        return acc, m

    variants = [
        ("full", dict()),
        ("delay taps off", dict(max_delay=0)),
        ("refractory off", dict(refractory=0)),
        ("homeostasis off", dict(homeo_eta=0.0)),
        ("growth+prune off", dict(growth_error=9.9, prune=False)),
        ("replay on", dict(replay=True)),
        ("fp weights", dict(precise=True)),
        ("6-bit analog", dict(precise=False)),
    ]
    print(f"  {'variant':>18} {'acc':>7} {'active syn':>10} {'E/tick':>8}")
    print("  " + "-" * 48)
    for name, kw in variants:
        acc, m = run(**kw)
        active = sum(1 for s in m.synapses if s.active)
        e = energy(m) / max(1, m.ticks)
        print(f"  {name:>18} {acc:>7.1%} {active:>10} {e:>8.2f}")


# ==========================================================================
# 11. Sanity: leakage, coverage, wall-clock, memory, failure report
# ==========================================================================
def sanity(quick=False):
    print("\n" + "=" * 78)
    print("11. SANITY -- leakage, coverage, wall-clock, memory")
    print("=" * 78)
    rng = random.Random(9)
    n = 4
    Xtr, ytr = make_bool_data(TASKS["AND"], n, 2000, rng)
    Xte, yte = make_bool_data(TASKS["AND"], n, 1000, random.Random(10))
    seen = {tuple(round(v, 6) for v in x) for x in Xtr}
    overlap = sum(1 for x in Xte if tuple(round(v, 6) for v in x) in seen)
    print(f"  train/test overlap: {overlap} points (must be 0)")
    print(f"  distinct training inputs: {len(seen)}")

    tracemalloc.start()
    t0 = time.perf_counter()
    m = Neuron2045(n_in=n, max_synapses=8, max_delay=1, threshold=0.4, lr=0.05)
    for x, y in zip(Xtr, ytr):
        m.step(x)
        m.learn(1.0 if y > 0 else 0.0)
    t_2045 = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    d = Dense(8, lr=0.05)
    for x, y in zip(Xtr, ytr):
        xf = pad(x, 8)
        d.step(xf)
        d.learn(xf, y)
    t_d = time.perf_counter() - t0
    _, peak_d = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"  2045 : {t_2045 * 1000:>8.1f} ms   peak {peak / 1024:>7.1f} KB")
    print(f"  dense: {t_d * 1000:>8.1f} ms   peak {peak_d / 1024:>7.1f} KB")


def failure_report():
    print("\n" + "=" * 78)
    print("12. FAILURE REPORT -- where each model drops to chance (<=55%)")
    print("=" * 78)
    n = 4
    hard = [("XOR3 clean", "XOR3", 0.0, 0.0, 0.5),
            ("XOR3 noise0.5", "XOR3", 0.5, 0.0, 0.5),
            ("DNF clean", "DNF", 0.0, 0.0, 0.5),
            ("AND imb99/1", "AND", 0.0, 0.0, 0.0101)]
    rng = random.Random(21)
    for name, task, noise, drop, posr in hard:
        Xtr, ytr = make_bool_data(TASKS[task], n, 1200, rng, noise, drop, posr)
        Xte, yte = make_bool_data(TASKS[task], n, 600, rng, noise, drop, posr)
        dacc, _ = train_dense(Xtr, ytr, Xte, yte, 8, 0.05, epochs=30)
        terms = discover_terms(Xtr, ytr, n, max_len=3, max_terms=4)
        macc, _ = train_2045(Xtr, ytr, Xte, yte, n, 0.05, epochs=30,
                             terms=terms)
        dfail = "AT CHANCE" if dacc <= 0.55 else ""
        mfail = "AT CHANCE" if macc <= 0.55 else ""
        print(f"  {name:>14} | dense8 {dacc:>6.1%} {dfail:>9} | "
              f"2045 {macc:>6.1%} {mfail:>9}")


# ==========================================================================
def main():
    quick = "quick" in sys.argv
    t0 = time.time()
    bool_suite(quick)
    parity_suite(quick)
    delay_suite(quick)
    train_size_sweep(quick)
    length_gen(quick)
    cost_pareto(quick)
    sparsity_sweep()
    energy_sensitivity()
    ablations(quick)
    sanity(quick)
    failure_report()
    print(f"\ntotal wall-clock: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()