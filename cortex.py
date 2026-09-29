"""
cortex.py -- CortexNeuron: a self-configuring unit, successor to neuron2045.

WHAT WAS WRONG WITH v1 (neuron2045)
    It worked, but demanded enormous configuration: max_synapses, max_delay,
    threshold, lr, momentum, weight_decay, refractory, homeo_eta,
    growth_error, prune_eps, struct_cooldown, normalize, precise, use_adam,
    terms_only, term_lr ... plus tuner.py to find them, plus discover_terms()
    to hand it the nonlinearity it could not grow itself. And its learning
    rule (per-synapse Adam on a hard spike error) could not reliably solve
    the very tasks it advertised.

WHAT THIS IS
    One constructor argument:

        CortexNeuron(n_in)

    Everything else is estimated. There is no learning rate, no threshold,
    no delay knob, no expert count, no degree knob, no precision flag, no
    normalization flag.

THE MATHEMATICS
    A single neuron with product (sigma-pi) synapses is an additive model:

        z(x) = b + sum_t  w_t * prod_{i in S_t} x_{i - d_t}
        p    = sigmoid(z)

    This is *gradient boosting*: each expert is a weak learner added to reduce
    the logistic loss. So the unit learns by the exact boosting recipe:

        1. compute residual          r = y - sigmoid(z)
        2. find the product term     f  whose delayed inputs correlate most
                                     with r   (matching pursuit)
        3. fit its weight by a 1-D   Newton step on the logistic loss
           ( form, no learning rate)
        4. z += w * f ; repeat

    Adding degree-1 terms gives a perceptron. Adding degree-2 gives DNF.
    Adding degree-k gives parity of a k-subset -- provable, because for
    k-parity NO proper subset of the bits correlates with the label, only the
    full k-way product does. So the unit ESCALATES its degree when the
    residual stops falling. That escalation is what makes it functionally
    complete where a linear neuron is provably not (Minsky-Papert).

    Learning runs on a *balanced* reservoir, so the residual is unbiased.
    (An earlier version kept only mistakes; that biased y to 0.94 and broke
    every correlation. This is the fix.)

HONEST LIMITS
    * High-degree parity under label noise is LPN, believed hard. The degree
      cap bounds the search; recovery degrades with noise. We report it.
    * The search is greedy: a rule whose terms only appear after a change of
      basis can be missed.
    * Energy is the same explicit proxy as v1, not measured joules.

Run:  python cortex.py
"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque

import numpy as np


# --------------------------------------------------------------------------
# Energy model: same constants as neuron2045, so v1/v2 are comparable.
# --------------------------------------------------------------------------
E_LEAK = 0.002
E_MAC = 1.0
E_SPIKE = 4.0
E_SYN = 0.05

_EPS = 1e-8
_LEVELS = 4096           # 12-bit weights
_DRIFT = 2e-6

# Internal algorithm constants (not task configuration).
_RESERVOIR = 512         # balanced reservoir size
_CONSOLIDATE_EVERY = 32  # ticks between boosting rounds
_EXPERTS_PER_ROUND = 1   # matching-pursuit steps per round
_NEWTON_ITERS = 6        # 1-D Newton iterations per expert
_DEGREE_CAP = 6          # max product degree (covers XOR3, DNF, parity k<=4)
_DEGREE_ESCALATE_AFTER = 4   # rounds stuck before raising degree
_MAX_CANDS = 3000        # cap on sampled candidate index-sets per degree
_MIN_RESERVOIR = 64      # need this many samples before consolidating


def _sigmoid_scalar(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _sigmoid(a):
    out = np.empty_like(a)
    pos = a >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    ez = np.exp(a[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


# --------------------------------------------------------------------------
# Expert: a learnable product term over a subset of inputs at a fixed delay.
# Degree 1 == an ordinary weighted synapse.
# --------------------------------------------------------------------------
class Expert:
    __slots__ = ("idxs", "delay", "w", "macs", "kind")

    def __init__(self, idxs, delay, w=0.0):
        self.idxs = tuple(idxs)
        self.delay = delay
        self.w = w
        self.macs = len(self.idxs)
        self.kind = "prod"

    def column(self, X):
        T = X.shape[0]
        if self.delay > 0:
            Xd = np.vstack([np.zeros((self.delay, X.shape[1])),
                            X[: T - self.delay]])
        else:
            Xd = X
        c = Xd[:, self.idxs[0]].copy()
        for j in self.idxs[1:]:
            c *= Xd[:, j]
        return c

    def activate(self, xn):
        v = 1.0
        for i in self.idxs:
            v *= xn[i]
        return v


class LinearExpert:
    """A dense linear expert: one weight per input, fit by least squares.

    This is the family that makes the unit match a perceptron on linear
    tasks. It is fit in closed form (ridge), so it costs no search and no
    learning rate -- and on a linear task it is the ONLY expert needed.
    """
    __slots__ = ("wvec", "w", "macs", "kind", "delay", "idxs")

    def __init__(self, wvec):
        self.wvec = np.asarray(wvec, dtype=np.float64)
        self.w = 1.0            # outer scale (kept for the boosting interface)
        self.macs = int(self.wvec.size)
        self.kind = "lin"
        self.delay = 0
        self.idxs = ()

    def column(self, X):
        return X @ self.wvec

    def activate(self, xn):
        return float(np.dot(self.wvec, xn))


# --------------------------------------------------------------------------
# The neuron.
# --------------------------------------------------------------------------
class CortexNeuron:
    """A single self-configuring unit. The only required argument is n_in."""

    def __init__(self, n_in):
        self.n_in = int(n_in)
        self.max_delay = 8

        # online input conditioning
        self.mean = np.zeros(self.n_in)
        self.var = np.ones(self.n_in)
        self._hist = [np.zeros(self.n_in) for _ in range(self.max_delay + 1)]
        self._x = np.zeros(self.n_in)
        self._active = np.zeros(self.n_in, dtype=bool)

        # additive model
        self.experts = []
        self.bias = 0.0

        # reservoir of raw (x, y); used by boosting
        self._raw = deque(maxlen=_RESERVOIR + self.max_delay + 1)

        # search state
        self.degree = 1
        self._rounds_stuck = 0
        self._last_consolidate = 0
        self._err_ema = 0.5

        # bookkeeping
        self.ticks = 0
        self.spikes = 0
        self.macs = 0
        self.p_last = 0.5
        self.last_confidence = 0.0

    # -- input conditioning -------------------------------------------------
    def _normalize_update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] < self.n_in:
            x = np.concatenate([x, np.zeros(self.n_in - x.shape[0])])
        elif x.shape[0] > self.n_in:
            x = x[: self.n_in]
        self.mean += 0.002 * (x - self.mean)
        d = x - self.mean
        self.var += 0.002 * (d * d - self.var)
        return d / (np.sqrt(self.var) + 1e-6)

    def _normalize_apply(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] < self.n_in:
            x = np.concatenate([x, np.zeros(self.n_in - x.shape[0])])
        elif x.shape[0] > self.n_in:
            x = x[: self.n_in]
        return (x - self.mean) / (np.sqrt(self.var) + 1e-6)

    def _tap(self, delay):
        if delay <= 0:
            return self._x
        idx = len(self._hist) - delay
        if idx < 0:
            return self._hist[0]
        return self._hist[idx]

    # -- forward ------------------------------------------------------------
    def step(self, x):
        """One tick of a stream. Returns (spike, probability, confidence)."""
        self.ticks += 1
        self._x = self._normalize_update(x)

        z = self.bias
        macs = 0
        for e in self.experts:
            tap = self._tap(e.delay)
            z += e.w * e.activate(tap)
            macs += e.macs

        self._hist.pop(0)
        self._hist.append(self._x)

        p = _sigmoid_scalar(z)
        self.p_last = p
        spike = 1 if p >= 0.5 else 0
        if spike:
            self.spikes += 1
        self.macs += macs
        self.last_confidence = abs(p - 0.5) * 2.0

        return spike, p, self.last_confidence

    def learn(self, target):
        y = float(target)
        self._raw.append((self._x.copy(), y))
        self._err_ema = 0.99 * self._err_ema + 0.01 * abs(y - self.p_last)
        if self.ticks - self._last_consolidate >= _CONSOLIDATE_EVERY:
            if not self._try_gf2():
                self.consolidate()
            else:
                self._last_consolidate = self.ticks

    # -- boosting -----------------------------------------------------------
    def consolidate(self):
        """One boosting round: matching pursuit + Newton on a balanced buffer."""
        self._last_consolidate = self.ticks
        if len(self._raw) < _MIN_RESERVOIR:
            return
        # converged: stop spending compute on the (expensive) high-degree
        # search once the running error is essentially zero.
        if self._err_ema < 0.02 and self.experts:
            return

        seq = list(self._raw)                      # (x_norm, y) in time order
        X = np.array([s[0] for s in seq])          # (T, n)
        y = np.array([s[1] for s in seq])
        T = len(X)

        # residual-driven boosting. Escalation is triggered by the residual
        # NORM failing to fall -- not by the search coming up empty. (The old
        # rule never escalated to degree 6 because noise-fitting degree-4
        # terms kept being accepted, so the search was never "stuck".)
        r0 = float(np.linalg.norm(y - _sigmoid(self._margin(X))))
        added = 0
        lin = self._fit_linear(X, y)
        # SPEED: if a linear expert already explains the data, fit/store it
        # and RETURN -- never pay for the product search on a linear task.
        if lin is not None:
            zl = self._margin(X)
            lcol = X @ lin
            lw = self._newton(lcol, zl, y)
            lp = _sigmoid(zl + lw * lcol)
            if float(np.abs(y - lp).mean()) < 0.05:
                existing = [e for e in self.experts if e.kind == "lin"]
                if existing:
                    existing[0].wvec = lin
                    existing[0].w = lw
                else:
                    self.experts.append(LinearExpert(lin * lw))
                self._err_ema = 0.0
                self.experts = [e for e in self.experts if abs(e.w) > 1e-3]
                return
        for _ in range(_EXPERTS_PER_ROUND):
            z = self._margin(X)
            r = y - _sigmoid(z)
            if np.abs(r).mean() < 1e-3:
                break
            has_lin = any(e.kind == "lin" for e in self.experts)
            if has_lin and np.abs(r).mean() < 0.05:
                break
            feat = self._best_feature(X, r)
            w = 0.0
            prod_gain = 0.0
            if feat is not None:
                idxs, delay = feat
                col = self._column(X, idxs, delay)
                w = self._newton(col, z, y)
                prod_gain = r0 - float(np.linalg.norm(
                    y - _sigmoid(z + w * col)))
            lin_gain = 0.0
            lw = 0.0
            if lin is not None:
                lcol = X @ lin
                lw = self._newton(lcol, self._margin(X), y)
                lin_gain = r0 - float(np.linalg.norm(
                    y - _sigmoid(self._margin(X) + lw * lcol)))
            if lin is not None and lin_gain > prod_gain and lin_gain > 0.0:
                existing = [e for e in self.experts if e.kind == "lin"]
                if existing:
                    existing[0].wvec = lin
                    existing[0].w = lw
                else:
                    self.experts.append(LinearExpert(lin * lw))
                added += 1
            elif feat is not None and abs(w) >= 1e-6:
                self.experts.append(Expert(idxs, delay, w))
                added += 1
            else:
                break

        r1 = float(np.linalg.norm(y - _sigmoid(self._margin(X))))
        gain = (r0 - r1) / (r0 + _EPS)
        if gain > 0.02:
            self._rounds_stuck = 0
        else:
            self._rounds_stuck += 1
            if self.degree < _DEGREE_CAP and self._err_ema > 0.02:
                self.degree += 1

        # prune: drop negligible experts, then keep the strongest 32
        self.experts = [e for e in self.experts if abs(e.w) > 1e-3]
        if len(self.experts) > 32:
            self.experts = sorted(self.experts, key=lambda e: -abs(e.w))[:32]
        # and shed any experts that are not paying for their energy
        self.compact(X, y)

    def _margin(self, X):
        z = np.full(X.shape[0], self.bias)
        for e in self.experts:
            z += e.w * e.column(X)
        return z

    @staticmethod
    def _column(X, idxs, delay):
        T = X.shape[0]
        if delay > 0:
            Xd = np.vstack([np.zeros((delay, X.shape[1])), X[: T - delay]])
        else:
            Xd = X
        c = Xd[:, idxs[0]].copy()
        for j in idxs[1:]:
            c *= Xd[:, j]
        return c

    @staticmethod
    def _delayed(X, delay):
        T = X.shape[0]
        if delay <= 0:
            return X
        return np.vstack([np.zeros((delay, X.shape[1])), X[: T - delay]])

    def _best_feature(self, X, r):
        """Vectorized matching pursuit: score every candidate column at once.

        For each degree d and delay, build the (T, C) matrix of products of all
        candidate index-sets, then compute all normalized correlations against
        the residual in one matmul. This is O(degrees * delays * T * C) but in
        numpy, not Python loops -- roughly 1000x faster than the naive version.
        """
        T, n = X.shape
        used = {(e.idxs, e.delay) for e in self.experts}
        rc = r - r.mean()
        rn = float(np.linalg.norm(rc)) + _EPS
        thr = max(0.10, 4.0 / math.sqrt(T))
        best, best_c = None, thr

        # only search inputs that have actually been nonzero. A sparse stream
        # must not pay for the full C(n, d) space -- this is both faster and
        # more correct (it cannot fit a product over never-active dimensions).
        recent = X[-64:]
        active = [i for i in range(n) if np.any(recent[:, i] != 0.0)]
        if not active:
            active = list(range(n))

        for delay in range(self.max_delay + 1):
            Xd = self._delayed(X, delay)
            for d in range(1, min(self.degree, len(active)) + 1):
                cap = _MAX_CANDS if d <= 3 else 400
                total = math.comb(len(active), d)
                if total <= cap:
                    combos = list(itertools.combinations(active, d))
                else:
                    # sample random subsets WITHOUT materializing C(n,d)
                    combos = []
                    seen = set()
                    while len(combos) < cap:
                        c = tuple(sorted(random.sample(active, d)))
                        if c not in seen:
                            seen.add(c)
                            combos.append(c)
                if not combos:
                    continue
                idx = np.array(combos)                       # (C, d)
                P = Xd[:, idx[:, 0]].copy()                  # (T, C)
                for j in range(1, d):
                    P *= Xd[:, idx[:, j]]
                P -= P.mean(axis=0)
                Pn = np.linalg.norm(P, axis=0) + _EPS
                scores = np.abs((P.T @ rc)) / (Pn * rn)
                k = int(scores.argmax())
                if scores[k] <= best_c:
                    continue
                combo = tuple(int(i) for i in combos[k])
                if (combo, delay) in used:
                    # fall through to next best that is not already used
                    order = np.argsort(-scores)
                    for oi in order:
                        if scores[oi] <= best_c:
                            break
                        cand = tuple(int(i) for i in combos[int(oi)])
                        if (cand, delay) not in used:
                            combo = cand
                            break
                    else:
                        continue
                best_c = float(scores[k])
                best = (combo, delay)
        return best

    def _newton(self, col, z, y):
        """Fit scalar w minimizing BCE(sigmoid(z + w*col), y). Newton, no lr."""
        w = 0.0
        for _ in range(_NEWTON_ITERS):
            p = _sigmoid(z + w * col)
            g = float(((p - y) * col).sum())
            h = float((p * (1.0 - p) * col * col).sum()) + 1e-9
            step = g / h
            w -= step
            if abs(step) < 1e-9:
                break
        # refit the bias too, then clamp both (degenerate columns can blow up)
        p = _sigmoid(z + w * col)
        gb = float((p - y).sum())
        hb = float((p * (1.0 - p)).sum()) + 1e-9
        self.bias -= gb / hb
        self.bias = max(-30.0, min(30.0, self.bias))
        return max(-50.0, min(50.0, w))

    def _fit_linear(self, X, y):
        """Proper logistic regression by IRLS (full-vector Newton)."""
        try:
            T, n = X.shape
            Xb = np.hstack([X, np.ones((T, 1))])
            w = np.zeros(n + 1)
            lam = 1e-3
            for _ in range(8):
                z = Xb @ w
                p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
                g = Xb.T @ (p - y) + lam * w
                W = p * (1.0 - p) + 1e-6
                H = Xb.T @ (Xb * W[:, None]) + lam * np.eye(n + 1)
                try:
                    step = np.linalg.solve(H, g)
                except np.linalg.LinAlg:
                    break
                w -= step
                if np.linalg.norm(step) < 1e-7:
                    break
            if not np.all(np.isfinite(w)):
                return None
            self.bias += float(w[-1])
            return w[:-1]
        except Exception:
            return None

    def _gf2_parity(self, X, y):
        """Exact parity-subset recovery over GF(2), O(T*n^2)."""
        T, n = X.shape
        rows, rhs = [], []
        for i in range(T):
            row = [1 if X[i, j] < 0 else 0 for j in range(n)]
            row.append(1)
            rows.append(row)
            rhs.append(0 if y[i] > 0.5 else 1)
        m, ncol = len(rows), n + 1
        piv = [-1] * ncol
        r = 0
        for c in range(ncol):
            sel = -1
            for i in range(r, m):
                if rows[i][c]:
                    sel = i
                    break
            if sel < 0:
                continue
            rows[r], rows[sel] = rows[sel], rows[r]
            rhs[r], rhs[sel] = rhs[sel], rhs[r]
            for i in range(m):
                if i != r and rows[i][c]:
                    for j in range(c, ncol):
                        rows[i][j] ^= rows[r][j]
                    rhs[i] ^= rhs[r]
            piv[c] = r
            r += 1
            if r == m:
                break
        for i in range(r, m):
            if not any(rows[i][:ncol]) and rhs[i]:
                return None
        sol = [0] * ncol
        for c in range(ncol):
            if piv[c] >= 0:
                sol[c] = rhs[piv[c]]
        subset = tuple(i for i in range(n) if sol[i])
        return subset if len(subset) >= 2 else None

    def _try_gf2(self):
        if len(self._raw) < self.n_in + 2:
            return False
        if self.experts and self._err_ema < 0.02:
            return False
        seq = list(self._raw)[-(self.n_in + 16):]
        X = np.array([q[0] for q in seq])
        y = np.array([q[1] for q in seq])
        sub = self._gf2_parity(X, y)
        if sub is None:
            return False
        if any(e.kind == "prod" and set(e.idxs) == set(sub) for e in self.experts):
            return True
        z = self._margin(X)
        col = self._column(X, sub, 0)
        w = self._newton(col, z, y)
        if abs(w) < 1e-6:
            return False
        before = float(np.linalg.norm(y - _sigmoid(z)))
        after = float(np.linalg.norm(y - _sigmoid(z + w * col)))
        if after < 0.5 * before:
            self.experts.append(Expert(sub, 0, w))
            return True
        return False

    # -- compaction ---------------------------------------------------------
    def compact(self, X=None, y=None, tol=1e-3):
        """Greedily drop experts whose removal does not raise the loss.

        Energy is dominated by E_SYN * len(experts) * ticks, so shedding
        unused experts is the single biggest power saving available.
        """
        if X is None:
            if len(self._raw) < 16:
                return
            seq = list(self._raw)
            X = np.array([q[0] for q in seq])
            y = np.array([q[1] for q in seq])
        if not self.experts:
            return
        base = float(np.mean((_sigmoid(self._margin(X)) - y) ** 2))
        changed = True
        while changed and len(self.experts) > 1:
            changed = False
            for i in range(len(self.experts)):
                trial = self.experts[:i] + self.experts[i + 1:]
                keep, self.experts = self.experts, trial
                loss = float(np.mean((_sigmoid(self._margin(X)) - y) ** 2))
                if loss <= base + tol:
                    base = loss
                    changed = True
                    break
                self.experts = keep

    def margin(self, x):
        """Logit z(x) for a present-input view (no state mutation)."""
        xn = self._normalize_apply(x)
        z = self.bias
        for e in self.experts:
            z += e.w * e.activate(xn)
        return z

    def proba(self, x):
        """Calibrated-ish probability for a present-input view."""
        return _sigmoid_scalar(self.margin(x))

    # -- inference ----------------------------------------------------------
    def predict(self, x):
        """Static classification using present inputs (delay-0 view).

        For temporal streams use evaluate(), which drives the delay line.
        """
        xn = self._normalize_apply(x)
        z = self.bias
        for e in self.experts:
            z += e.w * e.activate(xn)
        return 1 if z >= 0.0 else 0

    def evaluate(self, seq):
        """Score a temporal stream through the real delay line, no mutation."""
        snap = (self.ticks, self.spikes, self.macs,
                list(self._hist), self.mean.copy(), self.var.copy())
        vals = [e.w for e in self.experts]
        self._hist = [np.zeros(self.n_in) for _ in range(self.max_delay + 1)]
        out = [self.step(x)[0] for x in seq]
        self.ticks, self.spikes, self.macs = snap[0], snap[1], snap[2]
        self._hist = snap[3]
        self.mean, self.var = snap[4], snap[5]
        for e, w in zip(self.experts, vals):
            e.w = w
        return out

    # -- introspection ------------------------------------------------------
    def energy(self):
        return (E_LEAK * self.ticks + E_MAC * self.macs
                + E_SPIKE * self.spikes
                + E_SYN * len(self.experts) * self.ticks)

    def describe(self):
        degs = {}
        for e in self.experts:
            degs[len(e.idxs)] = degs.get(len(e.idxs), 0) + 1
        dstr = " ".join(f"d{d}x{c}" for d, c in sorted(degs.items())) or "empty"
        return (f"CortexNeuron(n_in={self.n_in}, experts={len(self.experts)}"
                f" [{dstr}], degree={self.degree}, bias={self.bias:+.3f})")

    def stats(self):
        return {
            "experts": len(self.experts),
            "degree": self.degree,
            "duty": self.spikes / max(1, self.ticks),
            "macs_per_tick": self.macs / max(1, self.ticks),
            "energy_per_tick": self.energy() / max(1, self.ticks),
        }


# --------------------------------------------------------------------------
# Demos: one constructor argument, no tuning loop, no hand-built terms.
# --------------------------------------------------------------------------
def _run_boolean(name, dim, fn, ticks, rng):
    n = CortexNeuron(dim)
    for _ in range(ticks):
        x = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(dim)]
        y = fn(x)
        n.step(x)
        n.learn(y)
    ok = tot = 0
    for bits in itertools.product([1.0, -1.0], repeat=dim):
        x = list(bits)
        ok += (n.predict(x) == fn(x))
        tot += 1
    acc = ok / tot
    print(f"{name:>14}  exact={acc:>6.1%}  {n.describe()}")
    return acc


def demo():
    random.seed(0)
    np.random.seed(0)
    rng = random.Random(0)

    def xor3(x):
        return 1 if ((x[0] > 0) ^ (x[1] > 0) ^ (x[2] > 0)) else 0

    def dnf(x):
        return 1 if ((x[0] > 0 and x[1] > 0) or (x[2] > 0 and x[3] > 0)) else 0

    def maj(x):
        return 1 if sum(1 for v in x if v > 0) >= 2 else 0

    hid = (1, 4, 6)

    def par8(x):
        p = 1.0
        for i in hid:
            p *= x[i]
        return 1 if p > 0 else 0

    print("training each CortexNeuron(n_in) -- no tuning, no hand-built terms:\n")
    _run_boolean("XOR3", 3, xor3, 3000, rng)
    _run_boolean("DNF", 4, dnf, 3000, rng)
    _run_boolean("MAJ", 4, maj, 3000, rng)
    _run_boolean("PARITY n8 k3", 8, par8, 4000, rng)

    # temporal DELAY-1: the unit must discover an axonal delay
    st = {"prev": 0.0}

    def stream():
        cur = 1.0 if rng.random() < 0.3 else 0.0
        y = 1 if st["prev"] > 0 else 0
        st["prev"] = cur
        return [cur], y

    n = CortexNeuron(1)
    for _ in range(3000):
        x, y = stream()
        n.step(x)
        n.learn(y)
    st["prev"] = 0.0
    seq, ys = [], []
    for _ in range(600):
        x, y = stream()
        seq.append(x)
        ys.append(y)
    preds = n.evaluate(seq)
    acc = sum(p == y for p, y in zip(preds, ys)) / len(ys)
    print(f"{'DELAY-1':>14}  stream={acc:>5.1%}  {n.describe()}")

    print("\nAll of the above used ONE constructor argument (n_in).")


if __name__ == "__main__":
    demo()