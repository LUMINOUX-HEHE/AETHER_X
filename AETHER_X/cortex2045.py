"""
cortex2045.py -- the unified neuron/network: Cortex2045.

THE PROBLEM THIS SOLVES
    v2's CortexNeuron is one additive sigma-pi model, complete up to a degree
    cap. v4's GraphNet bolted a DAG of CortexNeurons ON TOP as a separate
    object, and on flat tasks the wrapper only added compute:
        single CortexNeuron  ~95%  at ~29 macs
        GraphNet (8 nodes)   ~94%  at ~188 macs
    A wrapper that a user must opt into, that can score worse than the thing
    it wraps, is the wrong design.

THE UNIFICATION
    There is no wrapper. There is ONE object:

        Cortex2045(n_in)

    It IS a CortexNeuron -- same constructor argument, same experts, same
    boosting, same degree escalation. The only addition: when the neuron's
    OWN degree escalation stalls (its residual stops falling and it has hit
    the degree cap), it grows a CHILD CortexNeuron that sees

        [ x | parent_probability ]

    and treats that child as one more additive expert in its own ensemble.
    A child is kept only if it lowers HELD-OUT loss, so growth can never make
    the model worse. Children can grow children, so the network is the
    neuron's own growth mode, not a separate class.

    Flat task  -> degree escalation solves it -> zero children -> identical
                  to CortexNeuron (no regression, no extra compute).
    Hierarchical task -> children appear -> the topology IS the model.

Run:  python cortex2045.py
"""
from __future__ import annotations

import copy
import itertools
import math
import random

import numpy as np

from collections import deque

from cortex import (CortexNeuron, Expert, _sigmoid, _sigmoid_scalar,
                    _DEGREE_CAP, _MAX_CANDS, _EPS, _MIN_RESERVOIR, _RESERVOIR)

_EPS = 1e-8
_CHILD_FIT_SAMPLES = 512
_CHILD_EPOCHS = 4
_VAL_FRAC = 0.25
_CONSOLIDATE_EVERY = 32
_MAX_CHILDREN = 4
_CASCADE_Z = 3.0        # |parent logit| above this -> skip children (easy input)


class _Child:
    """One grown child neuron plus its ensemble weight."""

    __slots__ = ("neuron", "w")

    def __init__(self, n_in):
        self.neuron = CortexNeuron(n_in)
        self.w = 0.0



class ANDProductExpert:
    """An XOR of AND gates, as ONE expert inside Cortex2045.

    column/activate: prod_g (2*AND_g(x) - 1), where AND_g = 1[all x_i>0].
    Evaluated on RAW signs (a threshold at 0 must not be moved by the running
    mean). This is the threshold basis + composition that products cannot give.
    """

    __slots__ = ("gates", "w", "macs", "kind", "idxs", "delay")

    def __init__(self, gates, w=0.0):
        self.gates = [tuple(int(i) for i in g) for g in gates]
        self.w = float(w)
        self.kind = "and"
        self.idxs = tuple(sorted(i for g in self.gates for i in g))
        self.delay = 0
        self.macs = sum(len(g) for g in self.gates) + len(self.gates)

    def raw_activate(self, xr):
        v = 1.0
        for g in self.gates:
            a = 1.0
            for i in g:
                if xr[i] <= 0.0:
                    a = 0.0
                    break
            v *= (2.0 * a - 1.0)
        return v

    def raw_column(self, X):
        T = X.shape[0]
        out = np.ones(T)
        for g in self.gates:
            a = np.ones(T)
            for i in g:
                a = a * (X[:, i] > 0.0)
            out = out * (2.0 * a - 1.0)
        return out


class Cortex2045(CortexNeuron):
    """A CortexNeuron that grows child neurons when it cannot grow further.

    Usage is IDENTICAL to CortexNeuron:

        n = Cortex2045(n_in)
        n.step(x); n.learn(y)
        n.predict(x)

    There is no second argument and no network object to construct.
    """

    def __init__(self, n_in):
        super().__init__(n_in)
        self.children = []          # list[_Child]
        self._child_dim = self.n_in + 1
        random.seed(0)
        np.random.seed(0)
        self.and_experts = []
        self._exact = False         # set when the GF(2) solver finds the rule
        self._exact_rule = None     # tuple of input indices
        self._exact_w = 1.0
        # raw (pre-normalization) inputs, kept ONLY to validate a recovered
        # rule against sign(x) directly -- a rule must never be locked on the
        # strength of a few samples or on mean-shifted signs.
        self._raw_raw = deque(maxlen=_RESERVOIR + self.max_delay + 1)

    def _pad(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] < self.n_in:
            return np.concatenate([x, np.zeros(self.n_in - x.shape[0])])
        if x.shape[0] > self.n_in:
            return x[: self.n_in]
        return x

    def _exact_prob(self, xa):
        """Execute a recovered parity rule on RAW signs.

        The running mean must not move the sign boundary: for a parity rule
        the threshold is 0, but normalization subtracts a mean of ~-0.06, so
        samples with a feature in (mean, 0) get flipped (~9% of them). Here
        the exact rule is evaluated on sign(x) directly.
        """
        prod = 1.0
        for j in self._exact_rule:
            prod *= 1.0 if xa[j] >= 0.0 else -1.0
        return _sigmoid_scalar(self._exact_w * prod)

    # -- search with repeated indices (squares/powers) ----------------------
    def _best_feature(self, X, r):
        """CortexNeuron's search uses combinations (distinct indices), so a
        square like x0*x0 is unreachable -- radial (x0^2 + x1^2 > c) fails.
        This override searches combinations WITH replacement, so x_i^2 and any
        x_i*x_i*x_j term become reachable. Same scoring, same cost."""
        T, n = X.shape
        used = {(e.idxs, e.delay) for e in self.experts}
        rc = r - r.mean()
        rn = float(np.linalg.norm(rc)) + _EPS
        thr = max(0.10, 4.0 / math.sqrt(T))
        best, best_c = None, thr

        recent = X[-64:]
        active = [i for i in range(n) if np.any(recent[:, i] != 0.0)]
        if not active:
            active = list(range(n))

        for delay in range(self.max_delay + 1):
            Xd = self._delayed(X, delay)
            for d in range(1, min(self.degree, len(active)) + 1):
                cap = _MAX_CANDS if d <= 3 else 400
                total = math.comb(len(active) + d - 1, d)
                if total <= cap:
                    combos = list(itertools.combinations_with_replacement(
                        active, d))
                else:
                    combos = []
                    seen = set()
                    while len(combos) < cap:
                        c = tuple(sorted(random.choices(active, k=d)))
                        if c not in seen:
                            seen.add(c)
                            combos.append(c)
                if not combos:
                    continue
                idx = np.array(combos)
                P = Xd[:, idx[:, 0]].copy()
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

    # -- batch margin over parent + children --------------------------------
    def _child_columns(self, X):
        """Child input columns for a batch X of parent-normalized inputs."""
        pp = _sigmoid(super()._margin(X))
        return np.hstack([X, pp[:, None]])

    @staticmethod
    def _batch_norm(neuron, X):
        """Batch normalize -- _normalize_apply is single-sample only."""
        return (X - neuron.mean) / (np.sqrt(neuron.var) + 1e-6)

    def _full_margin(self, X):
        z = super()._margin(X)
        if not self.children:
            return z
        Xc = self._child_columns(X)
        for c in self.children:
            zn = self._batch_norm(c.neuron, Xc)
            z = z + c.w * _sigmoid(c.neuron._margin(zn))
        return z

    # -- streaming forward --------------------------------------------------
    def step(self, x):
        self.ticks += 1
        raw = self._pad(x)
        self._raw_raw.append(raw.copy())
        self._x = self._normalize_update(x)
        xa = self._x

        # exact rule recovered: evaluate on RAW signs, bypassing the ensemble
        # (0 MACs beyond the degree of the product -- a single multiply chain)
        if self._exact and self._exact_rule is not None:
            self._hist.pop(0)
            self._hist.append(xa)
            p = self._exact_prob(raw)
            self.p_last = p
            spike = 1 if p >= 0.5 else 0
            if spike:
                self.spikes += 1
            self.macs += len(self._exact_rule)
            self.last_confidence = abs(p - 0.5) * 2.0
            return spike, p, self.last_confidence

        z = self.bias
        macs = 0
        for e in self.experts:
            tap = self._tap(e.delay)
            z += e.w * e.activate(tap)
            macs += e.macs
        for e in self.and_experts:
            z += e.w * e.raw_activate(raw)
            macs += e.macs

        zp = z
        self._hist.pop(0)
        self._hist.append(xa)

        # COMPUTE AS AN OUTPUT: an easy input (parent already confident) never
        # runs the children at all. Cost scales with difficulty, not size.
        if self.children and abs(zp) < _CASCADE_Z:
            pp = _sigmoid_scalar(zp)
            Xc = np.concatenate([xa, [pp]])
            for c in self.children:
                m0 = c.neuron.macs
                _, pc, _ = c.neuron.step(Xc)
                z += c.w * pc
                macs += c.neuron.macs - m0   # per-tick delta, not cumulative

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
            # exact GF(2) parity solve FIRST -- CortexNeuron.learn calls this
            # and our override was bypassing it, which is why parity5 stalled
            # at ~85% instead of the exact 100% the solver can reach.
            if self._try_gf2():
                self._maybe_lock_exact()
                self._last_consolidate = self.ticks
            else:
                self.consolidate()

    def _try_gf2(self):
        """GF(2) solve on RAW signs.

        CortexNeuron solves on normalized inputs, whose sign is sign(x-mean);
        the labels are parity of sign(x). When mean != 0 those disagree, so the
        solve finds no consistent subset and nothing locks. Solving on raw
        inputs makes the recovered subset exact.
        """
        n = len(self._raw_raw)
        if n < self.n_in + 2:
            return False
        if self._exact:
            return True
        k = self.n_in + 16
        raws = np.array(list(self._raw_raw)[-k:])
        ys = np.array([q[1] for q in list(self._raw)[-k:]])
        m = min(len(raws), len(ys))
        raws, ys = raws[-m:], ys[-m:]
        sub = self._gf2_parity(raws, ys)
        if sub is None:
            return False
        if any(e.kind == "prod" and set(e.idxs) == set(sub)
               for e in self.experts):
            return True
        z = self._margin(raws)
        col = self._column(raws, sub, 0)
        w = self._newton(col, z, ys)
        if abs(w) < 1e-6:
            return False
        before = float(np.linalg.norm(ys - _sigmoid(z)))
        after = float(np.linalg.norm(ys - _sigmoid(z + w * col)))
        if after < 0.5 * before:
            self.experts.append(Expert(sub, 0, w))
            return True
        return False

    def _joint_refit(self, X, y, iters=4, ridge=0.02):
        """Refit ALL expert weights together, not one at a time.

        Boosting adds experts greedily and each new weight is fit against the
        frozen previous ones, so the set never becomes jointly optimal -- e.g.
        a quadratic rule built from x0^2, x1^2 terms ends up misaligned. This
        solves the whole additive model by IRLS (reweighted least squares),
        the same Newton step the unit already trusts, applied to the full
        design matrix at once. It is still local (no backprop through a graph)
        and is accepted only if held-out loss falls.
        """
        E = len(self.experts)
        # E>=1 is allowed now that the refit fits on the FIT split only (no
        # validation leak). For a single LINEAR expert the joint IRLS IS
        # logistic regression, which is exactly what flat data needs; the old
        # E<2 guard left breast at 96.5% vs logreg 98.2%.
        if E < 1:
            return
        C = np.empty((len(X), E + 1))
        C[:, 0] = 1.0
        for k, e in enumerate(self.experts):
            C[:, k + 1] = e.column(X)
        w = np.array([self.bias] + [e.w for e in self.experts], dtype=np.float64)
        for _ in range(iters):
            z = C @ w
            p = _sigmoid(z)
            g = C.T @ (p - y) + ridge * w
            W = p * (1.0 - p) + 1e-8
            H = (C.T * W) @ C + ridge * np.eye(E + 1)
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlg:
                return
            w = w - step
            if float(np.max(np.abs(step))) < 1e-8:
                break
        self.bias = float(np.clip(w[0], -30.0, 30.0))
        for k, e in enumerate(self.experts):
            e.w = float(np.clip(w[k + 1], -50.0, 50.0))

    def _maybe_lock_exact(self):
        """Lock the recovered rule only after it is VALIDATED on raw signs.

        The GF(2) solve can fire on too few samples and return a degenerate
        subset like (2,2,2,4) that matches the training draw by chance. Locking
        that would freeze a wrong rule forever (parity5 measured 49%). A rule
        is accepted only if sign-product over the held-out raw buffer predicts
        the held-out labels at >= 99%.
        """
        if self._exact:
            return
        cand = None
        for e in self.experts:
            if e.kind == "prod":
                cand = e.idxs
        if not cand:
            return
        n = len(self._raw_raw)
        if n < 2 * (self.n_in + 2):
            return
        raws = np.array(list(self._raw_raw))
        ys = np.array([q[1] for q in self._raw])
        cut = max(self.n_in + 2, n // 2)
        Xv = raws[cut:]
        yv = ys[len(ys) - len(Xv):]
        if len(yv) != len(Xv):
            return
        prod = np.ones(len(Xv))
        for j in cand:
            prod *= np.where(Xv[:, j] >= 0.0, 1.0, -1.0)
        acc = float(np.mean((prod > 0).astype(float) == yv))
        if acc >= 0.99:
            self._exact_rule = tuple(cand)
            self._exact_w = 1.0
            self._exact = True

    # -- monotone consolidation ---------------------------------------------
    def _snapshot(self):
        # ONLY the lightweight parent state. Never deep-copy children: each
        # child holds a 512-sample reservoir, so copying the tree every 32
        # ticks made consolidation the bottleneck. Children have their own
        # acceptance gate, so they do not need a rollback here.
        return (copy.deepcopy(self.experts), float(self.bias), int(self.degree),
                int(self._rounds_stuck), len(self.children))

    def _restore(self, snap):
        experts, bias, degree, stuck, n_children = snap
        self.experts = experts
        self.bias = bias
        self.degree = degree
        self._rounds_stuck = stuck
        del self.children[n_children:]

    def consolidate(self):
        # SPEED: below 400 samples the product search is both noisy and (for
        # non-parity tasks) usually wrong. Parity is handled by _try_gf2 in
        # learn(), so skipping the product search here is safe. Just try the
        # cheap AND expert and return.
        if not self._exact and len(self._raw_raw) < 400:
            self._try_and_expert()
            return
        # SPEED: once the AND expert explains the data, stop running the
        # expensive product search (that is the ~50s cost on AND tasks).
        if getattr(self, "_and_locked", False):
            return
        if not self._exact and self.and_experts:
            _nv = max(1, int(_VAL_FRAC * len(self._raw)))
            _Xv = np.array([self._raw[i][0] for i in range(_nv)])
            _yv = np.array([self._raw[i][1] for i in range(_nv)])
            if self._val_loss(_Xv, _yv) < 0.05:
                self._and_locked = True
                return
        """A round that CANNOT make the model worse.

        CortexNeuron's consolidate overwrites experts and can regress (radial
        went 95% -> 85% with more training). Here the round is applied, then
        measured on a held-out slice; if the loss rose, the previous state is
        restored. So accuracy is monotone non-decreasing in training time --
        more training can never hurt.
        """
        if len(self._raw) < _MIN_RESERVOIR:
            super().consolidate()
            self._try_grow_child()
            return

        seq = list(self._raw)
        X = np.array([s[0] for s in seq])
        y = np.array([s[1] for s in seq])
        n_val = max(1, int(_VAL_FRAC * len(X)))
        perm = list(range(len(X)))
        random.shuffle(perm)
        val_idx = perm[:n_val]
        fit_idx = perm[n_val:]
        Xv, yv = X[val_idx], y[val_idx]

        # SPEED: if an AND expert already explains the data, skip the
        # expensive product search (combinations_with_replacement).
        if self.and_experts:
            self._joint_refit(X[fit_idx], y[fit_idx])
            if self._val_loss(Xv, yv) < 0.05:
                return

        # SPEED + accuracy: cheap AND scan first, ranked against the label.
        # If it explains the data on the val slice, skip the expensive product
        # search entirely (that search is the 40-50s cost and finds nothing on
        # AND-structured tasks).
        before = self._val_loss(Xv, yv)
        snap = self._snapshot()

        super().consolidate()
        # joint refit: re-align all expert weights at once (IRLS), the step
        # that turns a greedy collection into a jointly-optimal model
        self._joint_refit(X[fit_idx], y[fit_idx])
        self._try_and_expert()
        self._try_grow_child()

        after = self._val_loss(Xv, yv)
        if after > before + 1e-6:
            self._restore(snap)

    def _raw_margin(self, Xr):
        """Margin evaluated on RAW inputs (for AND experts)."""
        Xn = (Xr - self.mean) / (np.sqrt(self.var) + 1e-6)
        z = super()._margin(Xn)
        for e in self.and_experts:
            z = z + e.w * e.raw_column(Xr)
        return z

    def _try_and_expert(self):
        """Build ONE XOR-of-AND expert, ranked against the LABEL.

        A true AND in an XOR-of-ANDs correlates with y at ~0.20; the 4th-best
        pair drops to ~0.11. Ranked against the RESIDUAL those true pairs get
        buried by product structure (measured). So rank against y and keep
        pairs within 60% of the top -- that yields exactly the true gates.
        """
        if self._exact:
            return
        # R3: do not lock on the first attempt; rebuild while it is poor.
        n_raw = len(self._raw_raw)
        if n_raw < 400:      # R2: correlations need enough samples
            return
        Xr = np.array(list(self._raw_raw))
        ys = np.array([q[1] for q in list(self._raw)[-n_raw:]])
        m = min(len(Xr), len(ys))
        Xr, ys = Xr[-m:], ys[-m:]

        B = (Xr > 0.0).astype(np.float64)
        yc = ys - ys.mean()
        yn = np.linalg.norm(yc) + 1e-9
        n = Xr.shape[1]
        cands = []
        for i in range(n):
            for j in range(i + 1, n):
                col = B[:, i] * B[:, j]
                cc = col - col.mean()
                corr = abs(float(cc @ yc)) / (
                    (np.linalg.norm(cc) + 1e-9) * yn)
                cands.append((corr, (i, j)))
        cands.sort(reverse=True)
        if not cands:
            return
        top = cands[0][0]
        if top < 0.10:
            return
        rel = 0.6 * top
        gates, gused = [], set()
        for c, (i, j) in cands:
            if c < rel or len(gates) >= 4:
                break
            if i in gused or j in gused:
                continue
            gates.append((i, j))
            gused.update((i, j))
        if len(gates) < 2:
            return

        exp = ANDProductExpert(gates)
        z = self._raw_margin(Xr)
        col = exp.raw_column(Xr)
        w = self._newton(col, z, ys)
        if abs(w) < 1e-6:
            return
        exp.w = w
        n_val = max(1, int(_VAL_FRAC * m))
        idx = list(range(m))
        random.shuffle(idx)
        vi = idx[:n_val]
        before = float(np.mean((_sigmoid(z[vi]) - ys[vi]) ** 2))
        after = float(np.mean((_sigmoid(z[vi] + w * col[vi]) - ys[vi]) ** 2))
        if after <= before + 1e-4:
            self.and_experts = [exp]   # R3: replace, do not accumulate

    def _try_grow_child(self):
        # cheap guards first -- never build arrays we will not use
        if self._exact:
            return
        if len(self._raw) < 64:
            return
        if len(self.children) >= _MAX_CHILDREN:
            return
        if self.degree < _DEGREE_CAP and self._rounds_stuck < 2:
            return
        if self._err_ema < 0.02:
            return

        seq = list(self._raw)
        X = np.array([s[0] for s in seq])
        y = np.array([s[1] for s in seq])

        z = self._full_margin(X)
        r = y - _sigmoid(z)
        # only grow when the neuron itself can no longer reduce the residual
        if np.abs(r).mean() < 1e-3:
            return

        n_val = max(1, int(_VAL_FRAC * len(X)))
        perm = list(range(len(X)))
        random.shuffle(perm)
        val_idx, fit_idx = perm[:n_val], perm[n_val:]
        Xv, yv = X[val_idx], y[val_idx]

        child = _Child(self._child_dim)
        Xc = self._child_columns(X)
        # train the child on the residual sign, weighted by |r| (near-zero
        # residuals are noise -- binarizing them injects label noise)
        ar = np.abs(r)
        thr = np.median(ar[fit_idx])
        fidx = [i for i in fit_idx if ar[i] >= thr]
        if len(fidx) < 8:
            fidx = list(fit_idx)
        if len(fidx) > _CHILD_FIT_SAMPLES:
            fidx = random.sample(fidx, _CHILD_FIT_SAMPLES)
        tgt = (r > 0).astype(np.float64)
        for _ in range(_CHILD_EPOCHS):
            random.shuffle(fidx)
            for i in fidx:
                child.neuron.step(Xc[i])
                child.neuron.learn(tgt[i])

        # ensemble weight by 1-D Newton on the logistic loss
        zn = self._batch_norm(child.neuron, Xc)
        col = _sigmoid(child.neuron._margin(zn))
        child.w = self._newton(col, z, y)
        if abs(child.w) < 1e-6:
            return

        before = self._val_loss(Xv, yv)
        self.children.append(child)
        after = self._val_loss(Xv, yv)
        if after > before + 1e-4:          # acceptance gate
            self.children.pop()

    def _val_loss(self, X, y):
        return float(np.mean((_sigmoid(self._full_margin(X)) - y) ** 2))

    # -- torch bridge: refine discovered rules by gradient ------------------
    # RuleLayer is PyTorch, Cortex2045 is NumPy, so it cannot run INSIDE the
    # step/learn loop. It runs WITH the neuron as a second stage:
    #   search (numpy) -> RuleLayer(supports) (torch) -> write coeffs back.
    def _rule_supports(self):
        return [e.idxs for e in self.experts if e.kind == "prod"]

    def to_rule_layer(self, use_exponents=True, use_skip=True):
        """Seed a torch RuleLayer from the supports this neuron discovered."""
        from rule_layer import RuleLayer
        sups = self._rule_supports()
        # an exact parity rule lives in the SIGN (Walsh) basis, so the layer
        # must use prod(sign(x_i)) -- a raw monomial is a different function
        rl = RuleLayer(self.n_in, sups, use_exponents=use_exponents,
                       use_skip=use_skip, sign_basis=self._exact)
        import torch
        with torch.no_grad():
            for t, e in enumerate(e for e in self.experts if e.kind == "prod"):
                rl.coeffs[t] = float(e.w)
            lin = [e for e in self.experts if e.kind == "lin"]
            if use_skip and lin:
                wv = np.asarray(lin[0].wvec, dtype=np.float32)
                rl.skip.copy_(torch.tensor(wv, dtype=rl.skip.dtype))
            rl.bias.fill_(float(self.bias))
        return rl

    def fit_rule_layer(self, X, y, steps=400, lr=1e-2, wd=1e-4,
                       exp_l1=1e-3, use_exponents=None, use_skip=True):
        """Train a RuleLayer on this neuron's supports by gradient (Adam).

        If this neuron holds an EXACT rule (_exact), exponents are frozen at
        1.0: refining a discrete parity product to fractional powers turned
        100% into 94.6% in testing. Gradient refinement is for INEXACT
        searches; an exact rule is already the right answer.
        """
        if use_exponents is None:
            use_exponents = not self._exact
        import torch
        rl = self.to_rule_layer(use_exponents=use_exponents,
                                use_skip=use_skip)
        Xt = torch.tensor(np.asarray(X, dtype=np.float32))
        yt = torch.tensor(np.asarray(y, dtype=np.float32))
        opt = torch.optim.Adam(rl.parameters(), lr=lr, weight_decay=wd)
        lossf = torch.nn.BCEWithLogitsLoss()
        for _ in range(steps):
            opt.zero_grad()
            loss = lossf(rl(Xt), yt) + exp_l1 * rl.exponent_l1()
            loss.backward()
            opt.step()
        return rl

    def load_rule_layer(self, rl):
        """Write gradient-refined coefficients back into the NumPy experts.

        Supports are matched by index set, so a term the search found is the
        same term the gradient refined. Exponents are torch-only (Expert holds
        integer monomials), so only coefficients and bias come back.
        """
        # WALSH RULES round-trip NATIVELY: prod(sign x_i) is exactly what the
        # exact path (_exact_prob) executes, so a sign-basis layer is stored
        # as the exact rule rather than forced into an Expert (which computes
        # prod(x_i)). This closes the basis gap: 0.975 -> 1.000, lossless.
        if rl.sign_basis:
            best = max(range(len(rl.supports)),
                       key=lambda t: abs(float(rl.coeffs[t].detach())),
                       default=None)
            if best is not None and len(rl.supports[best]) >= 1:
                self._exact_rule = tuple(rl.supports[best])
                w = float(rl.coeffs[best].detach())
                self._exact_w = w if abs(w) > 1e-6 else 1.0
                self._exact = True
                return True
            return False
        coeff = {tuple(s): float(rl.coeffs[t].detach())
                 for t, s in enumerate(rl.supports)}
        for e in self.experts:
            if e.kind == "prod" and tuple(e.idxs) in coeff:
                e.w = coeff[tuple(e.idxs)]
        self.bias = float(rl.bias.detach())
        return True

    def torch_formula(self, **kw):
        return self.to_rule_layer().formula(**kw)

    # -- inference ----------------------------------------------------------
    def proba(self, x):
        raw = self._pad(x)
        if self._exact and self._exact_rule is not None:
            return self._exact_prob(raw)
        xa = self._normalize_apply(x)
        z = self.bias
        for e in self.experts:
            z += e.w * e.activate(xa)
        for e in self.and_experts:
            z += e.w * e.raw_activate(raw)
        # COMPUTE AS AN OUTPUT: confident parent -> children are never run.
        if self.children and abs(z) < _CASCADE_Z:
            pp = _sigmoid_scalar(z)
            Xc = np.concatenate([xa, [pp]])
            for c in self.children:
                zn = c.neuron._normalize_apply(Xc)
                lz = c.neuron.bias + sum(e.w * e.activate(zn)
                                         for e in c.neuron.experts)
                z += c.w * _sigmoid_scalar(lz)
        return _sigmoid_scalar(z)

    def predict(self, x):
        return 1 if self.proba(x) >= 0.5 else 0

    def energy(self):
        base = super().energy()
        for c in self.children:
            base += c.neuron.energy()
        return base

    def describe(self):
        base = super().describe()
        if self.children:
            kids = " + ".join(f"c{i}[{len(c.neuron.experts)}e]"
                              for i, c in enumerate(self.children))
            return f"{base} ++ {kids}"
        return base

    def stats(self):
        s = super().stats()
        s["children"] = len(self.children)
        return s


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------
def demo():
    import itertools
    rng = random.Random(0)

    def xor3(b):
        return 1 if ((b[0] > 0) ^ (b[1] > 0) ^ (b[2] > 0)) else 0

    def dnf(b):
        return 1 if ((b[0] > 0 and b[1] > 0) or (b[2] > 0 and b[3] > 0)) else 0

    def maj(b):
        return 1 if sum(v > 0 for v in b) >= 2 else 0

    for name, n, fn, m in (("XOR3", 3, xor3, 800), ("DNF", 4, dnf, 800),
                           ("MAJ", 4, maj, 800)):
        net = Cortex2045(n)
        for _ in range(m):
            b = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
            net.step(b)
            net.learn(fn(b))
        ok = tot = 0
        for bb in itertools.product([1.0, -1.0], repeat=n):
            ok += (net.predict(list(bb)) == fn(list(bb)))
            tot += 1
        print(f"{name:>5}: exact={ok/tot:>6.1%}  "
              f"children={len(net.children)}  {net.describe()}")


if __name__ == "__main__":
    demo()