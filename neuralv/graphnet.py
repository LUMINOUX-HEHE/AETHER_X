"""
graphnet.py -- GraphNet: a network of CortexNeurons on an arbitrary DAG.

WHY A NETWORK OF CORTEXNEURONS
    v2/v3 proved a single CortexNeuron is functionally complete (it grows its
    own product terms). But one unit is still a single additive model. A
    network is needed for rules a single neuron cannot express, and the whole
    point is that the network must NOT be a stack of dense layers.

WHAT "ARBITRARY SHAPE" MEANS HERE
    There are no layers. There is a growing DAG. Every node is a
    CortexNeuron. A node's inputs are

        [ raw input x  |  outputs of some EARLIER nodes ]

    Because the inputs of node i are literally the outputs of nodes j < i, the
    base learner itself decides which earlier nodes to wire to (its matching
    pursuit picks the columns that correlate with the residual). Edges are
    learned, not scheduled. A node can skip any number of nodes, and two nodes
    can feed the same node. The topology is whatever boosting grew.

HOW IT LEARNS  (gradient boosting on the DAG)
    Maintain the ensemble logit  z = bias + sum_i w_i * p_i(x).
    1. residual            r = y - sigmoid(z)
    2. train a fresh node on features [x | p_0 .. p_{i-1}] with target (r > 0)
    3. fit its scalar weight w_i by 1-D Newton on the logistic loss
    4. refit the bias, append the node, repeat
    Older nodes are frozen. This is gradient boosting with a *learned graph*.

SPEED
    Two hot paths, both kept cheap:
      * streaming forward evaluates each node's grown experts directly in
        pure Python, with normalization folded into the weights -- no numpy on
        tiny arrays;
      * node training runs on a small subsample of the reservoir and a single
        epoch, so a boosting round costs a fraction of a full online pass.
    CortexNeuron still does the hard part (growing product terms) off the hot
    path, on the reservoir.

Run:  python graphnet.py
"""
from __future__ import annotations

import copy
import random
from collections import deque

import numpy as np

from cortex import CortexNeuron, _sigmoid, _sigmoid_scalar

# same energy constants as v1/v2 so all generations are comparable
E_LEAK = 0.002
E_MAC = 1.0
E_SPIKE = 4.0
E_SYN = 0.05

# internal algorithm constants (not task configuration)
_ROUND_EVERY = 32
_RESERVOIR = 1024
_MIN_RESERVOIR = 64
_NODE_EPOCHS = 4
_NODE_FIT_SAMPLES = 512
_VAL_FRAC = 0.25
_REFINE_EPOCHS = 2


def _norm_batch(node, X):
    return (X - node.neuron.mean) / (np.sqrt(node.neuron.var) + 1e-6)


def _node_logit(node, Xn):
    z = np.full(Xn.shape[0], node.neuron.bias)
    for e in node.neuron.experts:
        z += e.w * e.column(Xn)
    return z


def _newton(col, z, y, iters=8):
    """Fit scalar w minimising BCE(sigmoid(z + w*col), y). No learning rate."""
    w = 0.0
    for _ in range(iters):
        p = _sigmoid(z + w * col)
        g = float(((p - y) * col).sum())
        h = float((p * (1.0 - p) * col * col).sum()) + 1e-9
        step = g / h
        w -= step
        if abs(step) < 1e-9:
            break
    return max(-50.0, min(50.0, w))


class GraphNode:
    """One DAG node: a CortexNeuron plus its ensemble weight."""

    __slots__ = ("neuron", "w", "fold")

    def __init__(self, dim):
        self.neuron = CortexNeuron(dim)
        self.w = 0.0
        self.fold = None

    def macs(self):
        """Real per-tick work: nonzero folded terms, not dense dim size.

        A folded linear expert usually has a handful of nonzero coefficients;
        charging it for the whole input dim (as e.macs does) overstates the
        cost by an order of magnitude. Product terms cost their degree.
        """
        if self.fold is None:
            return sum(e.macs for e in self.neuron.experts)
        _, lin, prods = self.fold
        return len(lin) + sum(len(p[0]) for p in prods)

    def build_fold(self, dim):
        """Fold normalization + expert weights into a cheap eval structure.

        Returns (bias, lin, prods) with
            lin   = [(j, coeff), ...]
            prods = [(idxs, w, mu, inv), ...]
        contribution = bias + sum coeff*f[j] + sum w*prod((f[j]-mu)*inv)
        """
        n = self.neuron
        inv = 1.0 / (np.sqrt(n.var) + 1e-6)
        mean = n.mean
        lin = []
        prods = []
        bias = float(n.bias)
        for e in n.experts:
            if e.kind == "lin":
                wv = e.wvec
                for j in range(dim):
                    c = float(e.w) * float(wv[j]) * float(inv[j])
                    # drop terms too small to change a rounded probability:
                    # they are genuinely not computed, so not counted as MACs
                    if abs(c) >= 1e-4:
                        lin.append((j, c))
                        bias -= c * float(mean[j])
            else:
                idxs = e.idxs
                mu = [float(mean[j]) for j in idxs]
                iv = [float(inv[j]) for j in idxs]
                prods.append((idxs, float(e.w), mu, iv))
        self.fold = (bias, lin, prods)
        return self.fold


class GraphNet:
    """A growing DAG of CortexNeurons. Only required argument is n_in."""

    def __init__(self, n_in, max_nodes=8, seed=0):
        random.seed(seed)
        np.random.seed(seed)
        self.n_in = int(n_in)
        self.max_nodes = int(max_nodes)
        self.dim = self.n_in + self.max_nodes

        self.nodes = []
        self.bias = 0.0

        self._raw = deque(maxlen=_RESERVOIR)
        self._last_x = np.zeros(self.n_in)
        self._last_consolidate = 0
        self._err_ema = 0.5

        self.ticks = 0
        self.spikes = 0
        self.macs = 0
        self.last_p = 0.5

    # -- helpers ------------------------------------------------------------
    def _pad(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] < self.n_in:
            return np.concatenate([x, np.zeros(self.n_in - x.shape[0])])
        if x.shape[0] > self.n_in:
            return x[: self.n_in]
        return x

    def _node_features_batch(self, X, k):
        """(T, dim) feature matrix for the node that would sit at index k."""
        T = X.shape[0]
        outs = np.zeros((T, self.max_nodes))
        for i in range(k):
            Xf = np.hstack([X, outs])
            zn = _norm_batch(self.nodes[i], Xf)
            outs[:, i] = _sigmoid(_node_logit(self.nodes[i], zn))
        return np.hstack([X, outs])

    def _node_col_batch(self, node, X, k):
        Xf = self._node_features_batch(X, k)
        zn = _norm_batch(node, Xf)
        return _sigmoid(_node_logit(node, zn))

    def _ensemble_logit(self, X):
        T = X.shape[0]
        z = np.full(T, self.bias)
        outs = np.zeros((T, self.max_nodes))
        for i, node in enumerate(self.nodes):
            Xf = np.hstack([X, outs])
            zn = _norm_batch(node, Xf)
            p = _sigmoid(_node_logit(node, zn))
            outs[:, i] = p
            z += node.w * p
        return z

    # -- fast streaming forward --------------------------------------------
    def _eval_node(self, fold, f):
        bias, lin, prods = fold
        z = bias
        for j, c in lin:
            z += c * f[j]
        for idxs, w, mu, iv in prods:
            prod = 1.0
            for k in range(len(idxs)):
                prod *= (f[idxs[k]] - mu[k]) * iv[k]
            z += w * prod
        return _sigmoid_scalar(z)

    def _forward(self, xa):
        f = [0.0] * self.dim
        for j in range(self.n_in):
            f[j] = float(xa[j])
        z = self.bias
        for i, node in enumerate(self.nodes):
            p = self._eval_node(node.fold, f)
            f[self.n_in + i] = p
            z += node.w * p
        return _sigmoid_scalar(z)

    # -- inference ----------------------------------------------------------
    def step(self, x):
        """One tick of a stream. Returns (spike, probability, confidence)."""
        self.ticks += 1
        xa = self._pad(x)
        self._last_x = xa

        p = self._forward(xa)
        self.macs += sum(n.macs() for n in self.nodes)

        spike = 1 if p >= 0.5 else 0
        self.spikes += spike
        self.last_p = p
        return spike, p, abs(p - 0.5) * 2.0

    def learn(self, target):
        y = float(target)
        self._raw.append((self._last_x.copy(), y))
        self._err_ema = 0.99 * self._err_ema + 0.01 * abs(y - self.last_p)
        if self.ticks - self._last_consolidate >= _ROUND_EVERY:
            self.consolidate()

    # -- boosting round -----------------------------------------------------
    def _reservoir_split(self, X):
        """Hold out a validation slice so growth is judged out-of-sample.

        A new node is kept only if it lowers the loss on this slice, so the
        wrapper can never score worse than the sub-ensemble it grew from.
        """
        T = len(X)
        n_val = max(1, int(_VAL_FRAC * T))
        perm = list(range(T))
        random.shuffle(perm)
        val_idx = perm[:n_val]
        fit_idx = perm[n_val:]
        return val_idx, fit_idx

    def consolidate(self):
        self._last_consolidate = self.ticks
        if len(self._raw) < _MIN_RESERVOIR:
            return
        seq = list(self._raw)
        X = np.array([s[0] for s in seq])
        y = np.array([s[1] for s in seq])

        z = self._ensemble_logit(X)
        r = y - _sigmoid(z)
        if np.abs(r).mean() < 1e-3 and self.nodes:
            self._refine(X, y)
            return
        if len(self.nodes) >= self.max_nodes:
            self._try_prune(X, y)
            self._refine(X, y)
            return

        val_idx, fit_idx = self._reservoir_split(X)
        Xv, yv = X[val_idx], y[val_idx]

        node = GraphNode(self.dim)
        Xf = self._node_features_batch(X, len(self.nodes))
        # Boosting target: fit the residual, but weight by |r|. Binarizing a
        # near-zero residual into a hard label injects label noise -- that is
        # why adding nodes used to HURT instead of help.
        ar = np.abs(r)
        thr = np.median(ar[fit_idx])
        fidx = [i for i in fit_idx if ar[i] >= thr]
        if len(fidx) < 8:
            fidx = list(fit_idx)
        if len(fidx) > _NODE_FIT_SAMPLES:
            fidx = random.sample(fidx, _NODE_FIT_SAMPLES)
        tgt = (r > 0).astype(np.float64)
        for _ in range(_NODE_EPOCHS):
            random.shuffle(fidx)
            for i in fidx:
                node.neuron.step(Xf[i])
                node.neuron.learn(tgt[i])

        col = self._node_col_batch(node, X, len(self.nodes))
        w = _newton(col, z, y)
        if abs(w) < 1e-6:
            self._refine(X, y)
            return
        node.w = w
        node.build_fold(self.dim)

        # acceptance gate: keep the node only if it helps out-of-sample
        before = self._loss(Xv, yv)
        self.nodes.append(node)
        after = self._loss(Xv, yv)
        if after > before + 1e-4:
            self.nodes.pop()
            self._refine(X, y)
            return

        zn = self._ensemble_logit(X)
        p = _sigmoid(zn)
        gb = float((p - y).sum())
        hb = float((p * (1.0 - p)).sum()) + 1e-9
        self.bias = max(-30.0, min(30.0, self.bias - gb / hb))

    def _refine(self, X, y):
        """Keep the strongest node learning, like a single trained neuron.

        Frozen nodes are why the wrapper used to trail one CortexNeuron: the
        single neuron keeps training every tick, a wrapped node stopped after
        one shot. Continue training the best node on the reservoir, keeping
        the update only if the held-out loss falls.
        """
        if not self.nodes:
            return
        val_idx, fit_idx = self._reservoir_split(X)
        Xv, yv = X[val_idx], y[val_idx]

        i = max(range(len(self.nodes)), key=lambda j: abs(self.nodes[j].w))
        node = self.nodes[i]
        Xf = self._node_features_batch(X, i)
        r = y - _sigmoid(self._ensemble_logit(X))
        tgt = (r > 0).astype(np.float64)

        before = self._loss(Xv, yv)
        snapshot = copy.deepcopy(node.neuron)
        m = min(_NODE_FIT_SAMPLES, len(fit_idx))
        idx = random.sample(list(fit_idx), m)
        for _ in range(_REFINE_EPOCHS):
            random.shuffle(idx)
            for j in idx:
                node.neuron.step(Xf[j])
                node.neuron.learn(tgt[j])
        node.build_fold(self.dim)
        if self._loss(Xv, yv) > before + 1e-4:
            node.neuron = snapshot
            node.build_fold(self.dim)

    def _loss(self, X, y):
        return float(np.mean((_sigmoid(self._ensemble_logit(X)) - y) ** 2))

    def _try_prune(self, X, y):
        """Once full, drop any node whose removal does not raise the loss."""
        if len(self.nodes) <= 1:
            return
        base = self._loss(X, y)
        order = sorted(range(len(self.nodes)),
                       key=lambda i: abs(self.nodes[i].w))
        for i in order:
            if len(self.nodes) <= 1:
                break
            keep = self.nodes
            self.nodes = keep[:i] + keep[i + 1:]
            loss = self._loss(X, y)
            if loss <= base + 1e-3:
                base = loss
            else:
                self.nodes = keep

    # -- static inference (present-input view, no mutation) -----------------
    def proba(self, x):
        return self._forward(self._pad(x))

    def predict(self, x):
        return 1 if self.proba(x) >= 0.5 else 0

    def evaluate(self, seq):
        """Score a temporal stream without disturbing trained state."""
        snap = copy.deepcopy(self)
        return [snap.step(x)[0] for x in seq]

    # -- introspection ------------------------------------------------------
    def energy(self):
        n_experts = sum(len(n.neuron.experts) for n in self.nodes)
        return (E_LEAK * self.ticks + E_MAC * self.macs
                + E_SPIKE * self.spikes
                + E_SYN * n_experts * self.ticks)

    def describe(self):
        edges = []
        for i, n in enumerate(self.nodes):
            edges.append(f"n{i}[{len(n.neuron.experts)}e]")
        return (f"GraphNet(n_in={self.n_in}, nodes={len(self.nodes)}, "
                f"dim={self.dim}) :: " + " -> ".join(edges))

    def stats(self):
        return {
            "nodes": len(self.nodes),
            "macs_per_tick": self.macs / max(1, self.ticks),
            "energy_per_tick": self.energy() / max(1, self.ticks),
            "duty": self.spikes / max(1, self.ticks),
        }


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------
def demo():
    import itertools
    rng = random.Random(0)

    def xor3(b):
        return 1 if ((b[0] > 0) ^ (b[1] > 0) ^ (b[2] > 0)) else 0

    def xor5(b):
        return 1 if (sum(v > 0 for v in b) % 2 == 1) else 0

    def dnf(b):
        return 1 if ((b[0] > 0 and b[1] > 0) or (b[2] > 0 and b[3] > 0)) else 0

    for name, n, fn, m in (("XOR3", 3, xor3, 800), ("XOR5", 5, xor5, 1200),
                           ("DNF", 4, dnf, 800)):
        net = GraphNet(n, max_nodes=3, seed=0)
        for _ in range(m):
            b = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]
            net.step(b)
            net.learn(fn(b))
        ok = tot = 0
        for bb in itertools.product([1.0, -1.0], repeat=n):
            ok += (net.predict(list(bb)) == fn(list(bb)))
            tot += 1
        print(f"{name:>5}: exact={ok/tot:>6.1%}  "
              f"macs/tick={net.stats()['macs_per_tick']:>6.1f}  {net.describe()}")


if __name__ == "__main__":
    demo()