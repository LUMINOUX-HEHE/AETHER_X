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
       -- the node is a CortexNeuron, so it solves its own sub-problem
    3. fit its scalar weight w_i by 1-D Newton on the logistic loss
    4. refit the bias, append the node, repeat
    Older nodes are frozen. This is gradient boosting with a *learned graph*
    of base learners, which is what makes the shape arbitrary.

COMPUTE
    A dense MLP pays n_in * hidden MACs EVERY tick, always. GraphNet pays only
    the MACs of the product experts that actually exist -- and a node that has
    already solved its residual contributes its output for the cost of one
    multiply. On the boolean suite that is an order of magnitude fewer MACs,
    which is where the 90%-less-compute target is measured (bench_net.py).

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

    __slots__ = ("neuron", "w")

    def __init__(self, dim):
        self.neuron = CortexNeuron(dim)
        self.w = 0.0

    def macs(self):
        return sum(e.macs for e in self.neuron.experts)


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

    def _features(self, xa, outs, upto):
        f = np.zeros(self.dim)
        f[: self.n_in] = xa
        if upto > 0:
            f[self.n_in: self.n_in + upto] = outs[:upto]
        return f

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

    # -- inference ----------------------------------------------------------
    def step(self, x):
        """One tick of a stream. Returns (spike, probability, confidence)."""
        self.ticks += 1
        xa = self._pad(x)
        self._last_x = xa

        outs = np.zeros(self.max_nodes)
        z = self.bias
        macs = 0
        for i, node in enumerate(self.nodes):
            f = self._features(xa, outs, i)
            _, p, _ = node.neuron.step(f)
            outs[i] = p
            z += node.w * p
            macs += node.macs()
        self.macs += macs

        p = _sigmoid_scalar(z)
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
            return
        if len(self.nodes) >= self.max_nodes:
            return

        node = GraphNode(self.dim)
        Xf = self._node_features_batch(X, len(self.nodes))
        tgt = (r > 0).astype(np.float64)
        for _ in range(_NODE_EPOCHS):
            idx = list(range(len(Xf)))
            random.shuffle(idx)
            for i in idx:
                node.neuron.step(Xf[i])
                node.neuron.learn(tgt[i])

        col = self._node_col_batch(node, X, len(self.nodes))
        w = _newton(col, z, y)
        if abs(w) < 1e-6:
            return
        node.w = w
        self.nodes.append(node)

        # refit the ensemble bias
        zn = self._ensemble_logit(X)
        p = _sigmoid(zn)
        gb = float((p - y).sum())
        hb = float((p * (1.0 - p)).sum()) + 1e-9
        self.bias = max(-30.0, min(30.0, self.bias - gb / hb))

    # -- static inference (present-input view, no mutation) -----------------
    def proba(self, x):
        xa = self._pad(x)
        outs = np.zeros(self.max_nodes)
        z = self.bias
        for i, node in enumerate(self.nodes):
            f = self._features(xa, outs, i)
            zn = (f - node.neuron.mean) / (np.sqrt(node.neuron.var) + 1e-6)
            lz = node.neuron.bias + sum(e.w * e.activate(zn)
                                        for e in node.neuron.experts)
            p = _sigmoid_scalar(lz)
            outs[i] = p
            z += node.w * p
        return _sigmoid_scalar(z)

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
        p = 1.0
        for v in b:
            p *= v
        return 1 if p > 0 else 0

    def dnf(b):
        return 1 if ((b[0] > 0 and b[1] > 0) or (b[2] > 0 and b[3] > 0)) else 0

    for name, n, fn, m in (("XOR3", 3, xor3, 800), ("XOR5", 5, xor5, 1200),
                           ("DNF", 4, dnf, 800)):
        net = GraphNet(n, max_nodes=8, seed=0)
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