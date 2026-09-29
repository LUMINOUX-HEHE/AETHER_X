"""
aether_seq.py -- AETHER-2045-SEQ: sequence + memory + ambiguity.

The three missing pieces are not equally hard:
  sequence : state + token -> next state = exact sequential circuit
  memory   : recall = a state register
  ambiguity: token -> DISTRIBUTION       = cannot be exact

So: keep the CORE exact, push ambiguity to a shell.

    tokens -> EXACT CORE (learned automaton) -> belief layer -> output
              sequence + memory, exact rules    handles ambiguity

The core is a LEARNED FINITE-STATE MACHINE: an n-bit state register (memory),
a transition (state,token)->state' learned by AetherC (sequence), and an
output state->bit learned by AetherC. Ambiguity runs an HMM over the exact
states using the learned transition.

Tasks: parity (1-bit state), ends11 (2-bit), mod3 (2-bit).
Run:  python aether_seq.py
"""
from __future__ import annotations

import time

import numpy as np

from aether_c import AetherCNeuron

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def bits(v, k):
    return np.array([(v >> i) & 1 for i in range(k)], dtype=np.uint8)


class AetherAutomaton:
    """Learned exact automaton: sequence = recurrence, memory = state."""

    def __init__(self, n_state, max_degree=None):
        self.n_state = int(n_state)
        nin = self.n_state + 1
        self.max_degree = nin if max_degree is None else max_degree
        self.trans = [AetherCNeuron(nin, max_degree=self.max_degree)
                      for _ in range(self.n_state)]
        self.out = AetherCNeuron(self.n_state, max_degree=self.max_degree)
        self.T = None
        self.O = None

    def fit(self, step, out, verbose=True):
        ns, nt = 1 << self.n_state, 2
        rows = []
        nxt = [[] for _ in range(self.n_state)]
        for s in range(ns):
            for t in range(nt):
                rows.append(np.concatenate([bits(s, self.n_state),
                                            bits(t, 1)]))
                ns_ = step(s, t)
                for b in range(self.n_state):
                    nxt[b].append((ns_ >> b) & 1)
        X = np.vstack(rows)
        ok = 0
        for b in range(self.n_state):
            self.trans[b].fit(X, np.array(nxt[b], dtype=np.uint8))
            ok += int(getattr(self.trans[b], "_fitted", False))
        S = np.array([bits(s, self.n_state) for s in range(ns)])
        Y = np.array([out(s) for s in range(ns)], dtype=np.uint8)
        self.out.fit(S, Y)
        ok += int(getattr(self.out, "_fitted", False))

        self.T = np.zeros((ns, nt), dtype=int)
        for s in range(ns):
            for t in range(nt):
                x = np.concatenate([bits(s, self.n_state), bits(t, 1)])[None]
                v = 0
                for b in range(self.n_state):
                    v |= (int(self.trans[b].predict(x)[0]) << b)
                self.T[s, t] = v
        self.O = np.array([int(self.out.predict(
            bits(s, self.n_state)[None])[0]) for s in range(ns)])
        if verbose:
            print(f"    learned: trans={ok-1 if ok else 0}/"
                  f"{self.n_state} out={self.out._fitted}")
        return self

    def predict_seq(self, toks):
        s, labs = 0, []
        for t in toks:
            s = self.T[s, t]
            labs.append(int(self.O[s]))
        return labs

    def belief_seq(self, obs, noise):
        ns = 1 << self.n_state
        bel = np.zeros(ns)
        bel[0] = 1.0
        labs = []
        for o in obs:
            nb = np.zeros(ns)
            for t in range(2):
                p = (1.0 - noise) if t == o else noise
                if p <= 0:
                    continue
                for s in range(ns):
                    if bel[s] > 0:
                        nb[self.T[s, t]] += bel[s] * p
            tot = nb.sum()
            bel = nb / tot if tot > 0 else nb
            p1 = sum(bel[s] for s in range(ns) if self.O[s] == 1)
            labs.append(1 if p1 >= 0.5 else 0)
        return labs


def make_seq_data(step, out, L, n_seq, seed):
    rng = np.random.RandomState(seed)
    seqs, labs = [], []
    for _ in range(n_seq):
        toks = rng.randint(0, 2, L)
        s, ls = 0, []
        for t in toks:
            s = step(s, t)
            ls.append(out(s))
        seqs.append(toks)
        labs.append(ls)
    return seqs, labs


TASKS = {
    "parity": dict(n_state=1, deg=2,
                   step=lambda s, t: s ^ t, out=lambda s: s),
    "ends11": dict(n_state=2, deg=3,
                   step=lambda s, t: (t | ((s & 1) << 1)),
                   out=lambda s: 1 if s == 3 else 0),
    "mod3": dict(n_state=2, deg=3,
                 step=lambda s, t: (s + t) % 3,
                 out=lambda s: 1 if s == 2 else 0),
}


def flat_acc(pred, true):
    return float(np.mean(np.array(pred).ravel() == np.array(true).ravel()))


def main():
    print("=" * 74)
    print("AETHER-2045-SEQ: sequence + memory + ambiguity")
    print("=" * 74)
    L, NTE = 10, 400
    for name, spec in TASKS.items():
        print(f"\nTASK: {name}  (L={L}, state={spec['n_state']} bits)")
        te_s, te_y = make_seq_data(spec["step"], spec["out"], L, NTE, 1)
        t0 = time.perf_counter()
        aut = AetherAutomaton(spec["n_state"],
                              max_degree=spec["deg"]).fit(
            spec["step"], spec["out"])
        preds = [aut.predict_seq(s) for s in te_s]
        acc = flat_acc(preds, te_y)
        print(f"    AETHER automaton : per-step acc={acc:.3f}  "
              f"({time.perf_counter()-t0:.3f}s)")

        rng = np.random.RandomState(2)
        obs = []
        for s in te_s:
            o = s.copy()
            o[rng.rand(len(o)) < 0.10] ^= 1
            obs.append(o)
        ex = [aut.predict_seq(o) for o in obs]
        be = [aut.belief_seq(o, 0.10) for o in obs]
        print(f"    noisy 10%: exact={flat_acc(ex, te_y):.3f}  "
              f"belief={flat_acc(be, te_y):.3f}")

    print("\n" + "=" * 74)
    print("VERDICT")
    print("=" * 74)
    print("""
  SEQUENCE : learned finite-state machine; recurrence gives order.
  MEMORY   : the state register; O(state bits), no attention.
  AMBIGUITY: a belief layer runs an HMM over the EXACT states, so noise is
             resolved probabilistically while the logic stays exact.

  This is the 2045 split at model level:
      exact core (sequence+memory+logic) + statistical shell (ambiguity).

  Frontier: the state count is given here. DISCOVERING the state partition
  from raw labels is automata learning -- the open step to make it general.
""")


if __name__ == "__main__":
    main()