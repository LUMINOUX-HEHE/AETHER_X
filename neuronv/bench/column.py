"""
column.py -- GatedColumn: self-organizing column of CortexNeurons with
per-cell input gating.

WHY THE PREVIOUS VERSION FAILED
    Max-margin routing let the first cell develop a huge margin over the full
    input and monopolize every regime (cell_usage=[10676,81,81,81,81]). New
    cells could never win, so retention collapsed.

THE FIX: PER-CELL RECEPTIVE-FIELD GATING
    Each cell owns a gate g in [0,1]^n over the input dims and only ever sees
    x * g. g is learned toward the dims the cell is trained on, so a cell that
    learned XOR3 on dims 0-2 has g ~ [1,1,1,0,...]; on a later regime that
    activates dims 4-7 its gated view is zero and it cannot win.

    Routing score = |margin(x*g)| * coverage(x,g), coverage = fraction of the
    currently-active dims the gate covers.

    Growth fires immediately when NO cell covers the active region
    (coverage < cover_thr) and also on sustained wrongness inside a covered
    region. A short probation forces training into the new cell first.

THE IMPOSSIBILITY THEOREM
    If two rules assign DIFFERENT labels to the SAME x, no y=f(x) can equal
    both. Retention of contradictory rules is impossible without context. The
    fair test uses DISJOINT input blocks; the active block IS the context.

Run:  python column.py
"""
from __future__ import annotations
import itertools, random
import numpy as np
from cortex import CortexNeuron


class GatedCell:
    def __init__(self, n_in, gate_decay=0.9):
        self.n_in = int(n_in)
        self.net = CortexNeuron(self.n_in)
        self.g = np.ones(self.n_in, dtype=np.float64)
        self.gate_decay = gate_decay

    def _pad(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] < self.n_in:
            x = np.concatenate([x, np.zeros(self.n_in - x.shape[0])])
        elif x.shape[0] > self.n_in:
            x = x[: self.n_in]
        return x

    def view(self, x):
        return self._pad(x) * self.g

    def margin(self, x):
        return self.net.margin(self.view(x))

    def predict(self, x):
        return self.net.predict(self.view(x))

    def coverage(self, x):
        a = (np.abs(self._pad(x)) > 1e-9).astype(np.float64)
        s = float(a.sum())
        if s == 0.0:
            return 1.0
        return float(np.dot(a, self.g) / s)

    def update_gate(self, x):
        a = (np.abs(self._pad(x)) > 1e-9).astype(np.float64)
        self.g = self.gate_decay * self.g + (1.0 - self.gate_decay) * a

    def train(self, x, y):
        self.net.step(self.view(x))
        self.net.learn(y)
        self.update_gate(x)


class GatedColumn:
    def __init__(self, n_in, max_cells=8, cover_thr=0.6,
                 novelty_streak=15, probation=80):
        self.n_in = int(n_in)
        self.max_cells = max_cells
        self.cover_thr = cover_thr
        self.novelty_streak = novelty_streak
        self.probation = probation
        self.cells = [GatedCell(self.n_in)]
        self.err_ema = [0.0]
        self._streak = 0
        self._prob_cell = -1
        self._prob_left = 0
        self.ticks = 0
        self.growth_events = []
        self.cell_seen = [0]
        self.cell_correct = [0]

    def _route(self, x):
        # COVERAGE FIRST, margin second. A fresh cell has margin exactly 0, so
        # a pure margin*coverage score ties it with an uncovered old cell and
        # the old cell (tie-break) wins and corrupts itself. Preferring the
        # covering cell guarantees an uncovered cell can never be chosen on a
        # region it does not cover.
        best_i, best_cov, best_m, best_p = 0, -1.0, -1.0, 0
        for i, c in enumerate(self.cells):
            cov = c.coverage(x)
            signed = c.margin(x); m = abs(signed)
            if cov > best_cov + 1e-9 or (abs(cov - best_cov) <= 1e-9 and m > best_m):
                best_i, best_cov, best_m = i, cov, m
                best_p = int(signed >= 0.0)
        return best_i, best_p

    def step_learn(self, x, y):
        self.ticks += 1
        if self._prob_left > 0:
            i = self._prob_cell
            self._prob_left -= 1
            pred = self.cells[i].predict(x)
        else:
            best_cov = max(c.coverage(x) for c in self.cells)
            if best_cov < self.cover_thr and len(self.cells) < self.max_cells:
                self._grow()
                i = self._prob_cell
                self._prob_left = self.probation
                pred = self.cells[i].predict(x)
            else:
                i, pred = self._route(x)
        self.cells[i].train(x, y)
        self.cell_seen[i] += 1
        correct = (pred == y)
        if correct:
            self.cell_correct[i] += 1
        self.err_ema[i] = 0.99 * self.err_ema[i] + 0.01 * (0.0 if correct else 1.0)
        if not correct and self.cells[i].coverage(x) >= self.cover_thr:
            self._streak += 1
        else:
            self._streak = 0
        if self._streak >= self.novelty_streak and len(self.cells) < self.max_cells:
            self._grow()
            self._prob_cell = len(self.cells) - 1
            self._prob_left = self.probation
            self._streak = 0

    def _grow(self):
        if len(self.cells) >= self.max_cells:
            return
        self.cells.append(GatedCell(self.n_in))
        self.err_ema.append(0.0)
        self.cell_seen.append(0)
        self.cell_correct.append(0)
        self._prob_cell = len(self.cells) - 1
        self.growth_events.append(self.ticks)

    def predict(self, x):
        return self._route(x)[1]

    def stats(self):
        accs = [(c / s if s else 0.0) for s, c in zip(self.cell_seen, self.cell_correct)]
        return {"cells": len(self.cells), "growth_events": len(self.growth_events),
                "cell_usage": list(self.cell_seen),
                "cell_acc": [round(a, 3) for a in accs]}


def _xor3(b): return 1 if ((b[0] > 0) ^ (b[1] > 0) ^ (b[2] > 0)) else 0
def _dnf(b): return 1 if ((b[0] > 0 and b[1] > 0) or (b[2] > 0 and b[3] > 0)) else 0
def _maj(b): return 1 if sum(1 for v in b if v > 0) >= 2 else 0
_HID = (1, 4, 6)
def _par8(b):
    p = 1.0
    for i in _HID:
        p *= b[i]
    return 1 if p > 0 else 0

BLOCKS = [("XOR3", 0, 3, _xor3), ("DNF", 4, 4, _dnf),
          ("MAJ", 8, 4, _maj), ("PAR8", 12, 8, _par8)]
N_IN = 20


def _make_sample(start, width, fn, rng):
    b = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(width)]
    x = [0.0] * N_IN
    x[start:start + width] = b
    return x, fn(b)


def _exact(start, width, fn, predict):
    ok = tot = 0
    for bits in itertools.product([1.0, -1.0], repeat=width):
        x = [0.0] * N_IN
        x[start:start + width] = list(bits)
        ok += (predict(x) == fn(list(bits)))
        tot += 1
    return ok / tot


def demo():
    random.seed(0); np.random.seed(0); rng = random.Random(0)
    col = GatedColumn(n_in=N_IN)
    print("GatedColumn: four rules on DISJOINT input blocks.")
    print("No task label is ever given. Retention re-tested each phase.\n")
    seen = []
    for name, start, width, fn in BLOCKS:
        for _ in range(2500):
            x, y = _make_sample(start, width, fn, rng)
            col.step_learn(x, y)
        seen.append((name, start, width, fn))
        print(f"  after learning {name}: cells={len(col.cells)}")
        for nm, st, w, f in seen:
            print(f"      {nm:>5} retention = {_exact(st, w, f, col.predict):>6.1%}")
    print("\nPhase 2: return to XOR3 and keep streaming.")
    name, start, width, fn = BLOCKS[0]
    for _ in range(1000):
        x, y = _make_sample(start, width, fn, rng)
        col.step_learn(x, y)
    print("  final retention:")
    for nm, st, w, f in seen:
        print(f"      {nm:>5} retention = {_exact(st, w, f, col.predict):>6.1%}")
    print("\ncolumn stats:", col.stats())


if __name__ == "__main__":
    demo()
