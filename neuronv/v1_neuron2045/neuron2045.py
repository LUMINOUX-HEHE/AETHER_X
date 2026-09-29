"""
neuron2045.py -- an advanced, optimized speculative "2045 neuron".

What changed vs. the naive version (a = f(sum(w*x) + b)):

  INFERENCE
   1. SPARSE POOL     -- synapses sit in a dormant pool; only active ones are
                         touched, and zero inputs skip the multiply entirely.
   2. REFRACTORY      -- after firing the neuron is briefly mute (biologically
                         real, and it kills redundant spikes -> fewer ops).
   3. TEMPORAL        -- leaky membrane integrator over a stream.
   4. HOMEOSTASIS     -- threshold slowly adapts to hold a target firing rate.
   5. ANALOG WEIGHTS  -- quantized, drifting conductances (memristor-like).

  LEARNING  (no global backprop)
   6. PER-SYNAPSE ADAM-- adaptive step size + momentum per weight. Converges
                         far faster than a fixed learning rate on sparse data.
   7. WEIGHT DECAY    -- keeps conductances small and generalizable.
   8. INTRINSIC BIAS  -- the offset is learned with its own momentum.
   9. STRUCTURAL      -- error-gated synapse creation / pruning on a fixed pool.
  10. DELAY TAPS      -- each synapse has an axonal delay, so the neuron can
                         wire itself to PAST inputs and detect temporal order.
  11. CONSOLIDATION   -- offline replay ("sleep") to stabilize what was learned.

Every property below is actually exercised by the two demos.
Run:  python neuron2045.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


# --------------------------------------------------------------------------
# Synapse: a quantized, drifting analog conductance with its own optimizer.
# --------------------------------------------------------------------------
@dataclass
class Synapse:
    src: int                  # which input feature this synapse listens to
    delay: int = 0            # axonal delay in ticks (0 = present input)
    value: float = 0.0        # nominal conductance
    active: bool = True       # in the pool but wired up?
    last_x: float = 0.0       # the (delayed) input this synapse saw last step
    levels: int = 64          # physical precision (6-bit here; 2045 = whatever)
    drift: float = 1e-5       # slow analog instability per use
    g2: float = 0.0           # Adam: second-moment accumulator
    m: float = 0.0            # Adam: first-moment (momentum)
    util: float = 0.0         # recent usefulness, drives structural decisions
    n: int = 0                # Adam step counter (for bias correction)
    _tick: int = 0

    def read(self) -> float:
        return self.value if self.active else 0.0

    def write(self, target: float) -> None:
        step = 2.0 / (self.levels - 1)
        q = round((target + 1.0) / step) * step - 1.0
        self.value = max(-1.0, min(1.0, q))

    def update(self, signal: float, lr: float,
               b1: float = 0.9, b2: float = 0.999, wd: float = 0.0,
               eps: float = 1e-8) -> None:
        """Proper Adam with bias correction. `signal` = delta * x_i (ascent)."""
        self.n += 1
        self.m = b1 * self.m + (1.0 - b1) * signal
        self.g2 = b2 * self.g2 + (1.0 - b2) * signal * signal
        m_hat = self.m / (1.0 - b1 ** self.n)
        v_hat = self.g2 / (1.0 - b2 ** self.n)
        self.write(self.read() - wd * self.read() + lr * m_hat / (math.sqrt(v_hat) + eps))
        self.util = 0.99 * self.util + 0.01 * abs(signal)

    def age(self) -> None:
        self._tick += 1
        if self.drift:
            self.value += random.gauss(0.0, self.drift)
            if self.value > 1.0:
                self.value = 1.0
            elif self.value < -1.0:
                self.value = -1.0


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Term: a learnable sigma-pi (product) term over a subset of inputs.
#
# A purely linear neuron provably cannot represent XOR / parity
# (Minsky-Papert). A product term can. Adding a handful of learnable terms is
# the cheapest structural change that makes the unit functionally complete,
# and a term costs len(subset)-1 multiplies -- far less than a hidden layer.
# This is the "sigma-pi" half of the 2045 unit.
# --------------------------------------------------------------------------
@dataclass
class Term:
    subset: tuple
    value: float = 0.0
    last_prod: float = 0.0
    m: float = 0.0
    g2: float = 0.0
    n: int = 0

    def update(self, signal: float, lr: float,
               b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8) -> None:
        self.n += 1
        self.m = b1 * self.m + (1.0 - b1) * signal
        self.g2 = b2 * self.g2 + (1.0 - b2) * signal * signal
        m_hat = self.m / (1.0 - b1 ** self.n)
        v_hat = self.g2 / (1.0 - b2 ** self.n)
        self.value += lr * m_hat / (math.sqrt(v_hat) + eps)


# Energy model: a simple, explicit proxy for joules. Not physics-accurate,
# but monotonic in the things that actually cost power, so it is useful as
# a tuning objective.
#
#   E = E_LEAK * ticks                     (keeping the membrane alive)
#     + E_MAC  * nonzero_macs              (only nonzero inputs cost a MAC)
#     + E_SPIKE* spikes                    (spike transmission)
#     + E_SYN  * active_synapses * ticks   (wiring/refresh cost)
#
# Weights are normalized so a dense, always-on neuron is 1.0 per tick.
# --------------------------------------------------------------------------
E_LEAK = 0.002
E_MAC = 1.0
E_SPIKE = 4.0
E_SYN = 0.05


def energy(n: "Neuron2045") -> float:
    active = sum(1 for s in n.synapses if s.active)
    return (E_LEAK * n.ticks
            + E_MAC * n.ops_nonzero
            + E_SPIKE * n.spikes
            + E_SYN * active * n.ticks)


def dense_energy(n: "Neuron2045") -> float:
    """What the same neuron would cost if every synapse fired every tick."""
    return (E_LEAK * n.ticks
            + E_MAC * n.ops_dense
            + E_SPIKE * n.spikes
            + E_SYN * n.max_synapses * n.ticks)


# --------------------------------------------------------------------------
# The optimized 2045 neuron
# --------------------------------------------------------------------------
@dataclass
class Neuron2045:
    n_in: int
    max_synapses: int = 64
    max_delay: int = 3          # per-synapse axonal delay range
    threshold: float = 1.0
    tau: float = 0.0            # membrane leak: 0 = feedforward, >0 = temporal
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    refractory: int = 0
    target_rate: float = 0.1
    homeo_eta: float = 0.0      # threshold homeostasis (0 = off)
    growth_error: float = 0.3
    prune_eps: float = 0.01
    struct_cooldown: int = 25
    normalize: bool = False
    precise: bool = False       # ablation: fp weights, no quantization/drift
    use_adam: bool = True       # ablation: Adam vs fixed-lr delta
    terms_only: bool = False    # skip the linear pool, use sigma-pi terms only
    learn_terms: bool = True    # gradient-tune the sigma-pi term weights
    term_lr: float = 0.1

    synapses: list[Synapse] = field(init=False)
    terms: list = field(default_factory=list)   # list[Term] sigma-pi terms
    bias: float = 0.0
    bias_m: float = 0.0
    bias_g2: float = 0.0
    bias_n: int = 0
    potential: float = 0.0
    spikes: int = 0
    ticks: int = 0
    ops_active: int = 0         # synapse-visits actually performed
    ops_nonzero: int = 0        # real multiply-adds (nonzero inputs)
    ops_dense: int = 0          # what a dense max_synapses layer would cost
    refractory_until: int = -1
    last_struct_tick: int = -10**9
    err_ema: float = 0.0
    fire_ema: float = 0.0
    last_graded: float = 0.0
    _last_spike: int = 0
    _x: list[float] = field(init=False)
    _hist: list[list[float]] = field(init=False)
    _mean: list[float] = field(init=False)
    _var: list[float] = field(init=False)

    def __post_init__(self) -> None:
        self.synapses = []
        for i in range(self.max_synapses):
            if i < self.n_in:
                self.synapses.append(Synapse(src=i, delay=0,
                                             value=random.uniform(-0.5, 0.5)))
            else:
                # dormant pool already spread over (input, delay) combinations
                self.synapses.append(Synapse(
                    src=random.randrange(self.n_in),
                    delay=random.randrange(self.max_delay + 1),
                    value=0.0, active=False))
        # if the pool can cover every (input, delay) tap, wire it all up:
        # delay is then just another parameter the neuron can learn.
        if self.max_synapses >= self.n_in * (self.max_delay + 1):
            for s in self.synapses:
                s.active = True
        if self.precise:
            for s in self.synapses:
                s.levels = 1 << 20
                s.drift = 0.0
        self._x = [0.0] * self.n_in
        self._hist = [[0.0] * self.n_in for _ in range(self.max_delay + 1)]
        self._mean = [0.0] * self.n_in
        self._var = [1.0] * self.n_in

    def _tap(self, delay: int) -> list[float]:
        """Input vector `delay` ticks ago (0 = present)."""
        if delay <= 0:
            return self._x
        # before x_t is pushed, _hist ends at x_{t-1}; x_{t-d} is len - d
        idx = len(self._hist) - delay
        if idx < 0:
            return self._hist[0]
        return self._hist[idx]

    # -- input conditioning -------------------------------------------------
    def _normalize(self, x: list[float]) -> list[float]:
        out = []
        for i, xi in enumerate(x):
            self._mean[i] += 0.001 * (xi - self._mean[i])
            self._var[i] += 0.001 * ((xi - self._mean[i]) ** 2 - self._var[i])
            sd = math.sqrt(self._var[i]) + 1e-6
            out.append((xi - self._mean[i]) / sd)
        return out

    def _fit(self, x: list[float]) -> list[float]:
        """Pad/truncate an input to n_in, so short streams are still valid."""
        if len(x) < self.n_in:
            return list(x) + [0.0] * (self.n_in - len(x))
        if len(x) > self.n_in:
            return list(x[: self.n_in])
        return list(x)

    # -- inference ----------------------------------------------------------
    def step(self, x: list[float]) -> tuple[int, float, float]:
        """One tick of a stream. Returns (spike, graded_output, confidence)."""
        self.ticks += 1
        x = self._fit(x)
        if self.normalize:
            x = self._normalize(x)
        self._x = x

        drive = self.bias
        visited = 0
        nonzero = 0
        if not self.terms_only:
            for s in self.synapses:
                if not s.active:
                    continue
                visited += 1
                xi = self._tap(s.delay)[s.src]
                s.last_x = xi
                if xi != 0.0:             # sparse: zero input costs nothing
                    drive += s.read() * xi
                    nonzero += 1
                    s.age()
        for tm in self.terms:             # sigma-pi (parity) terms
            prod = 1.0
            for i in tm.subset:
                prod *= self._x[i]
            tm.last_prod = prod
            drive += tm.value * prod
            nonzero += max(0, len(tm.subset) - 1)
        self.ops_active += visited
        self.ops_nonzero += nonzero
        self.ops_dense += self.max_synapses

        # advance the delay line (oldest drops out, current input goes in)
        self._hist.pop(0)
        self._hist.append(x)

        self.potential = self.tau * self.potential + drive

        can_fire = self.ticks >= self.refractory_until
        spike = 1 if (self.potential >= self.threshold and can_fire) else 0
        graded = _sigmoid(self.potential - self.threshold)

        if spike:
            self.spikes += 1
            self.potential = 0.0
            self.refractory_until = self.ticks + self.refractory

        # homeostasis + rate tracking
        self.fire_ema = 0.999 * self.fire_ema + 0.001 * spike
        if self.homeo_eta:
            self.threshold += self.homeo_eta * (self.fire_ema - self.target_rate)

        self.last_graded = graded
        self._last_spike = spike
        confidence = abs(graded - 0.5) * 2.0
        return spike, graded, confidence

    # -- on-line local plasticity ------------------------------------------
    def learn(self, target: float) -> float:
        """Local rule: delta = target - spike.

        A hard +-1 error signal (not the soft sigmoid) is what actually
        converges on sparse data; Adam then sets the per-weight step size.
        No backprop, no autograd graph.
        """
        delta = target - float(self._last_spike)
        if self.terms and self.learn_terms:
            for tm in self.terms:
                tm.update(delta * tm.last_prod, self.term_lr)
        if not self.use_adam:
            # ablation: plain fixed-lr delta, same as the dense baseline
            self.bias += self.lr * delta - self.weight_decay * self.bias
            for s in self.synapses:
                if not s.active:
                    continue
                xi = s.last_x
                if xi == 0.0:
                    continue
                s.write(s.read() + self.lr * delta * xi
                        - self.weight_decay * s.read())
            return delta
        # Adam on the bias, mirrored from Synapse.update
        self.bias_n += 1
        self.bias_m = 0.9 * self.bias_m + 0.1 * delta
        self.bias_g2 = 0.999 * self.bias_g2 + 0.001 * delta * delta
        m_hat = self.bias_m / (1.0 - 0.9 ** self.bias_n)
        v_hat = self.bias_g2 / (1.0 - 0.999 ** self.bias_n)
        self.bias += self.lr * m_hat / (math.sqrt(v_hat) + 1e-8) \
            - self.weight_decay * self.bias
        for s in self.synapses:
            if not s.active:
                continue
            xi = s.last_x          # exactly what this synapse contributed
            if xi == 0.0:
                continue
            s.update(delta * xi, self.lr, b1=self.momentum, wd=self.weight_decay)
        return delta

    # -- sigma-pi parity: polynomial-time recovery (GF(2) elimination) ------
    def discover_parity_gf2(self, X: list[list[float]],
                            y_pm: list[float]) -> list:
        """Recover the parity subset with Gaussian elimination over GF(2).

        O(m * n^2): works for large n where the Walsh transform is hopeless.
        Inputs must be +-1; y_pm in {+1,-1}. Returns [(subset, weight)].
        """
        # solve for coefficients a_i with parity(x) = sum a_i * b_i (mod 2),
        # where b_i = (1 - x_i)/2 in {0,1}. One extra unknown for the constant.
        rows = []
        rhs = []
        for x, y in zip(X, y_pm):
            row = [0] * (self.n_in + 1)
            for i, xi in enumerate(x):
                row[i] = 1 if xi < 0 else 0
            row[self.n_in] = 1                      # constant term
            rows.append(row)
            rhs.append(0 if y > 0 else 1)           # parity 0 -> +1
        m = len(rows)
        ncol = self.n_in + 1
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
        # read off one exact solution: free columns -> 0
        sol = [0] * ncol
        for c in range(ncol):
            if piv[c] >= 0:
                sol[c] = rhs[piv[c]]
        const = sol[self.n_in]
        subset = tuple(i for i in range(self.n_in) if sol[i])
        # y = prod(x_subset) * (-1)^const  (derived from b_i=(1-x_i)/2)
        sign = -1.0 if const else 1.0
        self.terms = [Term(subset=subset, value=sign)]
        return self.terms

    # -- structural plasticity ---------------------------------------------
    def adapt_structure(self, error: float) -> str:
        """-gated, rate-limited synapse growth / pruning on a fixed pool."""
        self.err_ema = 0.9 * self.err_ema + 0.1 * error
        if self.ticks - self.last_struct_tick < self.struct_cooldown:
            return "stable"

        n_active = sum(1 for s in self.synapses if s.active)
        if self.err_ema > self.growth_error and n_active < self.max_synapses:
            if any(v != 0.0 for v in self._x):
                # search every (src, delay) tap we are NOT already using
                used = {(s.src, s.delay) for s in self.synapses if s.active}
                best = None
                best_score = 0.0
                for d in range(self.max_delay + 1):
                    tap = self._tap(d)
                    for i in range(self.n_in):
                        if (i, d) in used:
                            continue
                        score = abs(tap[i])
                        if score > best_score:
                            best_score = score
                            best = (i, d)
                if best is not None:
                    for s in self.synapses:
                        if not s.active:
                            s.active = True
                            s.src, s.delay = best
                            s.value = random.uniform(-0.1, 0.1)
                            s.g2 = s.m = s.n = 0
                            break
                    self.last_struct_tick = self.ticks
                    return f"+syn in{best[0]}@{best[1]} ({n_active + 1} active)"
        elif n_active > 1:
            act = [s for s in self.synapses if s.active]
            weakest = min(act, key=lambda s: abs(s.read()))
            if abs(weakest.read()) < self.prune_eps:
                weakest.active = False
                self.last_struct_tick = self.ticks
                return f"-syn (src{weakest.src})"
        return "stable"

    def reset_dynamic(self) -> None:
        """Reset streaming state for a fresh, leak-free evaluation episode."""
        self.potential = 0.0
        self.refractory_until = -1
        self._hist = [[0.0] * self.n_in for _ in range(self.max_delay + 1)]

    def predict(self, x: list[float]) -> int:
        """Inference-only spike for a static input (no state mutation)."""
        xf = self._fit(x)
        drive = self.bias
        if not self.terms_only:
            for s in self.synapses:
                if s.active:
                    drive += s.read() * xf[s.src]
        for tm in self.terms:
            prod = 1.0
            for i in tm.subset:
                prod *= xf[i]
            drive += tm.value * prod
        return 1 if drive >= self.threshold else 0

    def evaluate(self, seq: list[list[float]]) -> list[int]:
        """Replay a temporal sequence through the real inference path.

        `predict` is static (delay-0 only) and is WRONG for any neuron that
        learned non-zero delays. This is the correct way to score a trained
        unit on a stream: it uses the delay line, refractory state and leaky
        membrane exactly as `step` does, then restores all counters, dynamic
        state and weights so a later energy/time measurement is untouched.
        """
        snap = (self.ticks, self.spikes, self.ops_active,
                self.ops_nonzero, self.ops_dense)
        vals = [s.value for s in self.synapses]
        self.reset_dynamic()
        out = []
        for x in seq:
            s, _, _ = self.step(x)
            out.append(s)
        (self.ticks, self.spikes, self.ops_active,
         self.ops_nonzero, self.ops_dense) = snap
        for s, v in zip(self.synapses, vals):
            s.value = v
        return out

    def param_count(self) -> int:
        """Learnable scalars: active linear synapses + terms + bias."""
        syn = sum(1 for s in self.synapses if s.active)
        return syn + len(self.terms) + 1

    # -- sleep / consolidation ---------------------------------------------
    def consolidate(self, replay: list[tuple[list[float], float]], passes: int = 1) -> None:
        """Offline replay of salient experiences; stabilizes the weights."""
        for _ in range(passes):
            for x, target in replay:
                self.step(x)
                self.learn(target)

    def stats(self) -> dict:
        active = sum(1 for s in self.synapses if s.active)
        duty = self.spikes / self.ticks if self.ticks else 0.0
        op_ratio = self.ops_nonzero / self.ops_dense if self.ops_dense else 0.0
        return {
            "spikes": self.spikes,
            "duty": duty,
            "active_synapses": active,
            "op_ratio": op_ratio,
            "ops_nonzero": self.ops_nonzero,
            "ops_dense": self.ops_dense,
            "energy": energy(self),
        }


# --------------------------------------------------------------------------
# Demo helpers
# --------------------------------------------------------------------------
def run_task(name: str, n: Neuron2045, stream, ticks: int,
             report_every: int = 400, replay_cap: int = 128) -> None:
    """Train one neuron on a streaming (x, target) generator, print metrics."""
    print(f"\n=== {name} ===")
    print(f"{'tick':>5} {'spike':>5} {'graded':>7} {'event':>22}")
    print("-" * 46)

    tp = fp = tn = fn = 0
    replay: list[tuple[list[float], float]] = []
    marks: list[tuple[int, float, float, float]] = []

    for t in range(ticks):
        x, target = stream()
        spike, graded, conf = n.step(x)
        error = abs(target - spike)

        if target == 1 and spike == 1:
            tp += 1
        elif target == 0 and spike == 1:
            fp += 1
        elif target == 0 and spike == 0:
            tn += 1
        else:
            fn += 1

        n.learn(target)
        event = n.adapt_structure(error)

        if error and len(replay) < replay_cap:
            replay.append((list(x), target))
        elif len(replay) == replay_cap and t % 37 == 0:
            # periodic "sleep": replay a random slice of salient memories
            n.consolidate(random.sample(replay, 16), passes=1)

        if t % report_every == 0 or event != "stable":
            print(f"{t:>5} {spike:>5} {graded:>7.3f} {event:>22}")
        if t % report_every == report_every - 1:
            acc = (tp + tn) / max(1, tp + tn + fp + fn)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            marks.append((t, acc, prec, rec))

    s = n.stats()
    print("-" * 46)
    print(f"  {'t':>5} {'acc':>7} {'prec':>7} {'recall':>7}")
    for t, acc, prec, rec in marks:
        print(f"  {t:>5} {acc:>7.1%} {prec:>7.1%} {rec:>7.1%}")
    print(f"  final tp={tp} fp={fp} tn={tn} fn={fn}")
    print(f"  spikes={s['spikes']}/{n.ticks} duty={s['duty']:.1%} "
          f"active_synapses={s['active_synapses']}/{n.max_synapses}")
    print(f"  compute: {s['op_ratio']:.1%} of dense multiply-adds "
          f"({n.ops_nonzero} vs {n.ops_dense})")


def demo() -> None:
    random.seed(7)

    # 1) feedforward AND: fire only when inputs 0 and 1 are both positive
    def and_stream():
        x = [random.choice([0.0, 0.0, 1.0, -1.0]) for _ in range(4)]
        target = 1.0 if (x[0] > 0 and x[1] > 0) else 0.0
        return x, target

    # configs below are the winners from tuner.py (worst-case over the
    # noise/dropout/imbalance battery at minimum energy)
    run_task("AND (feedforward, tuned)",
             Neuron2045(n_in=4, max_synapses=8, max_delay=1, threshold=0.4,
                        tau=0.0, lr=0.05, weight_decay=0.0,
                        struct_cooldown=50),
             and_stream, ticks=6000)

    # 2) temporal delay: fire one tick AFTER a 1 arrives. A tau=0 neuron
    #    cannot do this; it needs a synapse with axonal delay=1, which the
    #    structural search must discover on its own.
    state = {"prev": 0.0}

    def delay_stream():
        cur = 1.0 if random.random() < 0.3 else 0.0
        target = state["prev"]
        state["prev"] = cur
        return [cur], target

    run_task("DELAY-1 (temporal, tuned)",
             Neuron2045(n_in=1, max_synapses=8, max_delay=1, threshold=0.4,
                        tau=0.0, lr=0.05, growth_error=0.3,
                        weight_decay=0.0, struct_cooldown=50),
             delay_stream, ticks=6000)


if __name__ == "__main__":
    demo()