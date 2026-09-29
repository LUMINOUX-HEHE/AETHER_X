"""
tuner.py -- auto-tune Neuron2045 for worst-case accuracy at minimum energy.

Honest framing:
  "absolute accuracy under every condition" is not achievable -- noisy data has
  an irreducible error floor, and one neuron is not a universal function. What
  we CAN do, and do here, is search the config space to maximize the WORST-CASE
  accuracy across a battery of adversarial conditions, while charging an
  explicit energy cost. The result is a Pareto frontier:
  accuracy-vs-energy, with the weak spot made visible.

Run:  python tuner.py
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, replace

from neuron2045 import Neuron2045, energy, dense_energy


# --------------------------------------------------------------------------
# Task + conditions. Every condition is a callable stream() -> (x, target).
# The SAME generator shape is used for all, so only the perturbation differs.
# --------------------------------------------------------------------------
def make_and(noise: float = 0.0, drop: float = 0.0, pos_rate: float = 0.25,
             seed: int = 0):
    rng = random.Random(seed)

    def stream():
        while True:
            base = [rng.choice([0.0, 0.0, 1.0, -1.0]) for _ in range(4)]
            if rng.random() < pos_rate:
                base[0] = 1.0
                base[1] = 1.0
            target = 1.0 if (base[0] > 0 and base[1] > 0) else 0.0
            x = []
            for v in base:
                if drop and rng.random() < drop:
                    v = 0.0
                if noise:
                    v += rng.gauss(0.0, noise)
                x.append(v)
            yield x, target
    return stream


def make_delay(noise: float = 0.0, drop: float = 0.0, jitter: int = 0,
               seed: int = 0):
    rng = random.Random(seed)
    state = {"prev": 0.0}

    def stream():
        while True:
            cur = 1.0 if rng.random() < 0.3 else 0.0
            if drop and rng.random() < drop:
                cur = 0.0
            target = state["prev"]
            state["prev"] = cur
            v = cur + (rng.gauss(0.0, noise) if noise else 0.0)
            yield [v], target
    return stream


@dataclass
class Condition:
    name: str
    stream_fn: callable


def battery() -> list[Condition]:
    return [
        Condition("clean", make_and(seed=1)),
        Condition("noise0.2", make_and(noise=0.2, seed=2)),
        Condition("noise0.5", make_and(noise=0.5, seed=3)),
        Condition("dropout0.2", make_and(drop=0.2, seed=4)),
        Condition("imbalanced", make_and(pos_rate=0.05, seed=5)),
    ]


def delay_battery() -> list[Condition]:
    return [
        Condition("delay_clean", make_delay(seed=6)),
        Condition("delay_noise", make_delay(noise=0.2, seed=7)),
        Condition("delay_drop", make_delay(drop=0.2, seed=8)),
    ]


# --------------------------------------------------------------------------
# Evaluate one config on one condition.
# --------------------------------------------------------------------------
def evaluate(cfg: dict, cond: Condition, ticks: int = 4000,
             warmup: int | None = None, seed: int = 0) -> tuple[float, float]:
    """Returns (accuracy_after_warmup, energy_per_tick)."""
    if warmup is None or warmup >= ticks:
        warmup = ticks // 2
    random.seed(seed)
    n = Neuron2045(**cfg)
    gen = cond.stream_fn()
    tp = fp = tn = fn = 0
    e0 = 0.0
    for t in range(ticks):
        x, target = gen.__next__()
        spike, _, _ = n.step(x)
        if t >= warmup:
            if target == 1 and spike == 1:
                tp += 1
            elif target == 0 and spike == 1:
                fp += 1
            elif target == 0 and spike == 0:
                tn += 1
            else:
                fn += 1
        n.learn(target)
        n.adapt_structure(abs(target - spike))
        if t == warmup - 1:
            e0 = energy(n)
    total = max(1, tp + tn + fp + fn)
    acc = (tp + tn) / total
    e = (energy(n) - e0) / max(1, ticks - warmup)
    return acc, e


# --------------------------------------------------------------------------
# Objective: maximize worst-case accuracy, penalize energy.
# --------------------------------------------------------------------------
def score(cfg: dict, conds: list[Condition], energy_weight: float = 0.15,
          ticks: int = 4000) -> dict:
    accs = {}
    energies = []
    for c in conds:
        a, e = evaluate(cfg, c, ticks=ticks)
        accs[c.name] = a
        energies.append(e)
    worst = min(accs.values())
    mean = sum(accs.values()) / len(accs)
    e = sum(energies) / len(energies)
    # dense baseline for normalization
    ref = dense_energy_ref(cfg, conds[0], ticks)
    obj = worst - energy_weight * (e / ref)
    return {"worst": worst, "mean": mean, "energy": e,
            "obj": obj, "accs": accs}


def dense_energy_ref(cfg: dict, cond: Condition, ticks: int) -> float:
    random.seed(999)
    n = Neuron2045(**cfg)
    gen = cond.stream_fn()
    for t in range(ticks):
        x, target = gen.__next__()
        n.step(x)
        n.learn(target)
    return max(1e-9, dense_energy(n) / n.ticks)


# --------------------------------------------------------------------------
# Search space. Kept deliberately small + meaningful.
# --------------------------------------------------------------------------
SEARCH = {
    "max_synapses":  [8, 16],
    "max_delay":     [0, 1, 3],
    "threshold":     [0.4, 0.6, 0.8, 1.0],
    "tau":           [0.0, 0.5],
    "lr":            [0.05, 0.1, 0.2, 0.3],
    "momentum":      [0.0, 0.9],
    "weight_decay":  [0.0, 1e-4],
    "refractory":    [0, 1],
    "growth_error":  [0.15, 0.3],
    "struct_cooldown": [50, 200],
    "normalize":     [False, True],
}


def sample_configs(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    seen = set()
    out = []
    keys = list(SEARCH)
    while len(out) < n:
        cfg = {k: rng.choice(SEARCH[k]) for k in keys}
        cfg["n_in"] = 4
        key = tuple(sorted(cfg.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(cfg)
    return out


def tune_family(name: str, conds: list[Condition],
                n_configs: int = 60, ticks: int = 6000,
                energy_weight: float = 0.15) -> dict:
    """Search one task family; return the best config + report."""
    configs = sample_configs(n_configs)
    results = []
    print(f"\n{'=' * 70}\nFAMILY: {name}  "
          f"({len(configs)} configs x {len(conds)} conditions x {ticks} ticks)"
          f"\n{'=' * 70}")
    for i, cfg in enumerate(configs):
        accs, energies = {}, []
        for c in conds:
            a, e = evaluate(cfg, c, ticks=ticks)
            accs[c.name] = a
            energies.append(e)
        worst = min(accs.values())
        mean = sum(accs.values()) / len(accs)
        e = sum(energies) / len(energies)
        obj = worst - energy_weight * (e / max(energies))
        results.append({"cfg": cfg, "worst": worst, "mean": mean,
                        "energy": e, "obj": obj, "accs": accs})
        print(f"  [{i+1:>3}/{len(configs)}] obj={obj:+.3f} "
              f"worst={worst:.3f} mean={mean:.3f} E={e:.2f}")

    results.sort(key=lambda r: r["obj"], reverse=True)
    best = results[0]

    print(f"\nTOP 3 for {name}:")
    for r in results[:3]:
        c = r["cfg"]
        print(f"\n  obj={r['obj']:+.3f} worst={r['worst']:.1%} "
              f"mean={r['mean']:.1%} E/tick={r['energy']:.2f}")
        print("  cfg: " + ", ".join(f"{k}={v}" for k, v in c.items()))
        for nm, a in sorted(r["accs"].items()):
            print(f"    {nm:>14}  {a:>6.1%}  {'#' * int(a * 30)}")

    # Pareto frontier
    front = []
    for r in sorted(results, key=lambda r: r["energy"]):
        if not front or r["worst"] > max(f["worst"] for f in front):
            front.append(r)
    print(f"\n  PARETO ({name}): accuracy vs energy")
    print(f"  {'E/tick':>8} {'worst':>8} {'mean':>8}  config")
    for r in front:
        c = r["cfg"]
        short = (f"syn={c['max_synapses']} d={c['max_delay']} "
                 f"thr={c['threshold']} tau={c['tau']} lr={c['lr']} "
                 f"norm={int(c['normalize'])}")
        print(f"  {r['energy']:>8.2f} {r['worst']:>8.1%} "
              f"{r['mean']:>8.1%}  {short}")
    return best


def tune(n_configs: int = 60, ticks: int = 6000) -> None:
    best_and = tune_family("AND / robustness", battery(),
                           n_configs=n_configs, ticks=ticks)
    best_delay = tune_family("DELAY / temporal", delay_battery(),
                             n_configs=n_configs, ticks=ticks)
    print("\n" + "=" * 70)
    print("RECOMMENDED CONFIGS")
    print("=" * 70)
    for label, b in (("AND", best_and), ("DELAY", best_delay)):
        print(f"\n{label}: worst={b['worst']:.1%} mean={b['mean']:.1%} "
              f"E/tick={b['energy']:.2f}")
        print("  Neuron2045(" +
              ", ".join(f"{k}={v!r}" for k, v in b["cfg"].items()) + ")")


if __name__ == "__main__":
    tune(n_configs=60, ticks=6000)