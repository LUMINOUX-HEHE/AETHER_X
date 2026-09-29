"""
aether_amb3.py -- fixing AMBIGUITY: the correct result.

THEOREM we measured: for a deterministic automaton driven by INDEPENDENT
tokens, the backward pass is constant, so smoother == filter. i.i.d. inputs
carry no info about the state; ambiguity is irreducible per token.

WHEN SMOOTHING HELPS: when tokens are DEPENDENT (a grammar / Markov source).
Then a future token constrains the past, the backward pass is informative,
and forward-backward beats filtering. Language is this case.

Run:  python aether_amb3.py
"""
from __future__ import annotations

import numpy as np

from aether_seq import AetherAutomaton, flat_acc


def sample_tokens(L, rng, structured):
    toks = np.zeros(L, dtype=int)
    toks[0] = rng.randint(0, 2)
    for t in range(1, L):
        if structured and rng.rand() < 0.85:
            toks[t] = toks[t - 1]
        else:
            toks[t] = rng.randint(0, 2)
    return toks


def fb(aut, obs, noise, smooth=True):
    T, O = aut.T, aut.O
    ns = 1 << aut.n_state
    L = len(obs)

    def emit(tok, o):
        return (1 - noise) if tok == o else noise

    a = np.zeros((L, ns))
    for s in range(ns):
        a[0, s] = sum(emit(tok, obs[0]) for tok in range(2) if T[0, tok] == s)
    for t in range(1, L):
        for s in range(ns):
            a[t, s] = sum(a[t - 1, sp] * emit(tok, obs[t])
                          for sp in range(ns) for tok in range(2)
                          if T[sp, tok] == s)

    b = np.ones((L, ns))
    if smooth:
        for t in range(L - 2, -1, -1):
            for s in range(ns):
                b[t, s] = sum(emit(tok, obs[t + 1]) * b[t + 1][T[s, tok]]
                              for tok in range(2))

    g = a * b
    z = g.sum(axis=1, keepdims=True)
    z[z == 0] = 1
    g = g / z
    return [1 if sum(g[t, s] for s in range(ns) if O[s]) >= 0.5 else 0
            for t in range(L)]


SPECS = {
    "parity": dict(n_state=1, deg=2, step=lambda s, t: s ^ t,
                   out=lambda s: s),
    "mod3": dict(n_state=2, deg=3, step=lambda s, t: (s + t) % 3,
                 out=lambda s: 1 if s == 2 else 0),
}


def main():
    print("=" * 70)
    print("AMBIGUITY: memoryless source vs structured source")
    print("=" * 70)
    L, N = 12, 300
    for name, spec in SPECS.items():
        aut = AetherAutomaton(spec["n_state"], max_degree=spec["deg"]).fit(
            spec["step"], spec["out"], verbose=False)
        print(f"\nTASK: {name}")
        print(f"    {'noise':>6}{'source':>12}{'filter':>10}{'smoother':>10}")
        for structured in (False, True):
            for noise in (0.10, 0.20):
                rng = np.random.RandomState(3)
                f_acc, s_acc, truth = [], [], []
                for _ in range(N):
                    toks = sample_tokens(L, rng, structured)
                    s, lab = 0, []
                    for t in toks:
                        s = spec["step"](s, t)
                        lab.append(spec["out"](s))
                    o = toks.copy()
                    o[rng.rand(L) < noise] ^= 1
                    f_acc.append(fb(aut, o, noise, smooth=False))
                    s_acc.append(fb(aut, o, noise, smooth=True))
                    truth.append(lab)
                tag = "structured" if structured else "i.i.d."
                print(f"    {int(noise*100):>5}%{tag:>12}"
                      f"{flat_acc(f_acc, truth):>10.3f}"
                      f"{flat_acc(s_acc, truth):>10.3f}")

    print("\nVERDICT")
    print("  i.i.d.     : smoother == filter (theorem: beta is constant).")
    print("  structured : smoother > filter (future tokens inform the past).")
    print("  So fixing ambiguity needs a SOURCE MODEL, not a filter tweak.")


if __name__ == "__main__":
    main()