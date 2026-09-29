"""
aether_amb2.py -- correct forward-backward smoother + EM noise estimate.

State s[t] = state AFTER token t.  s[-1] = 0.
  s[t] = T[s[t-1], tok[t]]
  obs[t] = noisy tok[t],  p(obs|tok)=1-n if equal else n

alpha[t][s] = P(obs[0..t], s[t]=s)
  alpha[0][s] = sum_{tok: T[0,tok]=s} p(obs[0]|tok)
  alpha[t][s] = sum_sp alpha[t-1][sp] * sum_{tok: T[sp,tok]=s} p(obs[t]|tok)

beta[t][s] = P(obs[t+1..L-1] | s[t]=s)
  beta[L-1][s] = 1
  beta[t][s] = sum_tok p(obs[t+1]|tok) * beta[t+1][T[s,tok]]

gamma[t][s] ~ alpha[t][s]*beta[t][s]
EM: respons(sp,s,tok,t) ~ alpha[t-1][sp]*p(obs[t]|tok)*beta[t][s], T[sp,tok]=s
    noise = E[flips]/total

Run:  python aether_amb2.py
"""
from __future__ import annotations

import numpy as np

from aether_seq import AetherAutomaton, TASKS, make_seq_data, flat_acc


def _tok_of(T, sp, s):
    return [tok for tok in range(2) if T[sp, tok] == s]


def smooth(aut, obs, noise):
    T, O = aut.T, aut.O
    ns = 1 << aut.n_state
    L = len(obs)
    p = lambda tok, o: (1 - noise) if tok == o else noise

    a = np.zeros((L, ns))
    for s in range(ns):
        a[0, s] = sum(p(tok, obs[0]) for tok in _tok_of(T, 0, s))
    for t in range(1, L):
        for s in range(ns):
            tot = 0.0
            for sp in range(ns):
                if a[t - 1, sp] == 0:
                    continue
                w = sum(p(tok, obs[t]) for tok in _tok_of(T, sp, s))
                tot += a[t - 1, sp] * w
            a[t, s] = tot

    b = np.ones((L, ns))
    for t in range(L - 2, -1, -1):
        for s in range(ns):
            b[t, s] = sum(p(tok, obs[t + 1]) * b[t + 1, T[s, tok]]
                          for tok in range(2))

    g = a * b
    z = g.sum(axis=1, keepdims=True)
    z[z == 0] = 1
    g = g / z
    out = []
    for t in range(L):
        p1 = sum(g[t, s] for s in range(ns) if O[s] == 1)
        out.append(1 if p1 >= 0.5 else 0)
    return out, a, b, g


def estimate_noise(aut, obs, iters=15):
    T = aut.T
    ns = 1 << aut.n_state
    noise = 0.05
    for _ in range(iters):
        _, a, b, _ = smooth(aut, obs, noise)
        flips = tot = 0.0
        for t in range(1, len(obs)):
            for sp in range(ns):
                for tok in range(2):
                    s = T[sp, tok]
                    w = a[t - 1, sp] * ((1 - noise) if tok == obs[t]
                                        else noise) * b[t, s]
                    tot += w
                    if tok != obs[t]:
                        flips += w
        if tot > 0:
            noise = min(0.49, max(1e-3, flips / tot))
    return noise


def main():
    print("=" * 74)
    print("AETHER-AMBIGUITY v2: correct forward-backward + EM")
    print("=" * 74)
    L, NTE = 10, 400
    for name, spec in TASKS.items():
        te_s, te_y = make_seq_data(spec["step"], spec["out"], L, NTE, 1)
        aut = AetherAutomaton(spec["n_state"],
                              max_degree=spec["deg"]).fit(
            spec["step"], spec["out"], verbose=False)
        print(f"\nTASK: {name}")
        for noise in (0.05, 0.10, 0.20):
            rng = np.random.RandomState(7)
            obs = []
            for s in te_s:
                o = s.copy()
                o[rng.rand(len(o)) < noise] ^= 1
                obs.append(o)
            filt = [aut.belief_seq(o, noise) for o in obs]
            smoo = [smooth(aut, o, noise)[0] for o in obs]
            est = float(np.mean([estimate_noise(aut, o)
                                 for o in obs[:60]]))
            print(f"    noise={int(noise*100):>2}%  filter="
                  f"{flat_acc(filt, te_y):.3f}  smoother="
                  f"{flat_acc(smoo, te_y):.3f}  (EM est={est:.3f})")


if __name__ == "__main__":
    main()