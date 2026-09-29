"""
aether_amb.py -- fix AMBIGUITY properly: forward-backward smoothing + EM.

The forward-only filter failed because one flipped token corrupts the state
forever. The fix is a forward-backward SMOOTHER: infer each state from past
AND future observations. Plus EM to estimate the noise rate from data
instead of being told it.

Run:  python aether_amb.py
"""
from __future__ import annotations

import numpy as np

from aether_seq import AetherAutomaton, TASKS, make_seq_data, flat_acc


def smooth(aut, obs, noise):
    """Forward-backward log-space smoother over the exact automaton states."""
    ns = 1 << aut.n_state
    T, O = aut.T, aut.O
    L = len(obs)
    eps = 1e-300
    logp = np.log(np.array([[noise, 1 - noise]])).ravel()  # p(obs=t|t)

    # emission log-prob: emit[t] = log p(o = t)
    def emit(o):
        return np.array([np.log(1 - noise + eps) if t == o
                         else np.log(noise + eps) for t in range(2)])

    a = np.full((L, ns), np.log(eps))
    a[0, 0] = 0.0
    e0 = emit(obs[0])
    a[0] = a[0] + e0[0]  # state 0 emitted nothing yet; see below
    # proper: alpha[t][s] = log p(o_0..o_t, s_t=s)
    a = np.full((L, ns), -np.inf)
    e = emit(obs[0])
    for s in range(ns):
        a[0, s] = (0.0 if s == 0 else -np.inf)  # prior state 0
    # add emission of first obs via transition? emit is on NEXT token; we
    # treat obs[t] as the token that produced state t. Simpler: alpha over
    # states after consuming obs[0..t].
    a = np.full((L, ns), -np.inf)
    a[0, 0] = 0.0
    for t in range(1, L):
        et = emit(obs[t])
        for s in range(ns):
            prev = a[t - 1]
            # transition from any s' on token obs[t] -> s
            vals = []
            for sp in range(ns):
                for tok in range(2):
                    if T[sp, tok] == s:
                        vals.append(prev[sp] + np.log(
                            1 - noise + eps if tok == obs[t]
                            else noise + eps))
            a[t, s] = max(vals) if vals else -np.inf
    b = np.full((L, ns), -np.inf)
    b[L - 1, :] = 0.0
    for t in range(L - 2, -1, -1):
        et = emit(obs[t + 1])
        for s in range(ns):
            vals = []
            for tok in range(2):
                s2 = T[s, tok]
                vals.append(b[t + 1, s2] + np.log(
                    1 - noise + eps if tok == obs[t + 1]
                    else noise + eps))
            b[t, s] = max(vals) if vals else -np.inf
    gamma = a + b
    out = []
    for t in range(L):
        g = gamma[t]
        m = np.max(g)
        p = np.exp(g - m)
        p = p / p.sum()
        p1 = sum(p[s] for s in range(ns) if O[s] == 1)
        out.append(1 if p1 >= 0.5 else 0)
    return out


def estimate_noise(aut, obs):
    """EM: estimate per-token flip rate from the smoothed posteriors."""
    noise = 0.05
    for _ in range(10):
        ns = 1 << aut.n_state
        T = aut.T
        # forward
        L = len(obs)
        eps = 1e-300
        a = np.full((L, ns), -np.inf)
        a[0, 0] = 0.0
        for t in range(1, L):
            for s in range(ns):
                vals = []
                for sp in range(ns):
                    for tok in range(2):
                        if T[sp, tok] == s:
                            p = (1 - noise) if tok == obs[t] else noise
                            vals.append(a[t - 1, sp] + np.log(p + eps))
                a[t, s] = max(vals) if vals else -np.inf
        b = np.full((L, ns), -np.inf)
        b[L - 1, :] = 0.0
        for t in range(L - 2, -1, -1):
            for s in range(ns):
                vals = []
                for tok in range(2):
                    s2 = T[s, tok]
                    p = (1 - noise) if tok == obs[t + 1] else noise
                    vals.append(b[t + 1, s2] + np.log(p + eps))
                b[t, s] = max(vals) if vals else -np.inf
        # expected flips: count transitions where token != obs
        flips = tot = 0.0
        for t in range(1, L):
            g = a[t] + b[t]
            g = np.exp(g - g.max())
            g = g / g.sum()
            for sp in range(ns):
                for tok in range(2):
                    s = T[sp, tok]
                    w = g[s]
                    tot += w
                    if tok != obs[t]:
                        flips += w
        noise = min(0.49, max(1e-3, flips / max(1e-9, tot)))
    return noise


def main():
    print("=" * 74)
    print("AETHER-AMBIGUITY: forward-backward smoothing + EM noise estimate")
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
            smoo = [smooth(aut, o, noise) for o in obs]
            est = np.mean([estimate_noise(aut, o) for o in obs[:50]])
            print(f"    noise={int(noise*100):>2}%  filter="
                  f"{flat_acc(filt, te_y):.3f}  smoother="
                  f"{flat_acc(smoo, te_y):.3f}  (EM est={est:.3f})")


if __name__ == "__main__":
    main()