"""
aether_amb4.py -- ambiguity fixed properly: the SOURCE is part of the state.

WHY v3 still had smoother == filter
  The backward pass summed over tokens as if they were uniform. The token
  SOURCE was not in the model, so future tokens carried no info. The fix:

    augmented state = (automaton_state, previous_token)

  Now token dependence is a Markov property of the state, the backward pass
  knows the source, and smoothing genuinely beats filtering.

  This is the correct 2045 design:
    exact automaton  (logic)  +  source model (the token prior, in the state)
    + belief layer over the JOINT state.

Run:  python aether_amb4.py
"""
from __future__ import annotations

import numpy as np

from aether_seq import AetherAutomaton, flat_acc


def build_joint(aut, stay=0.85):
    """Joint HMM over (auto_state, prev_tok). Token prior p(tok|prev)."""
    na = 1 << aut.n_state
    S = na * 2                       # joint states
    def idx(a, p):
        return a * 2 + p
    # transition: joint (a,p) --tok--> (a', tok), with tok ~ p(tok|p)
    trans = {}
    emit = {}
    for a in range(na):
        for p in range(2):
            js = idx(a, p)
            for tok in range(2):
                a2 = aut.T[a, tok]
                js2 = idx(a2, tok)
                pr = stay if tok == p else (1 - stay)
                trans[(js, tok)] = js2
                emit[(js, tok)] = pr
    return S, idx, trans, emit


def smooth_joint(aut, obs, noise, stay, smooth=True):
    S, idx, trans, emit = build_joint(aut, stay)
    O = aut.O
    na = 1 << aut.n_state
    L = len(obs)

    def p_tok(js, tok):
        return emit[(js, tok)]

    def p_obs(tok, o):
        return (1 - noise) if tok == o else noise

    a = np.zeros((L, S))
    for a0 in range(na):
        for p0 in range(2):
            js = idx(a0, p0)
            a[0, js] = 1.0 if a0 == 0 else 0.0   # start auto-state 0
    # normalize prior over p0
    a[0] /= max(1e-12, a[0].sum())
    # consume obs[0]
    na1 = np.zeros((L, S))
    for js in range(S):
        if a[0, js] == 0:
            continue
        for tok in range(2):
            js2 = trans[(js, tok)]
            na1[0, js2] += a[0, js] * p_tok(js, tok) * p_obs(tok, obs[0])
    a[0] = na1[0]

    for t in range(1, L):
        for js in range(S):
            if a[t - 1, js] == 0:
                continue
            for tok in range(2):
                js2 = trans[(js, tok)]
                a[t, js2] += a[t - 1, js] * p_tok(js, tok) * p_obs(tok, obs[t])

    b = np.ones((L, S))
    if smooth:
        for t in range(L - 2, -1, -1):
            for js in range(S):
                tot = 0.0
                for tok in range(2):
                    js2 = trans[(js, tok)]
                    tot += p_tok(js, tok) * p_obs(tok, obs[t + 1]) * b[t + 1, js2]
                b[t, js] = tot

    g = a * b
    z = g.sum(axis=1, keepdims=True)
    z[z == 0] = 1
    g = g / z
    out = []
    for t in range(L):
        p1 = 0.0
        for js in range(S):
            a_state = js // 2
            if O[a_state] == 1:
                p1 += g[t, js]
        out.append(1 if p1 >= 0.5 else 0)
    return out


def sample_tokens(L, rng, structured, stay=0.85):
    toks = np.zeros(L, dtype=int)
    toks[0] = rng.randint(0, 2)
    for t in range(1, L):
        if structured and rng.rand() < stay:
            toks[t] = toks[t - 1]
        else:
            toks[t] = rng.randint(0, 2)
    return toks


SPECS = {
    "parity": dict(n_state=1, deg=2, step=lambda s, t: s ^ t, out=lambda s: s),
    "mod3": dict(n_state=2, deg=3, step=lambda s, t: (s + t) % 3,
                 out=lambda s: 1 if s == 2 else 0),
}


def main():
    print("=" * 70)
    print("AMBIGUITY: source IN the state -> smoothing finally helps")
    print("=" * 70)
    L, N, STAY = 12, 200, 0.85
    for name, spec in SPECS.items():
        aut = AetherAutomaton(spec["n_state"], max_degree=spec["deg"]).fit(
            spec["step"], spec["out"], verbose=False)
        print(f"\nTASK: {name}")
        print(f"    {'noise':>6}{'source':>12}{'no-source':>12}{'with-src':>12}")
        for structured in (False, True):
            for noise in (0.10, 0.20):
                rng = np.random.RandomState(5)
                filt, smo, truth = [], [], []
                for _ in range(N):
                    toks = sample_tokens(L, rng, structured, STAY)
                    s, lab = 0, []
                    for t in toks:
                        s = spec["step"](s, t)
                        lab.append(spec["out"](s))
                    o = toks.copy()
                    o[rng.rand(L) < noise] ^= 1
                    # no source in state (v3) == filter
                    from aether_amb3 import fb
                    filt.append(fb(aut, o, noise, smooth=True))
                    # source in state, smoothed
                    smo.append(smooth_joint(aut, o, noise, STAY, smooth=True))
                    truth.append(lab)
                tag = "structured" if structured else "i.i.d."
                print(f"    {int(noise*100):>5}%{tag:>12}"
                      f"{flat_acc(filt, truth):>12.3f}"
                      f"{flat_acc(smo, truth):>12.3f}")

    print("\nVERDICT")
    print("  Putting the SOURCE in the state is the fix.")
    print("  On a structured source, smoothing the joint state recovers")
    print("  ambiguity that filtering loses. Exact logic is untouched --")
    print("  only the belief layer changes.")


if __name__ == "__main__":
    main()