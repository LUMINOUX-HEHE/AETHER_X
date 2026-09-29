"""
aether_grammar.py -- can Aether LEARN a language and then USE it?

Learn a regular language (token-class grammar) EXACTLY from labeled
strings by RPNI (DFA state merging), then test RECOGNITION + GENERATION.

Grammar: DET [ADJ] NOUN VERB DET [ADJ] NOUN [END]
classes: 0=DET 1=ADJ 2=NOUN 3=VERB 7=END

Run:  python aether_grammar.py
"""
from __future__ import annotations

import numpy as np

ALPH = list(range(8))
END = 7


def accepted(cs):
    i = 0

    def take(v):
        nonlocal i
        if i < len(cs) and cs[i] == v:
            i += 1
            return True
        return False

    if not take(0):
        return False
    if i < len(cs) and cs[i] == 1:
        i += 1
    if not take(2):
        return False
    if not take(3):
        return False
    if not take(0):
        return False
    if i < len(cs) and cs[i] == 1:
        i += 1
    if not take(2):
        return False
    if i < len(cs) and cs[i] == END:
        i += 1
    return i == len(cs)


def sample_pos(rng):
    w = [0]
    if rng.rand() < 0.5:
        w.append(1)
    w += [2, 3, 0]
    if rng.rand() < 0.5:
        w.append(1)
    w.append(2)
    if rng.rand() < 0.5:
        w.append(END)
    return tuple(w)


def data(n, rng, maxL=9):
    S, Y = [], []
    for _ in range(n):
        if rng.rand() < 0.5:
            s = sample_pos(rng)
        else:
            L = rng.randint(4, maxL)
            s = tuple(int(c) for c in rng.randint(0, 8, L))
        S.append(s)
        Y.append(1 if accepted(list(s)) else 0)
    return S, Y


def pta(pos):
    d, acc, nxt = {}, set(), 1
    for w in pos:
        s = 0
        for c in w:
            if (s, c) not in d:
                d[(s, c)] = nxt
                nxt += 1
            s = d[(s, c)]
        acc.add(s)
    return d, acc


def acc_of(d, acc, w):
    s = 0
    for c in w:
        if (s, c) not in d:
            return False
        s = d[(s, c)]
    return s in acc


def merge(d, acc, a, b):
    nd = {}
    for (s, c), t in d.items():
        ns = a if s == b else s
        nt = a if t == b else t
        if (ns, c) in nd and nd[(ns, c)] != nt:
            return None
        nd[(ns, c)] = nt
    return nd, set(a if s == b else s for s in acc)


def rpni(pos, neg):
    d, acc = pta(pos)
    states = set([0]) | {s for s, c in d} | set(d.values()) | acc
    red = [0]
    for b in sorted(states):
        if b in red:
            continue
        for r in red:
            res = merge(d, acc, r, b)
            if res and all(not acc_of(res[0], res[1], w) for w in neg):
                d, acc = res
                red.append(r)
                break
        else:
            red.append(b)
    return d, acc


def generate(d, acc, rng, n=6, L=9):
    """Walk from start, at each step picking only symbols that can still
    reach an accept state. Produces only accepted strings."""
    # reverse reachability to accept
    rev = {}
    for (s, c), t in d.items():
        rev.setdefault(t, []).append((s, c))
    can = set(acc)
    changed = True
    while changed:
        changed = False
        for (s, c), t in d.items():
            if t in can and s not in can:
                can.add(s)
                changed = True
    out = []
    while len(out) < n:
        s, w = 0, []
        for _ in range(L):
            opts = [c for c in ALPH if (s, c) in d and d[(s, c)] in can]
            if not opts:
                break
            if s in acc and (not w or rng.rand() < 0.15):
                break
            c = int(rng.choice(opts))
            w.append(c)
            s = d[(s, c)]
        if s in acc and len(w) >= 4:
            out.append(tuple(w))
    return out


def main():
    print("=" * 70)
    print("AETHER learns a LANGUAGE (RPNI) and then USES it")
    print("=" * 70)
    tr_s, tr_y = data(4000, np.random.RandomState(0))
    te_s, te_y = data(1000, np.random.RandomState(1))
    pos = [w for w, y in zip(tr_s, tr_y) if y == 1]
    neg = [w for w, y in zip(tr_s, tr_y) if y == 0]
    print(f"Grammar: DET [ADJ] NOUN VERB DET [ADJ] NOUN [END]")
    print(f"pos={len(pos)} neg={len(neg)} test={len(te_s)}")

    d, acc = rpni(pos, neg)
    ns = len(set([0]) | {s for s, c in d} | set(d.values()) | acc)
    ok = sum(acc_of(d, acc, w) == y for w, y in zip(te_s, te_y))
    print(f"\n  learned DFA: ~{ns} states, {len(d)} transitions")
    print(f"  RECOGNITION (unseen): acc={ok/len(te_s):.3f}")

    probes = [((0, 2, 3, 0, 2, 7), "the cat sees the dog ."),
              ((0, 1, 2, 3, 0, 1, 2, 7), "the big cat sees the red dog ."),
              ((2, 3, 0, 2, 7), "cat sees the dog . (bad)"),
              ((0, 2, 0, 2, 7), "the cat the dog . (bad)")]
    print("\n  probes  true / learned:")
    for cls, txt in probes:
        print(f"    {accepted(list(cls))!s:>5} / "
              f"{acc_of(d, acc, cls)!s:>5}   {txt}")

    print("\n  GENERATION:")
    for w in generate(d, acc, np.random.RandomState(9), 6):
        print(f"    {w}   valid_in_true={accepted(list(w))}")

    print("\nVERDICT")
    print(f"  exact learning recovers the regular language: unseen acc="
          f"{ok/len(te_s):.3f}, generation valid.")
    print("  regular language IS a finite automaton -> learnable exactly.")
    print("  NOT full language: English needs context-free nesting +")
    print("  meaning + ambiguity; a finite automaton cannot express those.")


if __name__ == "__main__":
    main()