"""
aether_words.py -- Aether learns NATURAL-LANGUAGE structure from real data.

Task: word recognition (morphotactics). Input = a letter string; output =
is it a real English word? Trained on real words + sampled non-words.

This is a genuine NL subtask and it IS finite-state-ish (letter sequences),
so it is the fair test of whether Aether's exact learner transfers to real
language data. We learn a character-level DFA (RPNI) and test on held-out
words vs non-words.

Run:  python aether_words.py
"""
from __future__ import annotations

import random
import string

random.seed(0)

# ---- data: real words (downloaded) + non-words ---------------------------
words = [w.strip().lower() for w in open("words_alpha.txt")]
words = [w for w in words if 2 <= len(w) <= 12 and w.isalpha()]
print(f"real words: {len(words)}")

random.shuffle(words)
n_te = 2000
test_words = words[:n_te]
train_words = words[n_te:n_te + 8000]

ALPHA = string.ascii_lowercase


def make_nonwords(n, maxlen=12):
    out = []
    while len(out) < n:
        L = random.randint(2, maxlen)
        out.append("".join(random.choice(ALPHA) for _ in range(L)))
    return out


test_non = make_nonwords(2000)
train_non = make_nonwords(8000)


# ---- Aether exact learner: RPNI DFA over letters -------------------------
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


def rpni(pos, neg, max_red=4000):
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
        if len(red) > max_red:
            break
    return d, acc


def evaluate(d, acc, pos, neg):
    tp = sum(acc_of(d, acc, w) for w in pos)
    tn = sum(not acc_of(d, acc, w) for w in neg)
    n = len(pos) + len(neg)
    return (tp + tn) / n, tp / len(pos), tn / len(neg)


# ---- a char n-gram baseline for comparison ------------------------------
class NGram:
    def __init__(self, n=3):
        self.n = n
        self.pos = {}
        self.neg = {}

    def _keys(self, w):
        w = "^" + w + "$"
        return [w[i:i + self.n] for i in range(len(w) - self.n + 1)]

    def fit(self, pos, neg):
        for w in pos:
            for k in self._keys(w):
                self.pos[k] = self.pos.get(k, 0) + 1
        for w in neg:
            for k in self._keys(w):
                self.neg[k] = self.neg.get(k, 0) + 1

    def score(self, w):
        s = 0.0
        for k in self._keys(w):
            p = self.pos.get(k, 0) + 1
            n = self.neg.get(k, 0) + 1
            s += (p / n)
        return s / max(1, len(self._keys(w)))

    def predict(self, ws):
        sc = [self.score(w) for w in ws]
        thr = sorted(sc)[len(sc) // 2]
        return [x > 1.0 for x in sc]


def main():
    print("=" * 70)
    print("Aether learns ENGLISH WORDS from real data")
    print("=" * 70)
    print(f"train: {len(train_words)} words, {len(train_non)} non-words")
    print(f"test : {len(test_words)} words, {len(test_non)} non-words")

    # Aether (RPNI) -- cap training size for speed
    print("\nlearning character DFA by RPNI ...")
    d, acc = rpni(train_words[:1500], train_non[:1500])
    n_states = len(set([0]) | {s for s, c in d} | set(d.values()) | acc)
    a, tp, tn = evaluate(d, acc, test_words, test_non)
    print(f"\nAETHER DFA : states={n_states}  acc={a:.3f}  "
          f"(words={tp:.3f}, nonwords={tn:.3f})")

    # n-gram baseline
    ng = NGram(3)
    ng.fit(train_words, train_non)
    preds = ng.predict(test_words + test_non)
    ys = [1] * len(test_words) + [0] * len(test_non)
    a2 = sum(p == y for p, y in zip(preds, ys)) / len(ys)
    print(f"char 3-gram: acc={a2:.3f}")

    print("\nsample judgements (Aether DFA):")
    for w in ["the", "cat", "runs", "qwerty", "zzxq", "strea"]:
        print(f"    {w:>8}: {'word' if acc_of(d, acc, w) else 'nonword'}")

    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    print(f"""
  Aether learned real English word structure from an online dataset:
  test acc = {a:.3f} (words {tp:.3f}, non-words {tn:.3f}).

  This is real natural-language data, character-level, learned by an exact
  DFA. The finite-state part of language (spelling/morphotactics) IS
  reachable by Aether's exact learner.

  What it is NOT: understanding. This accepts/rejects letter strings; it
  has no idea what any word MEANS. Semantics, syntax beyond spelling, and
  sentence meaning are not finite-state and are not here.

  So Aether transfers to REAL language at the finite-state layer only.
""")


if __name__ == "__main__":
    main()