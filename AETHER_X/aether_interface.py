"""Gap 1: RICH INPUT -- receive real text, the 2045 way. Fixed generation."""
import re
import random
from collections import Counter
import numpy as np


def learn_bpe(text, n_merges=150):
    words = Counter(re.findall(r"[a-z]+", text.lower()))
    vocab = {w: list(w) + ["</w>"] for w in words}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, toks in vocab.items():
            for a, b in zip(toks[:-1], toks[1:]):
                pairs[(a, b)] += words[w]
        if not pairs:
            break
        (a, b), _ = pairs.most_common(1)[0]
        merges.append((a, b))
        nv = {}
        for w, toks in vocab.items():
            out, i = [], 0
            while i < len(toks):
                if i < len(toks) - 1 and toks[i] == a and toks[i+1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(toks[i]); i += 1
            nv[w] = out
        vocab = nv
    return merges


def apply_bpe(word, merges):
    toks = list(word) + ["</w>"]
    for a, b in merges:
        out, i = [], 0
        while i < len(toks):
            if i < len(toks) - 1 and toks[i] == a and toks[i+1] == b:
                out.append(a + b); i += 2
            else:
                out.append(toks[i]); i += 1
        toks = out
    return toks


def hashed_vec(tokens, dim=256):
    v = np.zeros(dim, dtype=np.float32)
    for t in tokens:
        h = hash(t)
        v[h % dim] += 1.0
        v[(h // dim) % dim] -= 0.5
    return v / (np.linalg.norm(v) + 1e-9)


class CountLM:
    """Order-N symbol model learned by counting; backoff for unseen ctx."""

    def __init__(self, order=4):
        self.order = order
        self.ctx = {}

    def fit(self, toks):
        for i in range(1, len(toks)):
            for k in range(1, min(self.order, i) + 1):
                self.ctx.setdefault(tuple(toks[i-k:i]), Counter())[toks[i]] += 1

    def _dist(self, ctx):
        for k in range(min(self.order, len(ctx)), 0, -1):
            d = self.ctx.get(tuple(ctx[-k:]))
            if d:
                return d
        return None

    def accuracy(self, toks):
        ok = tot = 0
        for i in range(1, len(toks)):
            d = self._dist(toks[max(0, i-self.order):i])
            if d:
                tot += 1
                ok += (d.most_common(1)[0][0] == toks[i])
        return ok / max(1, tot)

    def generate(self, seed_ctx, n=80, temp=1.0, rep_penalty=0.4):
        ctx = list(seed_ctx)
        out = []
        recent = Counter()
        for _ in range(n):
            d = self._dist(ctx)
            if not d:
                break
            items = [(t, c) for t, c in d.items()]
            # repetition penalty
            ws = [c * (rep_penalty ** recent[t]) for t, c in items]
            tot = sum(ws)
            r = random.random() * tot
            acc = 0.0
            pick = items[-1][0]
            for (t, c), w in zip(items, ws):
                acc += w
                if r <= acc:
                    pick = t
                    break
            out.append(pick)
            recent[pick] += 1
            ctx = (ctx + [pick])[-self.order:]
        return out


def main():
    print("AETHER INTERFACE (fixed): real text in, the 2045 way")
    text = open("corpus.txt", encoding="utf-8", errors="ignore").read()[:400000]
    merges = learn_bpe(text, 150)
    words = re.findall(r"[a-z]+", text)[:5000]
    before = sum(len(w) + 1 for w in words)
    after = sum(len(apply_bpe(w, merges)) for w in words)
    print(f"[1] BPE by counting: {len(merges)} merges, "
          f"{before}->{after} tokens ({before/after:.2f}x)")

    v = hashed_vec(apply_bpe(words[0], merges), 256)
    print(f"[2] hashed embedding dim={len(v)} (no O(V^2))")

    syms = []
    for w in re.findall(r"[a-z]+", text):
        syms.extend(apply_bpe(w, merges)); syms.append(" ")
    lm = CountLM(4)
    cut = int(len(syms) * 0.8)
    lm.fit(syms[:cut])
    print(f"[3] self-supervised (raw, no labels): next-sym "
          f"acc={lm.accuracy(syms[cut:]):.3f} contexts={len(lm.ctx)}")

    random.seed(1)
    for seed in [["t", "h", "e"], ["t", "h"], ["a"], ["</w>", "t", "h"]]:
        out = lm.generate(seed, 60)
        s = "".join(out)
        print(f"[4] gen from {seed}: {s[:70]!r}")

    print("VERDICT: receives text (tokenizer+embedding+label-free learning),")
    print("generates without greedy loops (sampling + repetition penalty).")


if __name__ == "__main__":
    main()