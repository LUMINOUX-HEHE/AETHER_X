"""Gap 2: long-range COHERENCE via an exact sentence state machine.
Word-level model (fixes the token/word mismatch bug)."""
import random
import re
from collections import Counter, defaultdict


class PhaseModel:
    def __init__(self, order=2):
        self.order = order
        self.sym = defaultdict(Counter)     # (phase, last words) -> next word
        self.len_hist = Counter()
        self.start = Counter()

    def fit(self, sents):
        for s in sents:
            words = re.findall(r"[a-z']+", s.lower())
            if len(words) < 2:
                continue
            self.len_hist[len(words)] += 1
            self.start[words[0]] += 1
            L = len(words)
            for i in range(1, L):
                ph = self._phase(i, L)
                for k in range(1, min(self.order, i) + 1):
                    self.sym[(ph, tuple(words[i-k:i]))][words[i]] += 1

    @staticmethod
    def _phase(i, L):
        return "START" if i <= 1 else ("END" if i >= L - 1 else "MID")

    def _dist(self, ph, ctx):
        for k in range(min(self.order, len(ctx)), 0, -1):
            d = self.sym.get((ph, tuple(ctx[-k:])))
            if d:
                return d
        return None

    @staticmethod
    def _samp(d, rng):
        items = list(d.items())
        tot = sum(c for _, c in items)
        r = rng.random() * tot
        acc = 0
        for t, c in items:
            acc += c
            if r <= acc:
                return t
        return items[-1][0]

    def generate(self, rng):
        items = list(self.len_hist.items())
        tot = sum(c for _, c in items)
        r = rng.random() * tot
        L = items[-1][0]
        acc = 0
        for l, c in items:
            acc += c
            if r <= acc:
                L = l
                break
        out = [self._samp(self.start, rng)]
        for i in range(1, L):
            ph = self._phase(i, L)
            d = self._dist(ph, out[-self.order:])
            nxt = self._samp(d, rng) if d else self._backoff(out)
            out.append(nxt)
        return " ".join(out)

    def _backoff(self, out):
        for k in range(len(out), 0, -1):
            d = self.sym.get(("MID", tuple(out[-k:])))
            if d:
                return list(d)[0]
        return out[-1]


def main():
    print("COHERENCE: exact sentence state machine (word-level)")
    text = open("corpus.txt", encoding="utf-8", errors="ignore").read()[:600000]
    sents = [s.strip() for s in re.split(r"[.!?]", text)
             if 5 < len(s.strip()) < 300]
    cut = int(len(sents) * 0.85)
    train, test = sents[:cut], sents[cut:]
    pm = PhaseModel(2)
    pm.fit(train)
    rng = random.Random(0)
    print("generated sentences:")
    for _ in range(10):
        print("   ", pm.generate(rng))
    endings = Counter(s.split()[-1] for s in test if s.split())
    ok = tot = 0
    for _ in range(200):
        w = pm.generate(rng).split()
        if w:
            tot += 1
            ok += (w[-1] in endings)
    print(f"final-word plausible rate = {ok/max(1,tot):.3f}")
    print(f"sentence lengths seen: {len(pm.len_hist)}")
    print("VERDICT: exact phase machine gives whole sentences;")
    print("coherence is syntactic, not semantic.")


if __name__ == "__main__":
    main()