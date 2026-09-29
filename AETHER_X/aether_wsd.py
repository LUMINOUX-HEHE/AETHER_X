"""Gap: POLYSEMY, the 2045 way.

Insight: polysemy IS ambiguity (like aether_amb4). Don't pick one sense;
WEIGHT them by context counting, and traverse carrying the weights.
Meaning = a weighted position, not a point.
"""
import re
from collections import Counter, defaultdict
from nltk.corpus import wordnet as wn

TEXT = re.sub(r"[^a-z\s]", " ",
              open("corpus.txt", encoding="utf-8",
                   errors="ignore").read()[:1200000].lower())
toks = [w for w in TEXT.split() if len(w) >= 3]
CTX = defaultdict(Counter)
W = 4
for i, w in enumerate(toks):
    for j in range(max(0, i - W), min(len(toks), i + W + 1)):
        if j != i:
            CTX[w][toks[j]] += 1
print("context words:", len(CTX))


def sense_weight(word, ss):
    neigh = CTX.get(word)
    if not neigh:
        return 1.0
    tot = sum(neigh.values()) or 1
    score = 0.0
    cand = set()
    for h in ss.hypernyms():
        cand.update(l.lower().replace("_", " ") for l in h.lemma_names())
        for ex in h.examples()[:3]:
            cand.update(re.findall(r"[a-z]+", ex.lower()))
    for t in cand:
        score += neigh.get(t, 0) / tot
    return 1.0 + score * 100.0


def senses(word):
    return wn.synsets(word, pos=wn.NOUN)[:8]


def weighted_ancestors(word, depth=3):
    ss = senses(word)
    if not ss:
        return {}
    ws = [sense_weight(word, s) for s in ss]
    tot = sum(ws) or 1.0
    mass = defaultdict(float)
    for s, w in zip(ss, ws):
        frontier = [(s, w / tot)]
        seen = set()
        for _ in range(depth):
            nxt = []
            for node, m in frontier:
                for h in node.hypernyms():
                    key = h.name()
                    if key in seen:
                        continue
                    seen.add(key)
                    mass[key] += m
                    nxt.append((h, m))
            frontier = nxt
    for root in ("entity.n.01", "physical_entity.n.01", "abstraction.n.06",
                 "object.n.01", "whole.n.02", "causal_agent.n.01"):
        mass.pop(root, None)
    return dict(mass)


def shared(a, b):
    ma, mb = weighted_ancestors(a), weighted_ancestors(b)
    return sum(min(ma[k], mb[k]) for k in set(ma) & set(mb))


def main():
    print("=" * 66)
    print("POLYSEMY, 2045 way: weighted senses + shared mass")
    print("=" * 66)
    print("\n[1] sense weights by context (inspectable):")
    for w in ["dog", "ship", "king", "bank"]:
        ss = senses(w)
        ws = [sense_weight(w, s) for s in ss]
        tot = sum(ws) or 1
        top = sorted(zip(ss, ws), key=lambda x: -x[1])[:3]
        print(f"    {w}: " + ", ".join(
            f"{s.name().split('.')[0]}({x/tot:.2f})" for s, x in top))

    print("\n[2] shared mass (weighted), not boolean:")
    tests = [("dog", "cat", True), ("ship", "boat", True),
             ("king", "queen", True), ("hammer", "saw", True),
             ("doctor", "nurse", True), ("oak", "rose", True),
             ("dog", "ship", False), ("king", "hammer", False)]
    ok = 0
    for a, b, expect in tests:
        m = shared(a, b)
        r = m >= 0.15
        ok += (r == expect)
        tag = "OK" if r == expect else "WRONG"
        print(f"    {a}~{b}: mass={m:.3f} -> {r} (expect {expect}) [{tag}]")
    print(f"\n  correct: {ok}/{len(tests)}")
    print("\nVERDICT: senses weighted by context counting (no gradient,")
    print("readable); query returns shared mass; unrelated -> ~0.")


if __name__ == "__main__":
    main()