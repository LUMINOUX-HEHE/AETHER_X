"""SCALE, v4: first-NOUN-sense hypernyms + bounded-depth queries."""
import time
from collections import Counter, defaultdict
from nltk.corpus import wordnet as wn

t0 = time.perf_counter()
edges = defaultdict(Counter)
members = defaultdict(Counter)

for ss in wn.all_synsets(pos=wn.NOUN):          # nouns only: kills verb noise
    for name in ss.lemma_names():
        w = name.lower().replace("_", " ")
        if len(w) < 3 or " " in w:
            continue
        for h in ss.hypernyms():
            for hn in h.lemma_names():
                hn = hn.lower().replace("_", " ")
                if len(hn) < 3 or " " in hn or hn == w:
                    continue
                edges[w][hn] += 1
                members[hn][w] += 1

ne = sum(len(v) for v in edges.values())
print(f"graph: {len(edges)} nodes, {ne} edges, {len(members)} classes "
      f"({time.perf_counter()-t0:.1f}s)")


def classes(w, k=5):
    return [t for t, _ in edges.get(w, Counter()).most_common(k)]


def ancestors(w, depth=3):
    out, frontier = set(), [w]
    for _ in range(depth):
        nxt = set()
        for x in frontier:
            for c in edges.get(x, Counter()):
                if c not in out:
                    out.add(c)
                    nxt.add(c)
        frontier = nxt
    return out


def sib(w, k=8):
    out = Counter()
    for cls in classes(w, 3):
        for o, oc in members.get(cls, Counter()).most_common(1000):
            if o != w:
                out[o] += oc
    return [x for x, _ in out.most_common(k)]


print("\n[1] what is X? (noun hypernyms):")
for w in ["dog", "ship", "king", "hammer", "rose", "river", "doctor",
          "oak", "cat", "boat", "queen", "saw", "nurse"]:
    c = classes(w)
    if c:
        print(f"    {w}: {c}")

print("\n[2] X is like... (siblings):")
for w in ["dog", "ship", "king", "hammer"]:
    print(f"    {w}: {sib(w)}")

print("\n[3] bounded-depth shared-ancestor queries:")
tests = [("dog", "cat", True), ("ship", "boat", True),
         ("king", "queen", True), ("hammer", "saw", True),
         ("doctor", "nurse", True), ("oak", "rose", True),
         ("dog", "ship", False), ("king", "hammer", False)]
ok = 0
for a, b, expect in tests:
    shared = ancestors(a, 3) & ancestors(b, 3)
    r = bool(shared)
    ok += (r == expect)
    tag = "OK" if r == expect else "WRONG"
    print(f"    {a} ~ {b}: {r} (expect {expect}) [{tag}]  "
          f"{list(shared)[:2]}")
print(f"\n  correct: {ok}/{len(tests)}")