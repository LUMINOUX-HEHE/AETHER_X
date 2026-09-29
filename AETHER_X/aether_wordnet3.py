"""SCALE the semantic graph from REAL WordNet hypernyms."""
import time
from collections import Counter, defaultdict
from nltk.corpus import wordnet as wn

t0 = time.perf_counter()
edges = defaultdict(Counter)      # word -> its hypernyms (is-a)
members = defaultdict(Counter)    # hypernym -> its hyponyms

n_syn = 0
for ss in wn.all_synsets():
    n_syn += 1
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
print(f"synsets: {n_syn}")
print(f"graph: {len(edges)} nodes, {ne} edges, {len(members)} classes "
      f"({time.perf_counter()-t0:.1f}s)")


def classes(w):
    return [t for t, _ in edges.get(w, Counter()).most_common(6)]


def all_ancestors(w, depth=8):
    out, frontier = set(), [w]
    for _ in range(depth):
        nxt = set()
        for x in frontier:
            for c in edges.get(x, Counter()):
                if c not in out:
                    out.add(c)
                    nxt.add(c)
        frontier = nxt
        if not frontier:
            break
    return out


def siblings(w, k=8):
    out = Counter()
    for cls in edges.get(w, Counter()):
        for o, oc in members.get(cls, Counter()).most_common(500):
            if o != w:
                out[o] += oc
    return [x for x, _ in out.most_common(k)]


print("\n[1] what is X? (hypernyms):")
for w in ["dog", "ship", "king", "hammer", "rose", "river", "doctor"]:
    c = classes(w)
    if c:
        print(f"    {w}: {c}")

print("\n[2] X is like... (siblings):")
for w in ["dog", "ship", "king", "hammer"]:
    s = siblings(w)
    if s:
        print(f"    {w}: {s}")

print("\n[3] shared-ancestor semantic queries (deep):")
tests = [("dog", "cat"), ("ship", "boat"), ("king", "queen"),
         ("hammer", "saw"), ("doctor", "nurse"), ("oak", "rose"),
         ("dog", "ship")]
yes = 0
for a, b in tests:
    shared = all_ancestors(a) & all_ancestors(b)
    # ignore the trivial root
    shared = {s for s in shared if s not in ("entity", "physical_entity")}
    r = bool(shared)
    yes += r
    ex = list(shared)[:3]
    print(f"    {a} ~ {b}: {r}   shared={ex}")
print(f"    related rate: {yes}/{len(tests)} (last pair SHOULD be False)")