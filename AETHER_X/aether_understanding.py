"""Meaning the 2045 way: an EXPLICIT typed relation graph (stopword-filtered)."""
import re
from collections import Counter, defaultdict

TEXT = re.sub(r"\s+", " ", open("corpus.txt", encoding="utf-8",
                                errors="ignore").read()[:1500000].lower())
STOP = set("""he she it they we you i him her them us his hers its their
a an the and or but if of to in on at by for with from as is was are
were be been being this that these those there here who whom which what
when where why how all any some no not so do does did have has had will
would can could may might must shall should my your our one two very
more most such only own same than too don now""".split())
edges = defaultdict(Counter)
parents = defaultdict(Counter)


def add(h, rel, t):
    if h == t or len(h) < 3 or len(t) < 3 or h in STOP or t in STOP:
        return
    edges[(h, rel)][t] += 1


for m in re.finditer(r"(\w+) (?:is|was|are|were) (?:a|an) (\w+)", TEXT):
    add(m.group(1), "is-a", m.group(2))
for m in re.finditer(r"(\w+) and other (\w+)", TEXT):
    add(m.group(1), "is-a", m.group(2))
for m in re.finditer(r"(\w+) of the (\w+)", TEXT):
    add(m.group(2), "has-part", m.group(1))
for (h, rel), ts in edges.items():
    for t, c in ts.items():
        parents[(t, rel)][h] += c

ne = sum(len(v) for v in edges.values())
print(f"graph: {len(edges)} (head,rel) nodes, {ne} edges")


def top(h, rel, k=5):
    return [t for t, _ in edges.get((h, rel), Counter()).most_common(k)]


def par(w, rel="is-a", k=4):
    return [h for h, _ in parents.get((w, rel), Counter()).most_common(k)]


print("\n[1] is-a tails:")
for w in ["man", "woman", "ship", "king", "dog", "money", "love"]:
    r = top(w, "is-a")
    if r:
        print(f"    {w}: {r}")

print("\n[1b] what is X? (parents):")
for w in ["ship", "dog", "king", "money"]:
    r = par(w)
    if r:
        print(f"    {w}: {r}")


def gn(w, k=6):
    s = Counter()
    for rel in ("is-a", "has-part"):
        for p, c in parents.get((w, rel), Counter()).items():
            for o, oc in parents.get((p, rel), Counter()).items():
                if o != w:
                    s[o] += min(c, oc)
    return [x for x, _ in s.most_common(k)]


print("\n[2] graph neighbours:")
for w in ["ship", "king", "dog", "money"]:
    print(f"    {w}: {gn(w)}")


def related(a, b):
    return len(set(gn(a, 20)) & set(gn(b, 20))) > 0


print("\n[3] semantic checks:")
for a, b in [("man", "woman"), ("ship", "boat"), ("king", "queen")]:
    print(f"    {a} ~ {b}: {related(a,b)}")

print("""
VERDICT: memory/understanding = explicit typed graph.
  memory   : the graph (grows, queryable, no weights, no forgetting)
  meaning  : position in the graph, traversed exactly
  learning : pattern counting (no gradient)
  readable : every edge inspectable
  Limits: extraction noisy; shallow; KNOWLEDGE, not comprehension.
""")