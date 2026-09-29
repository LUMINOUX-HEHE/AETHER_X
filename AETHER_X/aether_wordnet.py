"""SCALE the semantic graph, v2: extract the GENUS (noun after 'a/an')."""
import json
import re
from collections import Counter, defaultdict

entries = json.load(open("dictionary.json"))
print("dictionary entries:", len(entries))

STOP = set(("a an the of to and or in on at by for with from as is was are "
            "were be been being this that these those there here who whom "
            "which what when where why how all any some no not so do does "
            "did have has had will would can could may might must shall "
            "should my your our one two very more most such only own same "
            "than too each other into over under about especially usually "
            "often sometimes any thing person people used etc").split())

NOMINAL = re.compile(r"\b(?:a|an|the)\s+([a-z]{3,})")


def genus(d):
    """The genus: first noun after a/an/the in the definition, skipping
    adjectives by taking the token that is itself a dictionary head or the
    first content noun."""
    d = d.lower()
    for m in NOMINAL.finditer(d):
        w = m.group(1)
        if w not in STOP and len(w) > 2:
            return w
    return None


edges = defaultdict(Counter)
members = defaultdict(Counter)
for w, d in entries.items():
    w = w.lower().strip()
    if not re.fullmatch(r"[a-z]+", w) or len(w) < 3:
        continue
    h = genus(d)
    if h and h != w:
        edges[w][h] += 1
        members[h][w] += 1

ne = sum(len(v) for v in edges.values())
print(f"graph: {len(edges)} nodes, {ne} edges, {len(members)} classes")


def classes(w):
    return [t for t, _ in edges.get(w, Counter()).most_common(5)]


def siblings(w, k=8):
    out = Counter()
    for cls in edges.get(w, Counter()):
        for o, oc in members.get(cls, Counter()).most_common(500):
            if o != w:
                out[o] += oc
    return [x for x, _ in out.most_common(k)]


def related(a, b):
    return bool(set(classes(a)) & set(classes(b)))


print("\n[1] what is X? (classes at scale):")
for w in ["dog", "ship", "king", "hammer", "rose", "river", "doctor"]:
    c = classes(w)
    if c:
        print(f"    {w}: {c}")
print("\n[2] X is like... (siblings):")
for w in ["dog", "ship", "king", "hammer"]:
    s = siblings(w)
    if s:
        print(f"    {w}: {s}")
print("\n[3] semantic queries at scale:")
yes = 0
tests = [("dog", "cat"), ("ship", "boat"), ("king", "queen"),
         ("hammer", "saw"), ("doctor", "nurse")]
for a, b in tests:
    r = related(a, b)
    yes += r
    print(f"    {a} ~ {b}: {r}")
print(f"    same-class rate: {yes}/{len(tests)}")