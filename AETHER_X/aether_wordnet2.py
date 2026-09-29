"""SCALE the semantic graph from STRUCTURED dictionary data (wordset)."""
import json
import re
from collections import Counter, defaultdict

# wordset a.json has: word -> {meanings:[{def, speech_part}]}
raw = json.load(open("a.json"))
print("wordset entries in a.json:", len(raw))
sample = list(raw.items())[0]
print("sample:", sample[0], "->", str(sample[1])[:120])

STOP = set(("a an the of to and or in on at by for with from as is was are "
            "were be being this that these those there here who whom which "
            "what when where why how all any some no not so do does did have "
            "has had will would can could may might must shall should my "
            "your our one two very more most such only own same than too "
            "each other into over under about especially usually often "
            "sometimes any thing person people used etc").split())

NOMINAL = re.compile(r"\b(?:a|an|the)\s+([a-z]{3,})")


def genus(defs):
    for d in defs:
        for m in NOMINAL.finditer(d.lower()):
            w = m.group(1)
            if w not in STOP and len(w) > 2:
                return w
    return None


edges = defaultdict(Counter)
members = defaultdict(Counter)
for w, data in raw.items():
    w = w.lower().strip()
    if not re.fullmatch(r"[a-z]+", w) or len(w) < 3:
        continue
    defs = []
    if isinstance(data, dict):
        for m in data.get("meanings", []):
            if isinstance(m, dict) and m.get("def"):
                defs.append(m["def"])
    elif isinstance(data, str):
        defs.append(data)
    h = genus(defs)
    if h and h != w:
        edges[w][h] += 1
        members[h][w] += 1

ne = sum(len(v) for v in edges.values())
print(f"\ngraph: {len(edges)} nodes, {ne} edges, {len(members)} classes")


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


print("\n[1] what is X?")
for w in ["dog", "king", "hammer", "doctor", "oak", "rose"]:
    c = classes(w)
    if c:
        print(f"    {w}: {c}")
print("\n[2] siblings:")
for w in ["dog", "king", "hammer"]:
    s = siblings(w)
    if s:
        print(f"    {w}: {s}")
print("\n[3] semantic queries:")
yes = 0
tests = [("dog", "cat"), ("king", "queen"), ("oak", "rose")]
for a, b in tests:
    r = related(a, b)
    yes += r
    print(f"    {a} ~ {b}: {r}")
print(f"    rate: {yes}/{len(tests)}")
print("NOTE: a.json is only the 'a' shard -- ~1/26 of the dictionary.")