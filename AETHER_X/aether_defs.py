"""Prove the 2045 memory mechanism works when DATA has definitions."""
import re
from collections import Counter, defaultdict

DOCS = """
dog is a animal
cat is a animal
horse is a animal
rose is a plant
oak is a plant
man is a person
woman is a person
king is a ruler
queen is a ruler
ship is a vessel
boat is a vessel
car is a vehicle
truck is a vehicle
dog is a pet
cat is a pet
gold is a metal
iron is a metal
hammer is a tool
saw is a tool
"""
STOP = {"a", "an", "the", "of", "to", "and", "is", "was"}
edges = defaultdict(Counter)      # w -> its classes
members = defaultdict(Counter)    # class -> its members
for m in re.finditer(r"(\w+) is a (\w+)", DOCS):
    h, t = m.group(1), m.group(2)
    if h in STOP or t in STOP:
        continue
    edges[h][t] += 1
    members[t][h] += 1

print(f"graph: {len(edges)} nodes, "
      f"{sum(len(v) for v in edges.values())} edges")


def classes(w):
    return [t for t, _ in edges.get(w, Counter()).most_common(6)]


def siblings(w):
    out = Counter()
    for cls in edges.get(w, Counter()):
        for o, oc in members.get(cls, Counter()).items():
            if o != w:
                out[o] += oc
    return [x for x, _ in out.most_common(6)]


print("\n[1] what is X? (its classes):")
for w in ["dog", "ship", "king", "hammer", "rose"]:
    print(f"    {w}: {classes(w)}")

print("\n[2] X is like... (siblings in same class):")
for w in ["dog", "ship", "king", "hammer"]:
    print(f"    {w}: {siblings(w)}")

print("\n[3] semantic queries:")
print(f"    dog~cat: {'animal' in classes('dog') and 'animal' in classes('cat')}")
print(f"    ship~boat: {'vessel' in classes('ship') and 'vessel' in classes('boat')}")
print(f"    king~queen: {'ruler' in classes('king') and 'ruler' in classes('queen')}")
print(f"    dog~ship different: {set(classes('dog')) & set(classes('ship')) == set()}")