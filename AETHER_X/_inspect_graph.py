import aether_understanding as a

items = []
for (h, rel), ts in a.edges.items():
    for t, c in ts.items():
        items.append((c, h, rel, t))
items.sort(reverse=True)
print("top edges overall:")
for c, h, rel, t in items[:20]:
    print(f"  {h} {rel} {t}  ({c})")
print("total edges:", len(items))