import json
try:
    d = json.load(open("dictionary.json"))
    print("dictionary.json entries:", len(d))
    for k in list(d.keys())[:3]:
        print(k, "->", str(d[k])[:180])
except Exception as e:
    print("dict.json fail", repr(e)[:80])

try:
    a = json.load(open("a.json"))
    print("\na.json type:", type(a))
    if isinstance(a, dict):
        print("keys:", list(a.keys())[:5])
        k = list(a.keys())[0]
        print(k, "->", str(a[k])[:250])
except Exception as e:
    print("a.json fail", repr(e)[:80])

print("\nOxford head:")
for i, line in enumerate(open("Oxford_English_Dictionary.txt",
                              encoding="utf-8", errors="ignore")):
    if i > 8:
        break
    print(" ", line.rstrip()[:120])