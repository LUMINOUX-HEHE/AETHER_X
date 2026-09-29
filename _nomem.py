p = "cortex.py"
s = open(p, encoding="utf-8").read()
old = """                combos = list(itertools.combinations(active, d))
                cap = _MAX_CANDS if d <= 3 else 400
                if len(combos) > cap:
                    combos = random.sample(combos, cap)
                if not combos:
                    continue"""
new = """                cap = _MAX_CANDS if d <= 3 else 400
                total = math.comb(len(active), d)
                if total <= cap:
                    combos = list(itertools.combinations(active, d))
                else:
                    # sample random subsets WITHOUT materializing C(n,d)
                    combos = []
                    seen = set()
                    while len(combos) < cap:
                        c = tuple(sorted(random.sample(active, d)))
                        if c not in seen:
                            seen.add(c)
                            combos.append(c)
                if not combos:
                    continue"""
assert old in s, "combos block not found"
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("no-materialize fix applied")