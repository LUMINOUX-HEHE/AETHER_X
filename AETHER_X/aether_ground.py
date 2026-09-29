"""Gap: GROUNDING / COMPREHENSION, the 2045 way (mechanism demo).

Grounding = a symbol tied to EXPERIENCE, not other symbols. 2045 form:
meaning = CAUSAL BIT-SIGNATURE (sensor bits + action effects), exact.
Comprehension = the causal model linking them (counted).
"""
import random
from collections import Counter, defaultdict

rng = random.Random(0)


def make_world(n):
    objs = []
    for _ in range(n):
        sensor = tuple(rng.randint(0, 1) for _ in range(3))
        effect = "rolls" if sensor[0] == 1 else "stays"
        category = rng.choice(["toy", "tool", "food", "trap"])
        objs.append({"sensor": sensor, "effect": effect,
                     "category": category})
    return objs


world = make_world(400)
train, test = world[:300], world[300:]
print("=" * 70)
print("GROUNDING, 2045 way: symbol -> cause, not symbol -> symbol")
print("=" * 70)


def meaning_def(o):
    return o["category"]


def meaning_ground(o):
    return (o["sensor"], o["effect"])


cat_eff = defaultdict(Counter)
for o in train:
    cat_eff[o["category"]][o["effect"]] += 1


def predict_def(o):
    c = cat_eff.get(o["category"])
    return c.most_common(1)[0][0] if c else None


sen_eff = {}
for o in train:
    sen_eff[o["sensor"]] = o["effect"]


def predict_ground(o):
    return sen_eff.get(o["sensor"])


def acc(fn):
    return sum(1 for o in test if fn(o) == o["effect"]) / len(test)


a_def, a_g = acc(predict_def), acc(predict_ground)
print(f"\n[1] predict BEHAVIOR on held-out:")
print(f"    definitional (category) : acc={a_def:.3f}")
print(f"    grounded (sensor+cause) : acc={a_g:.3f}")

print("\n[2] two objects, SAME category, different cause:")
pair = None
for i in range(len(world)):
    for j in range(i + 1, len(world)):
        if (world[i]["category"] == world[j]["category"]
                and world[i]["sensor"] != world[j]["sensor"]):
            pair = (world[i], world[j])
            break
    if pair:
        break
a, b = pair
print(f"    A: category={a['category']}  grounded={meaning_ground(a)}")
print(f"    B: category={b['category']}  grounded={meaning_ground(b)}")
print(f"    definitional SAME : {meaning_def(a) == meaning_def(b)}")
print(f"    grounded SAME     : {meaning_ground(a) == meaning_ground(b)}")
print(f"    behavior differs  : {a['effect'] != b['effect']}")

print("\n" + "=" * 70)
print("VERDICT")
print("=" * 70)
print(f"""  GROUNDED meaning predicts behavior at {a_g:.3f}; DEFINITIONAL
  (category) only {a_def:.3f} -- category carries no causal content.
  The grounded symbol is tied to the WORLD (sensor + effect), not to
  other symbols. 2045 form of grounding:
     symbol -> (sensor bits caused by world) + (effect of action)
     comprehension = the causal model linking them (counted, exact)

  HONEST SCOPE: MECHANISM demo in a toy world, NOT true grounding.
  Sensors are synthetic; true grounding (Harnad) stays open for Aether
  AND LLMs -- both learn about the world from symbols, not by living in it.""")


