# AETHER-TRAIN — the trainable network of Aether neurons

**One line:** input → exact hidden layer (fit by search) → head (fit by
gradient) → output. A real trainable network built from Aether neurons.

Status: **working and trainable.** 1.000 vs MLP 0.544 on the Boolean task,
0.80s vs 2.60s.

---

## 1. Why the network is split in two

A GF(2) solve is discrete — **no gradient can flow through it**. So an exact
network cannot be trained end-to-end by backprop. The architecture separates
the two jobs, which is exactly what makes it trainable:

input ──► HIDDEN: bank of AetherCNeuron units ──► HEAD: gradient net ──► output
          each fit by SEARCH (exact rule)         fit by GRADIENT (Adam)
- **Hidden layer** — each unit has a receptive field (a subset of inputs) and
  an `AetherCNeuron`. `fit` runs the exact structural GF(2) solve on that
  field; the unit emits one exact bit.
- **Head** — a small MLP/linear over `[exact bits + raw inputs]`, trained by
  Adam to combine them.
- **`fit()`** trains both (search then gradient). **`predict()`** runs
  input → output. This is a normal network interface.

---

## 2. Measured results (Boolean task)

Task: n=16, `y = PARITY(0..4) XOR AND(5,6) XOR AND(7,8)`, cols 8–15 noise.
train=750, test=250, base_rate=0.548.

| field | units solved | test acc | time |
|---|---|---|---|
| 6 | 0/12 | 0.484 | 2.86s |
| 9 (random) | 0/12 | 0.484 | 0.67s |
| **16 (full)** | **12/12** | **1.000** | **0.80s** |
| MLP baseline | — | 0.544 | 2.60s |

---

## 3. The design rule (the key finding)

A hidden unit solves only if its receptive field **contains the entire
support** of the rule.

- field=6 cannot see all of cols 0–8 → 0 units solve → chance.
- field=9 random subsets still don't happen to contain {0..8} → 0 solve.
- field=16 (all columns) covers the support → 12/12 solve → **1.000**.

So coverage, not just field size, is what matters. For large n you need
**structured** fields (sliding windows, or fields that grow until each unit
solves) — this is the scaling frontier.

---

## 4. Honest scope

1. **Exact (Boolean) targets only.** A smooth/continuous component makes the
   target un-fittable by any exact unit. Measured: the mixed task gave
   **0/24 units solved** and the network collapsed. There, a dense MLP is the
   right tool.
2. **Coverage required.** Random receptive fields do not reliably contain the
   support; full or structured fields do.
3. **Search is the hidden-layer "training."** The head trains by gradient;
   the exact layer is fit by search. Two kinds of learning in one network.

---

## 5. How it relates to dense networks

| | dense network | AETHER-TRAIN |
|---|---|---|
| hidden layer | weights, gradient | exact rules, search |
| head | weights, gradient | weights, gradient |
| learns parity | no (chance) | yes (exact) |
| needs backprop through all layers | yes | only the head |
| right for | perception | exact/computation tasks |

**The split is the point:** search the exact structure, train the
combination. Gradient and exactness are separated because they must be.

---

## 6. Files

| file | role |
|---|---|
| `aether_train.py` | `AetherTrainNet` — the trainable network + field sweep |
| `aether_c.py` | `AetherCNeuron` — the exact hidden unit |
| `aether_2045.py` | DAG/circuit network (assembled, not trained) |
| `compare_neuron.py` | single neuron vs dense (the earlier head-to-head) |

Run: `python aether_train.py`

---

## 7. The frontier

The network trains and works on Boolean tasks. What is **not** solved:
- **continuous targets** — exact units can't fit them; needs differentiable
  leaves (RuleLayer-style) as a hybrid.
- **scaling the field** — full coverage is O(n); structured fields to keep
  coverage cheap at large n is open.
- **deep stacking** — this is one hidden layer; multiple searched layers is
  the next step.