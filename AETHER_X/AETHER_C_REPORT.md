# AETHER_C — the upgraded neuron

**One line:** dense neurons approximate and hope; AetherCNeuron identifies the
exact rule and executes it. On exact-rule (computation) tasks it wins on
accuracy, size, and compute; on perception tasks dense nets are the right tool.

Status: **working, measured.** 1.000 exact across seeds and two task
structures; sub-nanosecond per sample in bit-parallel batches.

---

## 1. What AetherCNeuron is

A single self-contained class (`AetherCNeuron` in `aether_c.py`) with all
three pieces inside one object:

| piece | method(s) |
|---|---|
| **finder** | `_feature_names`, `_col`, `_to_int`, `_solve`, `fit` |
| **exact solver** | `_solve` (GF(2) basis + back-substitution) |
| **bit-parallel evaluator** | `pack`, `_plane_of`, `predict_planes`, `unpack`, `predict_fast`, `score_fast` |

- **Finder** — a structural sparse GF(2) solve. No correlation, no greedy
  margin. It builds a row-echelon basis over feature columns, reduces the
  target `y`, and reads off the exact combination. This is what fixed the
  thing that made Cortex2045 fail: correlation sees nothing on a flat Walsh
  spectrum (parity), so it picked noise and poisoned the solve.
- **Solver** — exact. If `y` reduces to 0 it is in the span; back-substitution
  returns the minimal-ish combination. 1.000, no approximation.
- **Evaluator** — bit-parallel. Pack N samples into one Python int (bit b =
  sample b); every XOR/AND is one instruction over the whole batch. Per-sample
  cost = (gates + call overhead)/N.

Boolean only. Inputs are 0/1 or sign bits. No gradient, no epochs.

---

## 2. Head-to-head vs dense neurons

### Task 1 — PARITY XOR AND XOR AND (n=16, base_rate 0.543)

| arm | acc | params | fit (s) | MACs/sample |
|---|---|---|---|---|
| dense perceptron | 0.469 | 17 | 0.028 | 16 |
| dense MLP 2×64 | 0.514 | 5,313 | 2.001 | 6,208 |
| **AetherCNeuron** | **1.000** | **7** | **0.0106** | **8** |

### Task 2 — a&b XOR c&d XOR parity(e,f,g) (n=16, base_rate 0.560)

| arm | acc | params | fit (s) | MACs/sample |
|---|---|---|---|---|
| dense perceptron | 0.514 | 17 | 0.100 | 16 |
| dense MLP 2×64 | 0.451 | 5,313 | 2.074 | 6,208 |
| **AetherCNeuron** | **1.000** | **5** | **0.0109** | **6** |

### Sample efficiency (samples to reach 1.000 test accuracy)

| task | AetherCNeuron |
|---|---|
| PARITY XOR AND XOR AND | **128** |
| a&b XOR c&d XOR parity | **64** |

Dense arms never reach 1.000 even with 525 training samples.

### Recovered support (task 1)
`[(0,), (1,), (2,), (3,), (4,), (5,6), (7,8)]` — exactly the true rule:
parity of bits 0–4 XOR AND(5,6) XOR AND(7,8). Not one noise bit.

---

## 3. Speed (bit-parallel), measured

`AetherCNeuron` in-class evaluator, `predict_planes`, 7-feature rule:

| batch N | per-sample |
|---|---|
| 175 | 6.41 ns |
| 1,750 | 0.808 ns |
| 17,500 | 0.178 ns |
| 175,000 | 0.092 ns |
| 875,000 | **0.078 ns** |

Sub-nanosecond per sample from N≥1,750; falls as the batch grows. This is
amortized batch throughput, the correct use of bit-parallelism. A single
sample is ~1 µs per call (fixed Python call overhead).

`predict == predict_fast` (scalar vs packed) → **True** every run.

---

## 4. What each unit IS

| dimension | dense neuron | AetherCNeuron |
|---|---|---|
| stores | a weight per input (17–5,313) | the support — 5–7 feature names |
| computes | dot products (16–6,208 MACs) | one XOR/AND gate chain (6–8 gates) |
| learns | gradient descent, many epochs | one-shot structural GF(2) solve |
| answer | a smooth approximation | the exact rule |
| on these tasks | chance (0.45–0.51) | 1.000 |

**The difference in kind.** Dense neurons approximate a function as a smooth
surface and need data + gradient to fit it. AetherCNeuron identifies the exact
rule and executes it. On computation-like tasks that is not a speedup — it is
the correct function class: XOR/parity is not linearly separable, so dense
nets sit at chance, while the exact neuron is exact.

**Size/compute:** ~760× fewer parameters (7 vs 5,313) and ~780× less compute
per sample (8 vs 6,208 MACs), plus sub-ns batch inference.

---

## 5. Honest limits (kept attached, not hidden)

1. **Exact-rule tasks only.** This is not a general replacement for dense
   nets. On perception tasks (no exact rule to find) dense nets are correct
   and AetherCNeuron has nothing to solve.
2. **Feature family is still enumerated** — all bits + all C(n,2) pairs.
   The *selection* is exact; the *generation* is brute force. The C(n,k)
   wall stands at larger n / higher degree. This fixes discovery *quality*,
   not discovery *cost*.
3. **Boolean, noiseless.** With label noise `y` will not reduce to 0 and the
   current code returns "no fit"; that needs a residual/threshold variant.
4. **Single neuron.** The network layer (stacking AetherCNeuron units) is
   still open.
5. **Narrow sweep.** Two task families, few seeds. Strong and consistent, but
   not yet a broad benchmark.

---

## 6. How it got here (the chain of negatives that led to it)

| step | result |
|---|---|
| Cortex2045 alone | 0.440 — correlation finder, flat Walsh spectrum |
| Cortex2045 + AETHER_X | 0.000 — wrong support poisons the exact solve |
| AETHER_X with TRUE support | 1.000 — solver ceiling proven |
| **AETHER_C** (structural finder) | **1.000** — finder fixed |

The whole project converged on one fact: **discovery was the bottleneck, not
algebra, not speed.** AETHER_C is that discovery fixed.

---

## 7. Files

| file | role |
|---|---|
| `aether_c.py` | `AetherCNeuron` — finder + solver + bit-parallel evaluator |
| `aether_final.py` | tasks, standalone bit-parallel bench, scaling curve |
| `compare_neuron.py` | dense vs AetherCNeuron head-to-head (this report) |
| `aether_cortex_test.py` | the earlier Cortex2045+AETHER_X test (the negative) |

Run: `python compare_neuron.py`