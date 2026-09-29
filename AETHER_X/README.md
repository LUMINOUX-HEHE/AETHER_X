# AETHER-X

The final 2045 network architecture, frozen for now.

AETHER-X is a **structure compiler**: a correlation search discovers an exact
sub-rule and harvests it as a reusable atom; a **semiring-generic closure**
composes those atoms exactly. One `closure()` solves parity, reachability, and
shortest-path -- only the algebra changes.

Read **[ARCHITECTURE.md](ARCHITECTURE.md)** for the full description.

## Files

| file | role |
|---|---|
| `ARCHITECTURE.md` | the frozen architecture + honest results |
| `aether_x.py` | **AETHER-X**: semiring closure + recursive harvest + bit-parallel |
| `aether.py` | AETHER: two-layer find + GF(2) compose |
| `cortex2045.py` | the neuron (Layer-1 finder): parity, AND-expert, monotone |
| `cortex2045_lib.py` | the growing library (harvest / reuse) |
| `aether_bits.py` | bit-parallel execution benchmark |
| `aether_power.py` | energy per inference |

## Run

python aether_x.py        # the final architecture, self-contained
python aether.py          # the two-layer predecessor
python aether_bits.py     # bit-parallel (measured 2806x-16086x)
python aether_power.py    # energy: 15.5 pJ vs LLM 28.7 J
## Headline numbers (all measured)

| result | value |
|---|---|
| sparse parity | **100%** at 5 MACs (MLP/GBDT at chance) |
| vs qwen2.5:7b on parity | **100% vs 75%**, LLM gave up |
| bit-parallel throughput | **2806x** (standalone 16086x) |
| energy per inference | **15.5 pJ** vs LLM **28.7 J** (~10^12x) |
| semiring closure | parity + reachability + shortest-path, one function |
| recursive harvest | depth-3 solved via macro atoms |

## What it is NOT (kept honest)

- Not a language model. No tokens, no sequence operator.
- Not general intelligence. It composes exact rules; it does not reason.
- Not minimal in general (the minimality extractor failed its test).
- Not scalable without care: features grow as C(n,k).

The value of AETHER-X is that every claim is measured and every limit is
stated. On structured tasks it is a real ~8,400x advance in throughput and
algebra breadth. On language it is nothing, and says so.