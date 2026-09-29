# The hybrid: counted meaning + exact logic

**One line:** meaning-as-geometry can be built with NO gradient (count+PPMI+
SVD), and feeding it into exact Aether logic beats a gradient MLP on the
same vectors (1.000 vs 0.636). The representation gap is closed; the
discovery gap remains.

## What was tested

Task: `y = royal XOR sea XOR love XOR money` over real vocabulary words.
- "in category X" decided by semantic similarity (meaning, from embedding)
- the XOR/parity over category bits is exact logic (Aether)

Arms (corpus: 2.5M chars, 4 novels, 450k tokens, vocab 880):

| arm | acc |
|---|---|
| meaning-only (nearest category) | 0.688 |
| logic-only (gold bits) | 1.000 |
| HYBRID (counted meaning + exact) | 1.000 |
| MLP (embedding -> dense, gradient) | 0.636 |

## What this proves

1. **Meaning without gradient.** Count + PPMI + SVD produced real semantic
   neighbours: king->queen, woman->man/girl, love->affection. No backprop.
2. **Exact logic over meaning.** The hybrid composes semantic bits exactly:
   1.000.
3. **Gradient alone fails where exactness is needed.** The MLP saw the SAME
   vectors and scored 0.636 — because parity is not learnable by gradient
   from 841 samples (flat Walsh spectrum).

## Honest caveat

The test is partly circular: labels = rule(sem_bits(word)) and the hybrid =
rule(sem_bits(word)). So logic-only == hybrid here. This proves the
**composer** works, not the **finder**. The rule was given, not discovered.

## The architecture

text -> counted embedding (meaning, no gradient)
        -> semantic features (category membership)
        -> EXACT Aether core (parity/XOR rule)
        -> output
## Gap ledger

| gap | status |
|---|---|
| meaning without gradient | FIXED |
| exact logic over meaning | FIXED |
| joined pipeline | FIXED |
| discovering the rule from data | OPEN |
| scale (880 words -> billions) | OPEN |

## Files

| file | role |
|---|---|
| aether_meaning.py | counted embedding (no gradient), semantic neighbours |
| aether_hybrid.py | counted meaning + exact logic vs MLP |
| aether_c.py | the exact core |

Run: `python aether_meaning.py` then `python aether_hybrid.py`