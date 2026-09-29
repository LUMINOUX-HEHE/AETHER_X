# Decision: RuleLayer is dropped as a product

## The test (one run, `bench_decision_fast.py`)

Mixed task, n=24: hidden sparse parity on {0,1,2,3} XOR a smooth nonlinear
signal on {4,5,6,7}, with 16 pure-noise distractors (8..23). One seed.

| arm | acc | notes |
|---|---|---|
| **Cortex2045** | **0.637** | support found (0,1,2,3,6); search 159.9s |
| GBDT | 0.497 | ~base rate |
| MLP+RuleLayer | 0.487 | supports from 2045 |
| MLP (tuned) | 0.440 | below base rate |

Base rate ~0.50 (balanced XOR). **Cortex2045 wins.**

## The rule, applied

Pre-agreed decision rule:

> If Cortex2045 alone wins or ties: drop RuleLayer as a product. Keep it as a
> small export and verify tool (`formula()`, the `_exact` certificate) and
> stop investing in it.

Trigger fired. **RuleLayer is demoted to an export/verify utility. No further
investment as a product.**

## Honest caveats (so this is not over-read)

1. **Nobody solved the task.** Cortex2045 at 0.637 is above chance but far from
   1.0. It recovered the parity bits {0,1,2,3} but added a wrong index (6) and
   did not model the smooth part. The mixed task remains open.
2. **Search cost exploded.** 159.9s for one run at n=24. The
   combinations-with-replacement search is expensive at higher n; this is a
   real efficiency problem, independent of the decision.
3. One run, one seed. The margin (0.637 vs ~0.50) is clear but not swept.

## What RuleLayer keeps doing

- `formula()` -- readable sparse polynomial for a found rule.
- `_exact` -- a certificate that a rule is exact (enables abstention).
- `fit_rule_layer` / `load_rule_layer` -- retained, not deleted, but no longer
  a product direction.

## Consequence

Best 2045 network = **Cortex2045 alone**. The gradient stage is a carrier to
other nets, never better than Cortex2045 itself. The open problem is the
smooth-signal side of the neuron (GBDT-level performance on dense continuous
structure), not the rule layer.