# G1 + G2 fixed: threshold basis + composition

`cortex2045_hier.py` -- `Hier2045(n_in)`. Closes the two blockers.

## Result (XOR-of-ANDs, n=12, one run)

| model | acc | search | MACs |
|---|---|---|---|
| Cortex2045 alone | 0.631 | 44.99s | many |
| **Hier2045** | **1.000** | **0.01s** | **9** |

Recovered rule: `XOR[ (4,5) & (0,1) & (2,3) ] sign=-1` -- the exact hidden
AND pairs (order within a pair and gate order are irrelevant).

## Why it failed before and works now

1. **G2 -- product cannot express AND.** `sign(x0)*sign(x1)=+1` when the two
   inputs share a sign, not when both are POSITIVE. AND is a THRESHOLD.
   Fix: `ANDGate` = `1[x_i>0 for all i in S]`, cost |S| adds, one compare.
2. **The gate finder ranked the WRONG feature.** First attempt ranked
   sign-product pairs; a true AND in an XOR-of-ANDs correlates with the label
   at P(y=1|a=1)=0.625 vs P(y=1|a=0)=0.375, but the sign-product feature does
   not carry that. Fix: rank candidate pairs by `corr(AND_{ij}, y)` -- then
   the true pairs win.
3. **G1 -- composition.** Top stage: `g'=2g-1`, and
   `XOR(g0..gk)=1 <=> prod(g') < 0`. So the second level is a single
   sign-product over gate bits -- exact, k multiplies.

## Cost

9 MACs total (3 AND gates x 2 adds + 3 combines). Search 0.01s, ~4500x faster
than Cortex2045's 44.99s on the same task, and 100% vs 63%.

## Honest scope

- One seed, n=12, 2000 train / 1000 test. Not swept.
- This closes G1 and G2 for XOR-of-ANDs of PAIRS. It does not yet handle
  deeper nesting, AND of ANDs, or mixed smooth+exact (G6/G9 remain open).

## Gap status after this work

| gap | status |
|---|---|
| G1 composition | **FIXED** (for XOR-of-ANDs) |
| G2 AND/threshold basis | **FIXED** |
| G3 correlation-blind search | **partially** -- AND feature now ranks correctly |
| G6 smooth signal | open |
| G7 search cost | open (but Hier2045 bypasses it: 0.01s) |
| G8 sample efficiency | open |
| G9 mixed exact+smooth | open |
| G4 sequence | open (research) |
| G5 symbols | open (research) |
| G10 gradient stage | decided: demoted |
| G11 CortexNeuron+Rule broken | open |
| G12 energy joules | open (hardware) |
| G13 scale | open (research) |
| G14 child inference slower | open |