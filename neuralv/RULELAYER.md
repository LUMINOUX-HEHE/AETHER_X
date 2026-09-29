# RuleLayer -- the differentiable rule layer, and how it relates to 2045

## What it is

`rule_layer.py` is a PyTorch `nn.Module`. It turns terms that Cortex2045
*discovered* (via GF(2) / matching pursuit) into a differentiable, composable
feature layer:

    y = b + w_skip . x + sum_t  w_t * prod_{i in S_t}  f(x_i)

with the support `S_t` **frozen** and `w_t` (and optionally continuous
exponents) **learned by gradient**. `formula()` prints the sparse polynomial;
`macs()` counts forward multiply-adds with shared subterms counted once.

## Does it work with Cortex2045? -- the precise answer

**It cannot run INSIDE Cortex2045.** Cortex2045's `step`/`learn`/`consolidate`
are pure NumPy; `RuleLayer` is `torch.nn.Module`. Two runtimes. Calling a torch
module inside the hot loop would drag torch into every tick.

**It DOES run WITH Cortex2045**, as a two-stage bridge implemented in
`cortex2045.py`:

    Cortex2045.to_rule_layer()    # seed a RuleLayer from discovered supports
    Cortex2045.fit_rule_layer()   # Adam on coeffs/exponents (torch)
    Cortex2045.load_rule_layer()  # write coeffs back into the NumPy experts

Measured (parity of a hidden 3-subset, n=6, Gaussian inputs):

| stage | test acc |
|---|---|
| 2045 search + native execution | 1.000 |
| RuleLayer refined (sign basis) | 1.000 |
| coeffs loaded back into 2045 | 1.000 |

## The honest limits

1. **Basis gap.** `RuleLayer` can use the SIGN (Walsh) basis `prod(sign x_i)`,
   which is what parity actually is. `CortexNeuron.Expert` computes
   `prod(x_i)`. A Walsh coefficient therefore has **no Expert representation**:
   loading it back scored **0.975** where the native path scores **1.000**.
   Consequence: when 2045 already holds an exact rule, `load_rule_layer` is a
   **no-op** -- the layer is an export/verify tool, not an improvement.

2. **Exponents are torch-only.** `Expert` stores integer monomials, so learned
   fractional exponents cannot round-trip. Only coefficients and bias come back.

3. **Improving an exact rule makes it worse.** Refining an already-exact parity
   rule to fractional powers turned 100% into 94.6%. `fit_rule_layer` now
   freezes exponents at 1.0 when `_exact` is set.

## Where it genuinely wins

- **As a plug-in for other networks.** A plain MLP scored **0.798** on parity5;
  the *same* MLP with `RuleLayer` prepended scored **1.000**, at 10 MACs for the
  rule vs 4,480 for the MLP. This is the "fixes the sparse-parity barrier for
  any network" pitch, and it is measured.
- **On inexact searches.** When 2045's discrete search is imperfect, gradient
  refinement of the same supports can improve it. This is the case where the
  bridge actually helps 2045 rather than just re-expressing it.
- **Interpretability / verification.** `formula()` emits the exact sparse
  polynomial; `_exact` is a certificate that can gate abstention.

## Summary

RuleLayer works *with* Cortex2045 (search finds, gradient refines, coefficients
return). It does not work *inside* it (NumPy vs torch). For exact rules it is a
verifier, not a booster. For parity on a generic net it is the whole ballgame.