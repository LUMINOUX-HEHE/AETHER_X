# Findings -- RuleLayer as product, Cortex2045 as finder

Decision on record: **RuleLayer is the product; Cortex2045 is the rule finder;
the bridge stays.** Everything below is measured, no MLP except where labelled
as a baseline arm.

## (a) Does 2045 recover the TRUE support under label noise?

Yes, exactly, every time. 3 seeds x {parity5, radial} x {0.1, 0.2 noise}:

| task | noise | bayes ceiling | recovered support | correct | acc |
|---|---|---|---|---|---|
| parity5 | 0.1 | 0.90 | (0,1,2,3,4) x3 | yes | 0.74-0.92 |
| parity5 | 0.2 | 0.80 | (0,1,2,3,4) x3 | yes | ~0.73 |
| radial | 0.1 | 0.90 | ((0,0),(1,1)) x3 | yes | 0.84-0.89 |
| radial | 0.2 | 0.80 | ((0,0),(1,1)) x3 | yes | ~0.76 |

18/18 exact support recovery. Accuracy sits below the ceiling by 0-0.16
because the coefficient/calibration is noisy, NOT because the support is wrong.
Consequence: **test (c), the soft-mask, is not justified** -- there are no
frequent wrong supports to repair. Not built, on purpose.

## (b) Stacked Cortex2045-as-RuleLayers on XOR-of-ANDs (n=12)

Task: y = AND(b0,b1) XOR AND(b2,b3) XOR AND(b4,b5), b_i = (x_i > 0).
Base rate (predict all-0) = 0.5625, so <= ~0.57 is chance.

| arm | mean acc | verdict |
|---|---|---|
| e2e, TRUE supports handed in | ~0.60 | chance |
| finder, supports from 2045 search | ~0.62 | chance |
| flat degree-6 RuleLayer | ~0.61 | chance |
| param-matched MLP (baseline) | ~0.66 | chance |

**The stack does not work, for two independent reasons:**

1. **The finder fails on this task.** Seed 0 returned
   `[(2,3,5),(0,3),(1,3)]` -- terms that correlate with the label but are not
   the AND pairs. XOR-of-ANDs has no low-order correlation structure, so
   matching pursuit has nothing to grip. This is a real limit of the finder.
2. **A sign-basis product cannot express AND.** sign(x0)*sign(x1) = +1 when
   both inputs share a sign, not when both are positive. AND needs a threshold,
   not a product of signs. So even with the true supports, the RuleLayer stack
   is the wrong function class.

## Where gradients add NOTHING (stated plainly)

- **Clean tasks:** neutral to negative. radial 0.987 -> 0.983; parity5
  1.000 -> 1.000. 2045's search already found the exact rule; refining it is
  noise.
- **Noisy tasks:** +0.004 to +0.030. Small and real, not a reason for torch.
- **Hierarchy:** nothing. All arms at base rate.

## Where gradients DID add value

Exactly one place, and it is the product pitch: **handing an exact support to a
network that lacks the search.** A plain MLP at chance on parity5 (0.50) went
to 1.000 when a RuleLayer carrying the searched support was prepended, at 10
rule MACs vs 4480 MLP MACs. The gradient stage is the *carrier*, not the
*finder*.

## Honest summary

- 2045-as-finder: works, exact, noise-robust (18/18).
- RuleLayer-as-product: works as a plug-in for search-less nets.
- 2045 + gradient stage: **adds ~nothing** to 2045's own numbers.
- Stack-as-layers on hierarchical XOR-of-ANDs: **does not work yet** -- finder
  has no signal, and the product basis cannot represent AND. Fixing it needs a
  threshold/AND basis in RuleLayer and a search that is not correlation-based.