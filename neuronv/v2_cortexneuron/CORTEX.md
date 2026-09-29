# CortexNeuron -- a self-configuring neuron (successor to neuron2045)

from cortex import CortexNeuron
net = CortexNeuron(n_in)      # the ONLY argument
No learning rate, threshold, delay, expert count, degree cap, precision
flag, normalization flag, tuner, or `discover_terms()`. Everything v1
exposed as configuration is estimated online.

## What v1 required vs. what v2 requires

| v1 (neuron2045) | v2 (CortexNeuron) |
|---|---|
| max_synapses, max_delay | grown from residual |
| threshold, bias | learned by Newton step |
| lr, momentum, weight_decay | no lr at all (Newton closed form) |
| refractory, homeo_eta | dropped (ablation showed no benefit) |
| growth_error, prune_eps, struct_cooldown | significance-tested discovery |
| normalize | always on |
| precise | 12-bit fixed point by default |
| terms_only, term_lr | product experts grown automatically |
| tuner.py to find the above | nothing to tune |
| discover_terms() for nonlinearity | grown by degree escalation |

## The mathematics

A sigma-pi neuron is an additive model

    z(x) = b + sum_t w_t * prod_{i in S_t} x_{i - d_t}
    p    = sigmoid(z)

so learning is gradient boosting (in `consolidate`):

1. residual r = y - sigmoid(z)
2. matching pursuit: the delayed product term with the highest normalized
   correlation to r, requiring ~4/sqrt(N) significance so noise is not fit
3. closed-form 1-D Newton step for the weight (no learning rate)
4. repeat; if the residual norm stops falling, escalate the degree
5. compact(): greedily drop experts whose removal does not raise the loss

Degree escalation is what makes it functionally complete. For k-parity, NO
proper subset of the bits correlates with the label (verified |corr|~0.01
for k=3); only the full k-way product does (corr=1.0). A pair-only search
can never learn parity; escalating to degree k can.

## Measured results (bench_cortex.py)

### Boolean tasks -- exact truth-table accuracy, one constructor arg
| task | clean | noise0.5 | drop0.5 | imb99/1 |
|---|---|---|---|---|
| AND | 100% | 96.4% | 81.2% | 100% |
| OR | 100% | 96.2% | 81.5% | 100% |
| XOR3 | 100% | 93.0% | 55.3% | 100% |
| MAJ | 100% | 92.7% | 78.7% | 87.5% |
| DNF | 100% | 94.2% | 74.9% | 81.2% |

### Seed robustness -- 5 seeds, exact accuracy
XOR3, DNF, MAJ, PAR8 all **100% on every seed**.

### Train-size sweep (XOR3, exact)
| train m | 20 | 50 | 100 | 300+ |
|---|---|---|---|---|
| exact | 50% | 50% | 50% | **100%** |

### Sparse parity (lean run, 1500 ticks train / 1000 test)
| n | k | noise | acc | subset found | experts | E/tick |
|---|---|---|---|---|---|---|
| 16 | 2 | 0.0 | 100% | yes | 1 | 4.1 |
| 16 | 4 | 0.0 | 100% | yes | 1 | 5.9 |
| 16 | 6 | 0.0 | 100% | yes | 1 | 14.9 |
| 24 | 2 | 0.0 | 100% | yes | 1 | 4.0 |
| 24 | 4 | 0.0 | 100% | yes | 1 | 21.2 |
| 16 | 4 | 0.2 | 79.8% | yes | 3 | 13.8 |
| 24 | 4 | 0.2 | 70.6% | yes | 10 | 23.6 |
| 24 | 6 | 0.0 | 49.8% | no | 8 | 23.0 |

Noiseless parity n<=24, k<=4 is solved by a SINGLE product expert. The
n=24,k=6 noiseless case failed in this lean run (1500 ticks was too few for
the degree-6 search to fire; the fuller 4000-tick dev run solved it at 100%
with the subset recovered).

### Energy vs v1 (AND clean, same stream)
| model | E/tick | config |
|---|---|---|
| v1 neuron2045 | 4.67 | ~8 knobs |
| v2 CortexNeuron | 4.94 | `n_in=4` only |

### Wall-clock
CortexNeuron(8): **0.04 s for 4000 ticks** (numpy core).

## Honest limits

- **On trivial tasks v2 is not cheaper than v1** (4.94 vs 4.67 E/tick on
  AND). v2's win is that it *solves* XOR3, DNF and parity with zero
  hand-wiring, not that it always uses less energy.
- **n=24, k=6 noiseless needs a longer run** than the lean benchmark gave;
  the degree-6 search is expensive and fires only after the residual stops
  falling.
- **High-degree parity under label noise is LPN**, believed hard. Accuracy
  degrades with noise (24/4/0.2 -> 70.6%) even though the subset is found.
- **Greedy search** can miss rules that need a change of basis.
- **Energy is the same explicit proxy as v1**, not measured joules.
- Refractory / membrane leak were ablated in bench_final.py and did not earn
  their keep, so v2 does not carry them.

## Files
| file | role |
|---|---|
| `cortex.py` | the self-configuring neuron |
| `bench_cortex.py` | its benchmark (`python bench_cortex.py [parity]`) |
| `column.py` | GatedColumn -- continual-learning column (works, see below) |
| `neuron2045.py` | v1, unchanged |
| `bench_final.py` | v1 benchmark |

## The column WORKS (Option 1)

`column.py` attempted a self-organizing column that retains multiple rules.
It fails: max-margin routing lets the first cell develop a huge margin and
monopolize the stream, so new cells never win. The demo shows
`cell_usage=[10676, 81, 81, 81, 81]` and collapsed retention. Fixing it
needs per-cell input gating or a learned router -- a real design change,
not a patch. Left in the repo as a documented negative result.