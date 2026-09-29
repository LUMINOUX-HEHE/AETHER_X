# Three-way report: Cortex2045 vs MLP+RuleLayer vs CortexNeuron+RuleLayer

2 seeds, 1000 train / 500 held-out test, continuous Gaussian inputs.
Reproduce: `python bench_three.py`.

| task | Cortex2045 | MLP+RuleLayer | CortexNeuron+RuleLayer | C2045 MACs | search s |
|---|---|---|---|---|---|
| parity5 | **1.000** | 1.000 | 0.928 | 5.0 | 0.03 |
| radial | **0.987** | 0.983 | 0.500 | 5.9 | 0.14 |
| interaction | **1.000** | 1.000 | 0.981 | 2.0 | 0.03 |

## Verdict

**Cortex2045 wins or ties every task, at 2-6 MACs, search under 0.15s.**

- **Cortex2045** -- best. Exact on parity5 and interaction, 98.7% on radial.
- **MLP+RuleLayer** -- ties only because it is HANDED the same searched
  support. Alone (no search) the MLP is at chance on parity. It is the carrier,
  not the finder; it cannot exceed the support it is given.
- **CortexNeuron+RuleLayer** -- strictly worse, and BROKEN on radial (0.500).
  Root cause: loading raw-monomial RuleLayer coefficients back into a
  CortexNeuron that runs on NORMALIZED inputs corrupts the model. The basis
  mismatch was closed for the exact sign/Walsh path but NOT for the general
  load-back path. Do not use this arm.

## Conclusion

On these tasks the best configuration is **Cortex2045 alone** -- it needs no
gradient stage. The gradient stage's only demonstrated value is transferring a
searched rule into a network that lacks the search (MLP+RuleLayer ties when
handed the rule). Inside the 2045 family it adds nothing and, for
CortexNeuron, actively harms.