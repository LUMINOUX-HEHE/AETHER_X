# neuronv -- frozen neuron versions

Three generations of the neuron work, each frozen in its own folder.

## v1_neuron2045
The original "2045 neuron" (historical baseline).

| file | role |
|---|---|
| neuron2045.py | sparse pool, delay taps, per-synapse Adam, structural plasticity |
| benchmark.py | original fair dense-vs-2045 benchmark |
| bench_final.py | full 12-section adversarial benchmark |
| bench_final_out.txt | frozen results of bench_final |
| compare.py | dense 2026 vs 2045 head-to-head |
| parity2045.py | Walsh/GF(2) sparse-parity solver |
| tuner.py | hyperparameter search (20+ knobs) |
| FREEZE.md | frozen v1 results + known limitations |

Status: **retired** (superseded by v2). 20+ config knobs; fails XOR3/parity.

## v2_cortexneuron
The self-configuring neuron. ONE constructor argument: `CortexNeuron(n_in)`.

| file | role |
|---|---|
| cortex.py | the neuron: degree escalation, linear+product experts, GF(2) parity, compact |
| bench_cortex.py | benchmark (`python bench_cortex.py [parity]`) |
| bench_cortex_out.txt | frozen results |
| CORTEX.md | design + measured results + honest limits |

Verified (neuron-level):
- sample efficiency: parity at **32 samples** vs MLP's 100 (3x)
- high-degree parity: n=24 k=6 **100%, 0.1s, 1 expert**
- label-noise parity: recovers rule at **30% noise**, 99.5%
- speed: **faster than a perceptron at n=20/50/100**
- no config: one arg, no tuner, no discover_terms

## v3_gatedcolumn
Self-organizing column that retains many rules (no catastrophic forgetting).

| file | role |
|---|---|
| column.py | GatedColumn: per-cell receptive-field gating + coverage-first routing |
| cortex.py | copy of the v2 neuron (dependency) |

Verified: 4 rules (XOR3/DNF/MAJ/PAR8) on disjoint blocks retained at
**100%**, 3 seeds, both blocked and interleaved order, 4 cells grown.

## Scope note
Neuron-level aspects only. Network-level (depth, attention, scale) and
task-level (language/vision) are out of scope -- no 2045 network exists yet.

## Honest limits (see CORTEX.md)
- LPN hardness beyond the tested k/sample regime
- greedy search can miss basis-change rules
- energy is an explicit proxy, not measured joules
- contradictory rules on the same inputs cannot be retained (theorem)