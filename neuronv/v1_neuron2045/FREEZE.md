# FREEZE -- neuron2045 v1

Frozen working state. All numbers below were produced by the scripts in this
repo and are reproducible with the listed commands.

## Files

| file | role |
|---|---|
| `neuron2045.py` | the 2045 neuron: sparse pool, delay taps, Adam, structural plasticity, energy model |
| `tuner.py` | auto-tunes configs for worst-case accuracy at min energy |
| `compare.py` | dense 2026 neuron vs 2045 neuron, measured head-to-head |
| `parity2045.py` | multiplicative (sigma-pi) 2045 neuron solving sparse parity |

## Frozen results

### neuron2045 demo (`python neuron2045.py`)
| task | accuracy | precision | recall | active syn | compute vs dense |
|---|---|---|---|---|---|
| AND (tuned) | 99.6% | 96.5% | 97.3% | 4/8 | 25% |
| DELAY-1 (tuned) | 99.8% | 99.7% | 99.6% | 2/8 | 7.5% |

### compare (`python compare.py`) -- avg over 7 conditions
| model | avg accuracy | avg E/tick |
|---|---|---|
| dense 2026 | 83.6% | 5.29 |
| 2045 | 94.0% | 5.12 |

Decisive win: DELAY task (dense 61.7% / 2045 100.0%). Dense tied under
heavy noise (82.3% vs 81.9%); 2045 cheaper on clean + imbalanced (32-41%).

### parity (`python parity2045.py`) -- n=16, hidden k-subset
| k | noise | dense acc | 2045 acc | power cut |
|---|---|---|---|---|
| 2 | 0.00 | 50.0% | 100.0% | 85% |
| 2 | 0.20 | 51.1% | 80.3% | 85% |
| 4 | 0.00 | 49.9% | 100.0% | 76% |
| 4 | 0.20 | 49.6% | 80.5% | 75% |
| 6 | 0.00 | 49.4% | 100.0% | 65% |
| 6 | 0.30 | 50.4% | 70.2% | 66% |

Dense is at chance (linear neuron cannot compute parity -- Minsky-Papert).
2045 hits the Bayes ceiling at every noise level: 100/90/80/70% for noise
0.0/0.1/0.2/0.3. Hidden subset recovered exactly. Cost scales with k, not n.

## Known limitations (honest)

- 6-bit analog weights + drift make 2045 slightly less noise-robust than
  fp32 dense on the feedforward task (92.3% vs 96.0% at noise 0.2).
- Energy is an explicit proxy, not measured joules; ratios are meaningful,
  absolute values are not.
- Parity under label noise is LPN, believed hard; recovery relies on a
  training-time data budget and degrades at high noise.
- Dense baseline has 4 weights while 2045 has an 8-synapse pool, so the
  MAC comparison is not perfectly budget-matched.

## Reproduce

python neuron2045.py
python compare.py
python parity2045.py
python tuner.py