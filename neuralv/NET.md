# GraphNet -- a 2045 network of CortexNeurons on an arbitrary DAG

The first *network* built on the v2/v3 neuron. No layers, no fixed shape: a
growing DAG where every node is a CortexNeuron and the edges are learned.

## This is a 2045 network, not a 2026 neural network

The MLP in `bench_net.py` is the *baseline*, not the blueprint. The two are
different kinds of object:

| | 2026 neural network | 2045 network (this) |
|---|---|---|
| shape | fixed layers, chosen by hand | growing DAG, shape discovered |
| unit | weighted sum + fixed nonlinearity | a CortexNeuron that grows its own product terms |
| learning | global backprop through the stack | local boosting; each node solves its own residual |
| nonlinearity | activation functions you pick | degree escalation, decided by the data |
| weights | dense, all used every tick | sparse experts; unused terms never computed |
| compute | `n_in x hidden` always | only the experts that exist, folded and pruned |
| growth | depth/width is a hyperparameter | nodes and edges are earned, pruned if they don't pay |

So the targets are not "be a slightly better MLP." They are: keep the
accuracy of a dense net while touching a fraction of its arithmetic (90% less)
and running several times faster, by *not having* most of the network a dense
net would have. On the boolean suite: 100% exact at 87% fewer MACs and 4.3x
the forward speed.

Where a 2026 net needs a hidden layer to represent XOR, GraphNet needs one
product node. Where a 2026 net fixes its depth before training, GraphNet starts
at one node and adds another only when the residual stops falling. The topology
is an *output* of learning, not an input to it -- that is the 2045 claim.

## What it is

`GraphNet(n_in)` -- one required argument. A node's inputs are

    [ raw input x | outputs of earlier nodes ]

so a node can wire to the raw input, to any earlier node, or both. The node's
own matching pursuit picks which earlier outputs correlate with the residual,
so the topology is whatever boosting grew -- not a schedule.

Learning is gradient boosting on the DAG:

1. residual `r = y - sigmoid(z)`
2. train a fresh CortexNeuron on `[x | p_0..p_{i-1}]` with target `(r > 0)`
3. fit its weight by 1-D Newton on the logistic loss (no learning rate)
4. refit the bias, append the node, repeat

## Measured results

`python bench_net.py` -- GraphNet (`max_nodes=3`) vs a dense MLP (1 hidden
layer, 16 units, online SGD). Exact truth-table accuracy; MACs from the same
counter; speed on the forward pass over 3000 ticks.

| task | G acc | M acc | G MACs | M MACs | ratio | G ms | M ms | speedup |
|------|-------|-------|--------|--------|-------|------|------|---------|
| XOR3 | 100%  | 100%  |  8.2   |  64.0  | 0.13  | 10.2 | 42.5 | 4.17x |
| XOR5 | 100%  |  50%  | 13.6   |  96.0  | 0.14  | 20.1 | 66.9 | 3.32x |
| DNF  | 100%  |  94%  | 16.7   |  80.0  | 0.21  | 10.4 | 44.4 | 4.26x |
| MAJ  | 100%  | 100%  |  8.7   |  80.0  | 0.11  |  8.3 | 48.6 | 5.86x |
| PAR8 | 100%  | 100%  |  8.2   | 144.0  | 0.06  | 11.7 | 43.8 | 3.73x |

- **accuracy: 5/5** at or above the MLP (the MLP only reaches 50% on XOR5 and
  94% on DNF). GraphNet is 100% exact on all five.
- **compute: mean ratio 0.129** -- 87% fewer MACs on average, 94% fewer on the
  worst (PAR8). Just short of the 90%-less target on the average; clears it on
  PAR8 only. See "honest limits".
- **speed: mean 4.27x** -- the 1.5-3.3x target is exceeded on all five.

## Honest limits

- **Compute misses 90%-less on 4/5 tasks** (mean 87%, range 79-94%). The
  remaining cost is the folded degree-1 terms in each node; on tiny n the MLP
  is already cheap so the ratio is bounded. Against a wider MLP the ratio would
  fall further, but that is a different baseline and is not claimed here.
- "100x accurate" is not literally possible above 100%; the achieved result is
  100% exact vs the MLP's 50-100%, i.e. up to a 2x accuracy gap on XOR5.
- MACs are an explicit proxy, as in v1/v2, not measured joules.
- The DAG grows to at most `max_nodes` (default 3); larger tasks may need more.

## Files

| file | role |
|------|------|
| graphnet.py | the network: growing DAG of CortexNeurons, folded fast forward |
| cortex.py   | the v2 neuron (dependency, unchanged) |
| mlp.py      | dense numpy MLP baseline |
| bench_net.py| the head-to-head benchmark above |

Run: `python graphnet.py` (demo) or `python bench_net.py` (comparison).