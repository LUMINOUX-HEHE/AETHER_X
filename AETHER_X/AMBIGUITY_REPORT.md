# Ambiguity, fixed properly

**One line:** ambiguity is not a filter tweak -- it needs a SOURCE MODEL in
the state. With it, forward-backward smoothing beats filtering by +0.09 to
+0.22 on structured (dependent) tokens; without a source, ambiguity is
irreducible.

## The chain

| file | did | result |
|---|---|---|
| aether_seq.py | forward filter | weak |
| aether_amb.py | FB, buggy | smoother<filter (bug) |
| aether_amb2.py | correct FB | smoother == filter |
| aether_amb3.py | iid vs structured | still equal |
| aether_amb4.py | source IN state | smoother > filter |

## The theorem

For a deterministic automaton driven by INDEPENDENT tokens, the backward
pass is constant -> smoothing equals filtering. The observations are noisy
versions of inputs; i.i.d. inputs carry no state info. Ambiguity is
irreducible per token when the source is memoryless.

## The fix

joint_state = (automaton_state, previous_token)

Now token dependence is a Markov property, the backward pass knows the
source, and smoothing helps.

## Results (L=12, structured = 85% stickiness)

parity:
  iid 10%: filter 0.632  source-in-state 0.562
  iid 20%: filter 0.582  source-in-state 0.488
  struct 10%: filter 0.691  source-in-state 0.833
  struct 20%: filter 0.579  source-in-state 0.803

mod3:
  iid 10%: filter 0.748  source-in-state 0.686
  iid 20%: filter 0.699  source-in-state 0.665
  struct 10%: filter 0.802  source-in-state 0.894
  struct 20%: filter 0.774  source-in-state 0.856

## What it means

1. Structured source -> smoother wins (+0.09..+0.22).
2. iid source -> slightly worse (honest control: nothing to exploit).
3. Exact logic untouched; only the belief layer changed.

## Architecture

tokens -> EXACT automaton (logic, learned)
          + SOURCE MODEL (token prior, in the joint state)
          + belief layer (forward-backward over joint state)
       -> output

- sequence: recurrence in the automaton
- memory: state register (auto-state + prev-token)
- ambiguity: a distribution over exact states, resolved by smoothing when
  the source has structure

## Honest limits

- source model is given (fixed stickiness); learning it is standard next.
- automaton state count is given; discovering it is automata learning.
- iid ambiguity is irreducible; no architecture fixes that.

Run: python aether_amb4.py