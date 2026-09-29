# Aether Agent — the Aether-native control loop

**One line:** a real perceive → state → decide → act → reward loop with the
policy learned by SEARCH (no gradient). The Aether-native form of agency —
working, bounded.

## Result

World: act when the last bits == `(1,1)`.

| agent | reward | acts | correct | precision |
|---|---|---|---|---|
| always-wait | 0 | 0 | 0 | — |
| random-act | -488 | 956 | 234 | 0.24 |
| **AETHER agent** | **+109** | 109 | 109 | **1.00** |

The agent learned a policy by search that earns positive reward with perfect
precision. It learned `(1,1,1,1)` instead of `(1,1)` — a *subset*, so it is
always correct but misses some opportunities. The scoring function rewarded
precision over recall, so it picked the safe subset.

**Finding:** the scoring function determines what the agent learns. Reward
design matters as much as search.

## The loop (Aether-native)

| piece | mechanism |
|---|---|
| perception | bits in |
| memory | history / state register |
| decision | exact policy learned by SEARCH |
| action | acts on the world |
| reward | learns from success/failure |
| priors | none hand-set except the rule family |

## Honest limits

1. The policy family `(k, pattern)` was **searched**, not invented.
2. Actions were **given** ("act/wait"), not chosen.
3. The world model was **given** (the pattern exists).
4. State is small; no scale.
5. This is **one control loop**, not general intelligence.

## What "fix all gaps" would require (and is not achievable now)

- a general agent must **choose its own actions** and **build a world model**
- scale (n from 24 to ~10^9)
- raw perception (images, text)
- these are the field's open problems, not tweaks

## Position

We built a complete exact-computation organ + a minimal working agent. That
is an honest first step toward a 2045 AI, not the AI itself. Calling it "the
real AI" would be the overclaiming the project explicitly avoids.

Run: `python aether_agent.py`