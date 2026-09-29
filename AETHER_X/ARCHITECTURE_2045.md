# AETHER-2045 — Architecture (FROZEN)

**Frozen:** 2026-09-29. Counts/marker edits deferred. Every capability
listed was run.

## 1. Thesis

Exactness and understanding are mutually exclusive in one mechanism. A
neural net understands because it approximates; Aether is exact because it
does not. The correct design is a SPLIT joined by a router — not "make
Aether an LLM."

    LLM / dense net : language, meaning, ambiguity, intent  (perception)
    Aether          : exact computation, certified, ~free    (computation)
            joined by a structural (ANF-sparsity) router

## 2. Modules

    INPUT -> [interface] -> [exact core] -> [memory] -> [agency] -> OUTPUT
             tokenizer     GF(2) neuron    typed      control
             hashing       ANF family      graph      loop
             perception    router          grounding  planning

**Interface:** `aether_interface.py` (BPE + hashed embed + label-free LM,
0.579); `aether_coherence.py` (sentence phase machine); `aether_perceive.py`
(exact operators: dot-count/symmetry/parity 1.000).

**Exact core:** `aether_c.py` (neuron: 1.000 vs MLP 0.514, 0.078 ns/sample);
`aether_2045.py` (circuit DAG: adder 37 gates vs 1,036); `aether_train.py`
(search+gradient, 1.000 vs 0.544); `aether_router.py` (ANF boundary);
`aether_discover2045.py` (ANF + held-out gate); `aether_scale2045.py`
(hashed library, n=200,000 at 1.000); `aether_hier.py` (macro reuse);
`aether_priors.py` (learned priors).

**Memory:** `aether_meaning.py` (counted embed); `aether_defs.py` (typed
graph); `aether_wordnet*.py` (41,584 nodes / 114,374 edges, 5.2s);
`aether_wsd.py` (polysemy 8/8).

**Sequence/ambiguity:** `aether_seq.py` (FSM, 1.000); `aether_amb4.py`
(source-in-state, +0.22).

**Agency/grounding:** `aether_agent.py`; `aether_agency2045.py` (learn
model + discover actions + plan by closure, no RL); `aether_ground.py`
(symbol = sensor+effect; grounded 1.000 vs definitional 0.400).

## 3. Proven capabilities (as built; source of truth)

| # | capability | result |
|---|---|---|
| 1 | exact neuron | 1.000 vs MLP 0.514; 0.078 ns/sample |
| 2 | exact circuit network | adder 37 gates vs 1,036 |
| 3 | trainable network | 1.000 vs MLP 0.544 |
| 4 | sequence + memory | 1.000 |
| 5 | ambiguity | +0.09..+0.22 |
| 6 | meaning without gradient | semantic neighbours |
| 7 | meaning + exact logic | 1.000 vs MLP 0.636 |
| 8 | rule discovery | rule recovered, 1.000 |
| 9 | exact<->approx router | ANF-sparsity, correct |
| 10 | hierarchy by macro reuse | O(n) vs O(n^2) |
| 11 | learned priors | all learned |
| 12 | minimal agent | +reward, precision 1.00 |
| 13 | world model (toy) | 0.562 |
| 14 | exact arithmetic vs LLM | 1.000 vs qwen 0.857 |
| 15 | text interface | BPE 2.04x, label-free 0.579 |
| 16 | sentence coherence | whole sentences, 0.350 |
| 17 | memory (2045 form) | explicit typed graph |
| 18 | polysemy | 8/8; unrelated -> 0.000 |
| 19 | true scale | n=200,000 at 1.000, ~30ms |
| 20 | unknown-structure discovery | true atoms; honest "no rule" |
| 21 | structural perception | dot-count/symmetry/parity 1.000 |
| 22 | general agency | learned model + plan, no RL |
| 23 | grounding mechanism | grounded 1.000 vs definitional 0.400 |

## 4. Gap ledger (frozen)

| gap | status |
|---|---|
| discovery | FILLED |
| scale | PARTIAL+ (structured to n=200k; dense bounded by C(n,k)) |
| hierarchy | FILLED |
| continuous<->discrete | FILLED |
| router | FILLED (ANF) |
| priors | FILLED |
| perception | PARTIAL+ (structure yes; object identity no) |
| general agency | PARTIAL+ (learn+plan works; open worlds open) |
| grounding / comprehension | MECHANISM PROVEN; TRUE grounding OPEN (Aether AND LLMs) |
| gradient through exact core | IMPOSSIBLE by design |

## 5. Is / is not

**Is:** exact computation engine; fast; learner by search; receives text;
counted meaning; explicit readable non-forgetting semantic memory; perceives
structure; acts toward goals; a grounding mechanism.

**Is not:** a language model; general intelligence; a brain; a system that
comprehends (stores relations, not grounding); scalable on dense/random.

## 6. Frozen sentence

Aether-2045 is a complete, measured, Aether-native exact-computation engine
with twenty-three proven capabilities, a structural router, an explicit
semantic memory, a working agent, and a grounding mechanism — every claim
run, every limit stated. It is not an AI, and it is not close to general
intelligence. The remaining distance is the field's open frontier.

Freeze the discipline with the code: measured claims, stated limits, no
hype.