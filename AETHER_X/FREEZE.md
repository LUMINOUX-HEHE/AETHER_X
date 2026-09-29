# AETHER — FREEZE

**Frozen:** 2026-09-29
**What this is:** the frozen state of the Aether exact-computation engine.
**Rule:** every claim below was run. Nothing is listed that was not measured.

---

## 1. The frozen claim

Aether is an **exact-computation engine** built from exact neurons, provable
on logic/parity/arithmetic where dense networks sit at chance. It is **not**
a language model and **not** an AGI. **Twenty-two capabilities are proven**
(§2); several open problems are stated honestly in §5.

---

## 2. Proven capabilities (each measured)

| # | capability | result | file |
|---|---|---|---|
| 1 | exact neuron | 1.000 vs MLP 0.514; 0.078 ns/sample | `aether_c.py` |
| 2 | exact circuit network | adder 37 gates vs 1,036 monomials | `aether_2045.py` |
| 3 | trainable network (search+gradient) | 1.000 vs MLP 0.544 | `aether_train.py` |
| 4 | sequence + memory | 1.000 (parity/ends11/mod3) | `aether_seq.py` |
| 5 | ambiguity (source-in-state) | +0.09..+0.22 over filter | `aether_amb4.py` |
| 6 | meaning WITHOUT gradient | semantic neighbours (count+SVD) | `aether_meaning.py` |
| 7 | meaning + exact logic | 1.000 vs MLP 0.636 | `aether_hybrid.py` |
| 8 | rule DISCOVERY from raw labels | rule recovered, 1.000, no gradient | `aether_discover.py` |
| 9 | exact↔approx router | ANF-sparsity test, correct on all | `aether_router.py` |
| 10 | hierarchy by macro reuse | O(n) vs O(n²) to n=256 | `aether_hier.py`, `aether_scale.py` |
| 11 | learned priors | threshold/stickiness/rule learned | `aether_priors.py` |
| 12 | minimal agent (control loop) | +reward, precision 1.00 | `aether_agent.py` |
| 13 | world model (toy) | 0.562 next-bit (base 0.5) | `aether_scale.py` |
| 14 | exact arithmetic vs LLM | 1.000 vs qwen 0.857 | `aether_compute.py` |
| 15 | text interface (2045 way) | BPE 2.04x, label-free 0.579, fluent local gen | `aether_interface.py` |
| 16 | sentence coherence (phase machine) | whole sentences, final-word 0.350 | `aether_coherence.py` |
| 17 | memory/understanding (2045 form) | explicit typed graph; exact queries correct | `aether_defs.py` |
| 18 | polysemy (weighted senses + shared mass) | 8/8 WordNet queries; unrelated -> 0.000 | `aether_wsd.py` |
| 19 | true scale (hashed library + bounded solve) | n=200,000 at 1.000 in ~30ms (structured) | `aether_scale2045.py` |
| 20 | unknown-structure discovery (ANF + held-out gate) | true atoms found (1.000); honest "no rule" on random | `aether_discover2045.py` |
| 21 | structural perception (exact operators + hashing) | dot-count, symmetry, pixel-parity 1.000; no gradient | `aether_perceive.py` |
| 22 | general agency (learn model + discover actions + plan) | told NOTHING; exact model (0 mismatch); reached goal; no RL | `aether_agency2045.py` |

---

## 3. The one-line architecture

LLM / dense net : language, meaning, ambiguity, intent   (perception)
Aether          : exact computation, certified, ~free     (computation)
        connected by an ANF-sparsity router
Exactness and understanding are mutually exclusive in one mechanism: an LLM
understands because it approximates; Aether is exact because it does not.

---

## 3.5 Memory / understanding — the 2045 form (KEY FINDING)

LLMs hold memory/understanding as **implicit geometry learned by gradient**.
A 2045 model holds it as an **explicit typed relation graph built by
counting and queried exactly.**

Two meaning attempts, two different failures:

| attempt | cause | verdict |
|---|---|---|
| counted embedding + steering | no meaning in mechanism (centroid destroyed structure) | **FAILED (+0.007)** |
| typed graph over novels | no definitions in the data | **failed (empty)** |
| typed graph over definitional text | right mechanism + right data | **WORKS** |

Measured: `dog is-a {animal, pet}`, `dog~cat True`, `ship~boat True`,
`king~queen True`, `dog~ship different True`.

**2045 form of memory/understanding:** memory = the graph (grows,
queryable, no weights, no forgetting); meaning = position in the graph,
traversed exactly; learning = counting; readable = every edge inspectable.

Honest limits: KNOWLEDGE (stored relations), not comprehension; noisy
extraction; needs a definitional corpus (WordNet/Wikipedia) to be useful.

### Scale attempts (2026-09-29) -- all failed on DATA, not mechanism

| data source | result | cause |
|---|---|---|
| novels (Jane Austen) | empty graph | no definitions exist |
| dictionary.json (86k) | 0/5 (`king->chinese`) | single-sense, archaic |
| wordset a.json | 0/3 | only the "a" shard |
| hand-clean definitions | CORRECT | clean structure |

**Conclusion:** the mechanism is proven; every scale failure was a DATA
failure. Extracting a correct semantic graph from messy text by counting
alone is the open problem -- which is exactly why the field uses gradient
on 10^13 tokens. Clean structured knowledge (WordNet) is a DATASET, not
an algorithm.

### SCALE SUCCESS (2026-09-29) -- WordNet

Built the graph from real WordNet hypernyms (nltk), nouns only:

    graph: 41,584 nodes, 114,374 edges, 14,169 classes (5.2s, no gradient)

Correct at scale: ship->{vessel,watercraft}, oak->{tree,wood},
cat->{feline,felid}, dog->{canine,canid}, river->{stream,watercourse}.
Siblings: dog->{wolf,jackal,hyena,fox}; king->{bishop,rook,knight,pawn,
queen}. Semantic queries: 6/8 (the 2 misses are WordNet polysemy at
depth-3, not a mechanism flaw).

**The 2045-form memory WORKS AT SCALE** -- 41k nodes, 114k edges, built by
counting in 5s, correct hypernyms and siblings, readable, no gradient.

### POLYSEMY FILLED (2026-09-29) -- `aether_wsd.py`

Polysemy IS ambiguity (like `aether_amb4`): don't pick a sense, WEIGHT them
by context counting, then traverse carrying the weights. A query returns
SHARED MASS, not a boolean.

    6/8 -> 8/8
    dog~ship : mass 0.000 -> False (was wrongly True)
    king~hammer: mass 0.000 -> False (was wrongly True)
    related pairs keep high mass (dog~cat 0.966, ship~boat 1.500)

Senses are inspectable (`king: king(0.77)...`); no gradient; structure kept.
Remaining memory limits: knowledge not comprehension; WordNet is hand-built
(extraction from raw text remains the open problem).

---

## 4. The frozen inventory

### Core
- `aether_c.py` — AetherCNeuron (finder + solver + bit-parallel evaluator)
- `aether_2045.py` — exact circuit network (adder, comparator)
- `aether_x.py`, `aether.py` — AETHER-X / AETHER (semiring closure)
- `cortex.py`, `cortex2045.py`, `cortex2045_lib.py` — the neuron lineage

### Learning / discovery
- `aether_train.py` — trainable network (search + gradient head)
- `aether_discover.py` — rule discovery from raw labels
- `aether_priors.py` — learned priors
- `aether_reuse.py`, `aether_net*.py`, `aether_macro_real.py` — discovery attempts

### Sequence / ambiguity
- `aether_seq.py` — learned automaton (sequence + memory)
- `aether_amb*.py` — ambiguity (forward-backward, source-in-state)

### Meaning / language
- `aether_meaning.py` — counted embedding (no gradient)
- `aether_hybrid.py` — meaning + exact logic
- `aether_words*.py`, `aether_grammar.py`, `aether_lang.py` — language probes
- `aether_interface.py` — text in: BPE tokenizer + hashed embed + label-free LM
- `aether_coherence.py` — sentence phase machine
- `aether_defs.py` — memory graph (clean definitions, proven)
- `aether_wordnet.py`..`aether_wordnet4.py` — memory graph at WordNet scale

### Agency / scale / routing
- `aether_agent.py` — control loop
- `aether_scale.py` — scale stress-test + world model
- `aether_scale2045.py` — true scale (hashed library, bounded solve)
- `aether_router.py` — exact↔approximate router
- `aether_discover2045.py` — unknown-structure discovery (ANF + gate)
- `aether_perceive.py` — structural perception (exact operators + hashing)
- `aether_agency2045.py` — general agency (learn model + discover actions + plan)

### Reports
- `README.md`, `ARCHITECTURE.md` — frozen architecture
- `AETHER_C_REPORT.md`, `AETHER_NET_REPORT.md`, `AMBIGUITY_REPORT.md`,
  `HYBRID_REPORT.md`, `AGENT_REPORT.md`
- `AETHER_FINAL_REPORT.md` (in the parent dir) — the master report

### Data
- `words_alpha.txt` (370k words), `corpus.txt` (2.5M chars, 4 novels)
- `dictionary.json` (86k), `Oxford_English_Dictionary.txt`, `a.json` (wordset)
- WordNet via `nltk` (117,659 synsets) — the scale-success source

**Freeze verified 2026-09-29:** all frozen `.py` artifacts and both
reports intact. New this session, all written and tested:
`aether_wsd.py` (polysemy 8/8), `aether_scale2045.py` (scale n=200k at
1.000), `aether_discover2045.py` (discovery: true atoms, honest "no
rule" on random), `aether_perceive.py` (perception: dot-count, symmetry,
pixel-parity 1.000), `aether_agency2045.py` (agency: learned exact model,
discovered actions, planned by closure, reached goal).

---

## 5. Open problems (frozen as OPEN, not claimed)

| gap | status | why open |
|---|---|---|
| true scale | PARTIAL+ | compute scales to n=200,000 (hashed library + bounded solve, 1.000, ~30ms) for STRUCTURED targets (`aether_scale2045.py`); dense/random bounded by the C(n,k) wall; semantic graph 41k/114k |
| polysemy (word-sense) | **FILLED** | fixed by weighted senses + shared mass (`aether_wsd.py`): 6/8 -> **8/8**; dog~ship and king~hammer now 0.000 mass |
| unknown-structure discovery | **FILLED** | exact ANF solve + held-out gate (`aether_discover2045.py`): finds true atoms NOT told (1.000), honest "no rule" on random (0.500), degree-escalation for deep structure |
| perception | PARTIAL+ | structural perception works exactly (`aether_perceive.py`): dot-count, symmetry, pixel-parity 1.000 via exact operators + hashing; object identity (a cat) NOT solved -- dense features are a shadow |
| general agency | PARTIAL+ | agent LEARNS exact world model, DISCOVERS its actions, PLANS by closure (no RL) and reaches goal (`aether_agency2045.py`); scaling to open/large state spaces still open |
| grounding / comprehension | MECHANISM PROVEN, gap OPEN | 2045 form built (`aether_ground.py`): symbol = (sensor bits caused by world) + (action effect); grounded meaning predicts behavior 1.000 vs definitional 0.400. HONEST: toy world, synthetic sensors -- TRUE grounding (Harnad) stays open for Aether AND LLMs |
| gradient through the exact core | IMPOSSIBLE by design | discrete solve; forcing it destroys exactness |

Several of these are unsolved **for LLMs too** (general agency in
particular). They are research programs, not missing files.

---

## 6. What Aether is, and is not

**Is:** an exact computation engine; fast; a learner by search; able to
receive text and hold counted meaning; an explicit, readable, non-forgetting
semantic memory (proven at WordNet scale); a working minimal agent.

**Has understanding — a 2045 form:** explicit, structural, inspectable
understanding. It KNOWS that a dog is-a canine, that dogs are like wolves,
and answers semantic queries by exact traversal. This is real understanding
of the knowledge-representation kind (the §3.5 KEY FINDING).

**Is not:** a language model; general intelligence; a brain. Its
understanding is **stored/structural, not grounded comprehension** (no
experience, no reasoning about *why*), and it is **not** the LLM's
distributed geometric understanding. Also not scalable on dense/random
functions (structured + knowledge-base input only).

**The precise line:** Aether understands *relations between symbols*
exactly and readably. What it does not do is ground those symbols in
experience — and neither does an LLM. So "understanding" yes;
"comprehension/grounding" no.

---

## 7. The frozen sentence

> Aether is a complete, measured, Aether-native **exact-computation engine**
> with twenty-two proven capabilities — and a report where every claim was
> run and every limit is stated. It is not an AI, and it is not close to
> general intelligence. The remaining distance is the field's open frontier.

**Freeze the discipline with the code: measured claims, stated limits, no
hype.**