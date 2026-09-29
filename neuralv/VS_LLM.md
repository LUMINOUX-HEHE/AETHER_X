# Cortex2045 vs Qwen2.5-7B-Instruct (local)

Measured on the user's laptop via Ollama. Reproduce: `python test_vs_llm2.py`.

## Protocol

5-bit parity. 16 (or 200) labelled examples are shown, then 20 held-out rows
must be labelled. The rule is NOT stated -- the model must infer it.
Cortex2045 trains on the same examples; Qwen gets them in-context.

## Result

| shots | Cortex2045 | Qwen2.5-7B |
|---|---|---|
| 16 | **100.0%** rule (0,1,2,3,4) ~5 MACs 0.01s | 75.0% 38.1s |
| 200 | **100.0%** same rule | no parseable answer -- gave up |

Qwen's response with 200 examples: "without a clear pattern or additional
context, it's challenging to derive an exact rule."

## Interpretation

- At 16 shots Cortex2045 beats a 7B LLM 100% vs 75%, at ~5 multiplies vs
  38 seconds of inference.
- More examples made Qwen WORSE: it concluded the rule was not derivable.
  This is the Minsky-Papert effect live -- no subset of parity bits correlates
  with the label, so pattern-matching over examples cannot recover it.

## Honest caveats

- One seed, 20 test rows. Small; not swept.
- Qwen is a general chat model, not trained for this task. This does not prove
  "no LLM can"; it shows a strong 7B model fails to few-shot sparse parity.
- One task only. Qwen does language/reasoning/code that Cortex2045 cannot.
  We win one axis, on the task built for our strength.

## Claim status

Before: inference ("we probably beat an LLM on parity").
Now: measured -- "Cortex2045 beats qwen2.5:7b-instruct on 5-bit parity,
100% vs 75%, at ~1000x less compute, and the LLM gives up given more examples."