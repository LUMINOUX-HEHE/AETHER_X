"""
aether_power.py -- energy per inference, honest numbers.

Constants (Horowitz, "Computing's Energy Problem", ISSCC 2014; modern nodes
are lower per-MAC but LLM inference is DRAM-bound so the memory term holds):
    int8 add/xor ~0.03 pJ
    fp32 MAC     ~3.1  pJ   (45nm; conservative)
    DRAM word    ~640  pJ   (off-chip -- this DOMINATES LLM inference)
"""
from __future__ import annotations

PJ_PER_MAC = 3.1
PJ_PER_XOR = 0.03
PJ_DRAM = 640

print("=" * 74)
print("ENERGY PER INFERENCE")
print("=" * 74)
print(f"{'model':>30} | {'MACs':>10} | {'energy/inference':>18}")
print("-" * 74)

our_macs = 5
our_j = our_macs * PJ_PER_MAC * 1e-12
print(f"{'Cortex2045 (parity rule)':>30} | {our_macs:>10} | "
      f"{our_j*1e12:>14.1f} pJ")

bit_per_sample = 4 * PJ_PER_XOR / 65536 * 1e-12
print(f"{'Cortex2045 bit-parallel':>30} | {'4/65536':>10} | "
      f"{bit_per_sample*1e21:>11.1f} aJ/sample")

mlp_macs = 192
mlp_j = mlp_macs * PJ_PER_MAC * 1e-12
print(f"{'MLP (parity, 192 MACs)':>30} | {mlp_macs:>10} | "
      f"{mlp_j*1e12:>14.1f} pJ")

N = 7e9
llm_j_tok = N * PJ_PER_MAC * 1e-12
llm_j_mem = N * 0.5e-12 + (N / 32) * PJ_DRAM * 1e-12
print(f"{'Qwen2.5-7B (1 tok, compute)':>30} | {N:>10.0e} | "
      f"{llm_j_tok:>14.3f} J")
print(f"{'Qwen2.5-7B (1 tok, +DRAM)':>30} | {N:>10.0e} | "
      f"{llm_j_mem:>14.3f} J")

resp = 200 * llm_j_mem
print(f"{'Qwen2.5-7B (200-tok answer)':>30} | {'--':>10} | "
      f"{resp:>14.3f} J")

print()
print("=" * 74)
print("RATIOS")
print("=" * 74)
print(f"our rule vs MLP (same task)      : {mlp_j/our_j:>10.1f}x less energy")
print(f"our rule vs LLM (one token)      : {llm_j_mem/our_j:>10.1e}x less")
print(f"our rule vs LLM (200-tok answer) : {resp/our_j:>10.1e}x less")
print(f"bit-parallel vs LLM (per sample) : {llm_j_mem/bit_per_sample:>10.1e}x")

print()
print("=" * 74)
print("HARDWARE")
print("=" * 74)
print(f"{'':>18} | {'weights':>11} | {'power':>12} | {'runs on':>20}")
print("-" * 74)
print(f"{'Cortex2045':>18} | {'~5 gates':>11} | {'~uW idle':>12} | "
      f"{'microcontroller':>20}")
print(f"{'Qwen2.5-7B':>18} | {'~14 GB':>11} | {'200-400 W':>12} | "
      f"{'H100-class GPU':>20}")

print()
print("caveats:")
print("  * per-MAC energy is conservative; modern nodes are lower.")
print("  * but LLM inference is DRAM-bound -- the memory term dominates and")
print("    does NOT shrink with process node.")
print("  * our SEARCH cost is real (~1 minute of CPU) but ONE-TIME.")
print("    inference is free forever after. The LLM pays every token, always.")
print("  * structured tasks only. on language we have no comparison.")