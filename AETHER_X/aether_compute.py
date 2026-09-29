"""
aether_compute.py -- the upgrade that beats an LLM where it matters.

THE THESIS
  Arithmetic, comparison, parity are COMPUTATIONS, not perceptions.
  An LLM approximates them token-by-token: slow, power-hungry, and WRONG.
  A 2045 system executes them as GF(2) circuits: exact, instant, ~free.

WHAT THIS BUILDS
  AETHER-Compute: exact digital circuits as gate netlists --
    parity, N-bit ripple-carry adder, equality. Each has a gate count.

WHAT IT TESTS
  Circuits verified against numpy ground truth, then head-to-head vs
  qwen2.5:7b-instruct on the SAME 8-bit additions.

Run:  python aether_compute.py           (circuits only, fast)
      python aether_compute.py --llm      (adds the LLM comparison)
"""
from __future__ import annotations

import sys
import time

import numpy as np


def XOR(a, b): return a ^ b
def AND(a, b): return a & b
def OR(a, b):  return a | b
def NOT(a):    return 1 - a


class Circuit:
    def __init__(self, name, fn, macs):
        self.name = name
        self.fn = fn
        self.macs = macs

    def __repr__(self):
        return f"{self.name}(gates={self.macs})"


def make_parity(k):
    def fn(*cols):
        v = cols[0]
        for c in cols[1:]:
            v = XOR(v, c)
        return v
    return Circuit(f"parity{k}", fn, k - 1)


def full_adder(a, b, cin):
    s1 = XOR(a, b)
    s = XOR(s1, cin)
    c1 = AND(a, b)
    c2 = AND(s1, cin)
    cout = OR(c1, c2)
    return s, cout


def make_adder(nbits):
    def fn(*cols):
        A = cols[:nbits]
        B = cols[nbits:]
        carry = np.zeros(len(A[0]), dtype=np.uint8)
        out = []
        for i in range(nbits):
            s, carry = full_adder(A[i], B[i], carry)
            out.append(s)
        out.append(carry)          # carry-out: true (nbits+1)-bit sum
        return out
    return Circuit(f"add{nbits}", fn, 5 * nbits + 1)


def make_eq(nbits):
    def fn(*cols):
        A = cols[:nbits]
        B = cols[nbits:]
        same = np.ones(len(A[0]), dtype=np.uint8)
        for i in range(nbits):
            same = AND(same, NOT(XOR(A[i], B[i])))
        return same
    return Circuit(f"eq{nbits}", fn, 4 * nbits)


def to_bits(vals, nbits):
    return [np.array([(int(v) >> b) & 1 for v in vals], dtype=np.uint8)
            for b in range(nbits)]


def verify_circuits():
    print("=" * 72)
    print("AETHER-COMPUTE: exact circuits, verified against ground truth")
    print("=" * 72)
    rng = np.random.RandomState(0)
    N = 4000
    results = []

    bits = (rng.rand(N, 5) > 0.5).astype(np.uint8)
    c = make_parity(5)
    got = c.fn(*[bits[:, i] for i in range(5)])
    want = np.bitwise_xor.reduce(bits, axis=1)
    ok = np.array_equal(got, want)
    results.append(ok)
    print(f"  {c.name:>10}: exact={ok}  gates={c.macs}")

    for nb in (8, 16):
        A = rng.randint(0, 2 ** nb, N)
        B = rng.randint(0, 2 ** nb, N)
        c = make_adder(nb)
        out = c.fn(*(to_bits(A, nb) + to_bits(B, nb)))
        got = np.zeros(N, dtype=np.int64)
        for i, col in enumerate(out):
            got |= (col.astype(np.int64) << i)
        ok = np.array_equal(got, A + B)   # true sum incl. carry-out
        results.append(ok)
        print(f"  {c.name:>10}: exact={ok}  gates={c.macs}")

    for nb in (8, 16):
        A = rng.randint(0, 2 ** nb, N)
        B = A.copy()
        flip = rng.rand(N) < 0.5
        B[flip] = rng.randint(0, 2 ** nb, int(flip.sum()))
        c = make_eq(nb)
        got = c.fn(*(to_bits(A, nb) + to_bits(B, nb)))
        ok = np.array_equal(got, (A == B).astype(np.uint8))
        results.append(ok)
        print(f"  {c.name:>10}: exact={ok}  gates={c.macs}")

    allok = all(results)
    print(f"\n  ALL CIRCUITS EXACT: {allok}")
    return allok


def llm_add(problems, model="qwen2.5:7b-instruct"):
    import json
    import urllib.request
    lines = "\n".join(f"{i+1}. {a} + {b}"
                      for i, (a, b) in enumerate(problems))
    msg = "Compute each sum exactly. Reply ONLY 'N. result' lines.\n" + lines
    body = json.dumps({"model": model, "prompt": msg, "stream": False,
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    text = out.get("response", "")
    got = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        tail = line.split(".")[-1].strip()
        num = "".join(ch for ch in tail if ch.isdigit())
        if num:
            got.append(int(num))
    return got, dt


def llm_test():
    print()
    print("=" * 72)
    print("HEAD-TO-HEAD vs qwen2.5:7b-instruct -- exact 8-bit addition")
    print("=" * 72)
    rng = np.random.RandomState(1)
    nb = 8
    n = 15
    A = rng.randint(0, 2 ** nb, n)
    B = rng.randint(0, 2 ** nb, n)
    truth = [int(a) + int(b) for a, b in zip(A, B)]

    c = make_adder(nb)
    t0 = time.perf_counter()
    out = c.fn(*(to_bits(A.tolist(), nb) + to_bits(B.tolist(), nb)))
    got = np.zeros(n, dtype=np.int64)
    for i, col in enumerate(out):
        got |= (col.astype(np.int64) << i)
    dt_aether = time.perf_counter() - t0
    acc_aether = float(np.mean(got == np.array(truth)))    # exact, 9-bit

    try:
        lg, dt_llm = llm_add(list(zip(A.tolist(), B.tolist())))
        m = min(len(lg), n)
        acc_llm = float(np.mean(np.array(lg[:m]) == np.array(truth[:m])))
        print(f"  problems     : {n} (8-bit additions)")
        print(f"  AETHER       : acc={acc_aether:.3f} "
              f"time={dt_aether*1e3:.3f}ms gates={c.macs}")
        print(f"  qwen2.5:7b   : acc={acc_llm:.3f} time={dt_llm:.1f}s "
              f"(parsed {m}/{n})")
        print(f"  truth  : {truth[:5]}")
        print(f"  AETHER : {[int(v) for v in got[:5]]}")
        print(f"  qwen   : {lg[:5]}")
    except Exception as e:
        print(f"  LLM failed: {e!r}")


def main():
    verify_circuits()
    if "--llm" in sys.argv:
        llm_test()
    print()
    print("=" * 72)
    print("WHY THIS BEATS AN LLM")
    print("=" * 72)
    print("  addition is a COMPUTATION, not a perception.")
    print("  AETHER runs the exact adder: guaranteed correct, ~5 gates/bit.")
    print("  An LLM generates tokens, can be wrong at any digit, and pays")
    print("  billions of FLOPs to do it.")


if __name__ == "__main__":
    main()