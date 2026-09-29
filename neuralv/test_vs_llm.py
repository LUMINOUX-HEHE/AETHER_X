"""
test_vs_llm.py -- Cortex2045 vs local qwen2.5:7b-instruct on parity5.

Protocol: 16 labelled examples given to both, then 20 held-out rows to label.
The rule is NOT stated: the LLM must INFER parity from the 16 examples.
Cortex2045 trains on the same 16 and labels the same 20.

Run: python test_vs_llm.py
"""
from __future__ import annotations
import json, random, time, urllib.request
import numpy as np
from cortex2045 import Cortex2045

N_TEST, N_SHOT = 20, 16


def make(seed=7):
    rng = np.random.RandomState(seed)
    X = rng.randn(N_TEST + N_SHOT, 5)
    y = (np.prod(np.sign(X), axis=1) > 0).astype(int)
    return X[:N_SHOT], y[:N_SHOT], X[N_SHOT:], y[N_SHOT:]


def bits(x):
    return " ".join("1" if v > 0 else "0" for v in x)


def llm_label(Xs, ys, Xt, model="qwen2.5:7b-instruct"):
    shots = "\n".join(f"{bits(a)} -> {b}" for a, b in zip(Xs, ys))
    rows = "\n".join(f"{i+1}. {bits(a)}" for i, a in enumerate(Xt))
    msg = ("Each row is five binary features and a label. Infer the labeling "
           "rule from the examples.\n"
           f"Examples:\n{shots}\n\n"
           "Label each row below. Reply with ONLY 'N. L' lines.\n" + rows)
    body = json.dumps({"model": model, "prompt": msg, "stream": False,
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    labels = []
    for line in out.get("response", "").splitlines():
        line = line.strip()
        if not line:
            continue
        tail = line.split(".")[-1].strip()
        for ch in tail:
            if ch in "01":
                labels.append(int(ch))
                break
        if len(labels) >= N_TEST:
            break
    while len(labels) < N_TEST:
        labels.append(-1)
    return np.array(labels[:N_TEST]), dt


def main():
    Xs, ys, Xt, yt = make()
    print("=" * 66)
    print("Cortex2045 vs qwen2.5:7b-instruct  parity5  16-shot -> 20 test")
    print("=" * 66)

    net = Cortex2045(5)
    r = random.Random(0)
    order = list(range(N_SHOT))
    t0 = time.perf_counter()
    for _ in range(8):
        r.shuffle(order)
        for i in order:
            net.step(Xs[i]); net.learn(float(ys[i]))
    c_t = time.perf_counter() - t0
    c_pred = np.array([net.predict(x) for x in Xt])
    c_acc = float(np.mean(c_pred == yt))
    print(f"Cortex2045  acc={c_acc:.3f}  rule={net._rule_supports()}  "
          f"time={c_t:.2f}s  macs={net.macs/max(1,net.ticks):.1f}")

    try:
        l_pred, l_t = llm_label(Xs, ys, Xt)
        l_acc = float(np.mean(l_pred == yt))
        print(f"qwen2.5:7b  acc={l_acc:.3f}  time={l_t:.1f}s")
    except Exception as e:
        l_pred, l_acc = None, None
        print(f"LLM failed: {e!r}")

    print("-" * 66)
    print("truth :", " ".join(map(str, yt)))
    print("C2045 :", " ".join(map(str, c_pred)))
    if l_pred is not None:
        print("qwen  :", " ".join(map(str, l_pred)))


if __name__ == "__main__":
    main()