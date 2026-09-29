"""Fast, honest LLM comparison. Prints raw LLM output so parse cannot hide."""
from __future__ import annotations
import json, random, re, time, urllib.request
import numpy as np
from cortex2045 import Cortex2045

N_TEST = 20


def make(n_shot, seed=7):
    rng = np.random.RandomState(seed)
    X = rng.randn(N_TEST + n_shot, 5)
    y = (np.prod(np.sign(X), axis=1) > 0).astype(int)
    return X[:n_shot], y[:n_shot], X[n_shot:], y[n_shot:]


def bits(x):
    return " ".join("1" if v > 0 else "0" for v in x)


def ask_qwen(Xs, ys, Xt, model="qwen2.5:7b-instruct"):
    shots = "\n".join(f"{bits(a)} -> {b}" for a, b in zip(Xs, ys))
    rows = "\n".join(f"{i+1}. {bits(a)}" for i, a in enumerate(Xt))
    msg = ("Five binary features per row, one label. Infer the rule.\n"
           f"Examples:\n{shots}\n\n"
           "Output one line per row, format exactly 'N: L'.\n" + rows)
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
    labels = []
    for line in text.splitlines():
        m = re.search(r"[:\-]\s*([01])\b", line)
        if m:
            labels.append(int(m.group(1)))
    return text, labels, dt


def cortex(Xs, ys, Xt, yt, epochs=40):
    net = Cortex2045(5)
    r = random.Random(0)
    order = list(range(len(Xs)))
    for _ in range(epochs):
        r.shuffle(order)
        for i in order:
            net.step(Xs[i]); net.learn(float(ys[i]))
    pred = np.array([net.predict(x) for x in Xt])
    return float(np.mean(pred == yt)), net._rule_supports(), pred


for n_shot in (16, 200):
    Xs, ys, Xt, yt = make(n_shot)
    print("=" * 60)
    print(f"shots={n_shot}")
    acc, rule, pred = cortex(Xs, ys, Xt, yt)
    print(f"  Cortex2045  acc={acc:.3f} rule={rule}")
    try:
        text, labels, dt = ask_qwen(Xs, ys, Xt)
        if len(labels) >= N_TEST:
            la = float(np.mean(np.array(labels[:N_TEST]) == yt))
        else:
            la = float("nan")
        print(f"  qwen2.5:7b  acc={la:.3f} time={dt:.1f}s "
              f"(parsed {len(labels)}/{N_TEST})")
        print("  raw qwen (first 200 chars):")
        print("  " + text[:200].replace("\n", " | "))
    except Exception as e:
        print(f"  qwen failed: {e!r}")