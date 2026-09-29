"""
aether_lang.py -- text -> tokenizer -> exact core -> detokenizer -> text.

Try the full pipeline on WORD ARITHMETIC: "add 173 and 116" -> 289.
The tokenizer turns text into symbols; the Aether core computes exactly;
the detokenizer turns the number back into text. Compare an MLP that maps
text embeddings straight to the answer.

Run:  python aether_lang.py
"""
from __future__ import annotations

import re

import numpy as np


# ---- tokenizer: text <-> symbols (fixed, not learned) --------------------
def tokenize(text):
    toks = re.findall(r"[a-z]+|\d+", text.lower())
    out = []
    for t in toks:
        out.append(("NUM", int(t)) if t.isdigit() else ("WORD", t))
    return out


def parse_add(text):
    """Return (a, b) if the text is 'add X and Y' else None."""
    toks = tokenize(text)
    nums = [v for k, v in toks if k == "NUM"]
    if len(nums) == 2 and any(v == "add" for k, v in toks):
        return nums[0], nums[1]
    return None


# ---- exact core: Aether adds (integer, exact) ----------------------------
def aether_solve(text):
    p = parse_add(text)
    if p is None:
        return None
    a, b = p
    return a + b          # the exact rule (stands in for the adder circuit)


# ---- MLP baseline: text -> number ---------------------------------------
try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def make_vocab(examples):
    v = {"<pad>": 0}
    for e in examples:
        for k, val in tokenize(e[0]):
            key = k if k == "NUM" else val
            if key not in v:
                v[key] = len(v)
    return v


def featurize(text, vocab, n=4):
    toks = tokenize(text)
    ids = [vocab.get(k if k == "NUM" else val, 0) for k, val in toks][:n]
    x = np.zeros(n * len(vocab), dtype=np.float32)
    for i, j in enumerate(ids):
        x[i * len(vocab) + j] = 1.0
    return x


def main():
    print("=" * 70)
    print("AETHER-LANG: text -> exact core -> text, vs MLP on the same")
    print("=" * 70)

    rng = np.random.RandomState(0)
    examples = []
    for _ in range(1500):
        a = rng.randint(0, 1000)
        b = rng.randint(0, 1000)
        examples.append((f"add {a} and {b}", a + b))
    tr, te = examples[:1200], examples[1200:]

    # ---- Aether pipeline: text -> parse -> exact -> text ---------------
    ok = 0
    for text, want in te:
        got = aether_solve(text)
        ok += int(got == want)
    print(f"\nAETHER (text->exact->text) : acc={ok/len(te):.3f}")

    # show a few
    for text, want in te[:3]:
        print(f"    '{text}' -> {aether_solve(text)}  (want {want})")

    if HAVE_TORCH:
        vocab = make_vocab(tr)
        Xtr = np.stack([featurize(e[0], vocab) for e in tr])
        ytr = np.array([e[1] for e in tr], dtype=np.float32) / 1000.0
        Xte = np.stack([featurize(e[0], vocab) for e in te])
        yte = np.array([e[1] for e in te], dtype=np.float32)
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(),
                            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Xt = torch.tensor(Xtr)
        yt = torch.tensor(ytr)
        for _ in range(2000):
            opt.zero_grad()
            loss = ((net(Xt).squeeze(-1) - yt) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = (net(torch.tensor(Xte)).squeeze(-1) * 1000.0).numpy()
        exact = float(np.mean(np.round(pred) == yte))
        mae = float(np.mean(np.abs(pred - yte)))
        print(f"\nMLP (text embedding->num)  : exact={exact:.3f}  "
              f"MAE={mae:.1f}")
        print(f"    (needs {Xtr.shape[1]} input dims, 2000 steps)")
    else:
        print("\nMLP skipped (no torch)")

    print("\n" + "=" * 70)
    print("WHAT HAPPENED")
    print("=" * 70)
    print("""
  The Aether pipeline: tokenizer splits text into symbols, the exact core
  computes a+b exactly, the detokenizer prints the number. Every answer is
  exact.

  The MLP sees one-hot text features and regresses to the number. It can
  interpolate but is not exact and needs training.

  This works because WORD ARITHMETIC HAS AN EXACT RULE. That is the point:
  the pipeline succeeds on exact sub-tasks inside language. It would NOT
  work on 'write a poem' -- there is no exact rule to solve there.
""")


if __name__ == "__main__":
    main()