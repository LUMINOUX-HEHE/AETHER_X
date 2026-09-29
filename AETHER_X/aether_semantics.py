"""Gap 3: SEMANTICS -- topic-steered generation, the 2045 way."""
import random
import re
from collections import Counter
import numpy as np
from aether_coherence import PhaseModel


def build_embedding(sents, dim=100):
    toks = [re.findall(r"[a-z']+", s.lower()) for s in sents]
    freq = Counter(w for ws in toks for w in ws)
    vocab = [w for w, c in freq.most_common() if c >= 20]
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    co = np.zeros((V, V))
    for ws in toks:
        ids = [w2i.get(w, -1) for w in ws]
        for d in range(1, 5):
            for i in range(len(ids) - d):
                a, b = ids[i], ids[i + d]
                if a >= 0 and b >= 0:
                    co[a, b] += 1
                    co[b, a] += 1
    row, col, tot = co.sum(1, keepdims=True), co.sum(0, keepdims=True), co.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((co * tot) / (row * col + 1e-12) + 1e-12)
    U, S, _ = np.linalg.svd(np.maximum(pmi, 0), full_matrices=False)
    E = U[:, :dim] * S[:dim]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return vocab, w2i, E


def gen(pm, rng, tv, w2i, E, steer):
    items = list(pm.len_hist.items())
    tot = sum(c for _, c in items)
    r = rng.random() * tot
    L = items[-1][0]
    a = 0
    for l, c in items:
        a += c
        if r <= a:
            L = l
            break
    out = [pm._samp(pm.start, rng)]
    for i in range(1, L):
        ph = pm._phase(i, L)
        d = pm._dist(ph, out[-pm.order:])
        if not d:
            out.append(out[-1])
            continue
        if steer:
            it = list(d.items())
            ws = [c * np.exp(2.0 * (float(E[w2i[w]] @ tv) if w in w2i else 0.0))
                  for w, c in it]
            s = sum(ws)
            rr = rng.random()
            acc = 0
            pick = it[-1][0]
            for (w, _), x in zip(it, ws):
                acc += x / s
                if rr <= acc:
                    pick = w
                    break
            out.append(pick)
        else:
            out.append(pm._samp(d, rng))
    return out


def sim(words, tv, w2i, E):
    vs = [float(E[w2i[w]] @ tv) for w in words if w in w2i]
    return float(np.mean(vs)) if vs else 0.0


def main():
    print("SEMANTICS: topic-steered generation")
    text = open("corpus.txt", encoding="utf-8", errors="ignore").read()[:600000]
    sents = [s.strip() for s in re.split(r"[.!?]", text)
             if 5 < len(s.strip()) < 300]
    cut = int(len(sents) * 0.85)
    vocab, w2i, E = build_embedding(sents[:cut])
    print(f"vocab={len(vocab)} embedding={E.shape}")
    pm = PhaseModel(2)
    pm.fit(sents[:cut])
    rng = random.Random(0)
    for topic in [w for w in ["love", "money", "ship", "war"] if w in w2i]:
        tv = E[w2i[topic]]
        base = [gen(pm, rng, tv, w2i, E, False) for _ in range(40)]
        st = [gen(pm, rng, tv, w2i, E, True) for _ in range(40)]
        bs = np.mean([sim(w, tv, w2i, E) for w in base])
        ss = np.mean([sim(w, tv, w2i, E) for w in st])
        print(f"  '{topic}': unsteered={bs:.3f} steered={ss:.3f} "
              f"(+{ss-bs:.3f})")
    tv = E[w2i["love"]]
    print("sample steered (love):")
    for _ in range(3):
        print("   ", " ".join(gen(pm, rng, tv, w2i, E, True)))
    print("VERDICT: counted embedding steers topics (semantic control, no grad);")
    print("topical coherence, not comprehension.")


if __name__ == "__main__":
    main()