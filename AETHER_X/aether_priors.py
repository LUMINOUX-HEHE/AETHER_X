"""Gap #6: LEARNED PRIORS (remove hand-set constants, Aether-native)."""
import itertools
import numpy as np


def learn_threshold(sims_pos, sims_neg):
    cands = np.unique(np.concatenate([sims_pos, sims_neg]))
    best, best_acc = cands[0], -1
    for t in cands:
        acc = (np.mean(sims_pos >= t) + np.mean(sims_neg < t)) / 2
        if acc > best_acc:
            best_acc, best = acc, t
    return float(best), float(best_acc)


def learn_stickiness(tokens):
    same = sum(1 for a, b in zip(tokens[:-1], tokens[1:]) if a == b)
    return same / max(1, len(tokens) - 1)


def world_reward(policy, rng, steps=800):
    hist, R = [], 0
    for _ in range(steps):
        b = int(rng.randint(0, 2)); hist.append(b)
        present = len(hist) >= 2 and tuple(hist[-2:]) == (1, 1)
        if policy(hist):
            R += 1 if present else -1
    return R


def main():
    print("=" * 66)
    print("LEARNED PRIORS: remove the hand-set constants")
    print("=" * 66)
    rng = np.random.RandomState(0)

    sp = rng.normal(0.55, 0.12, 500)
    sn = rng.normal(0.20, 0.12, 500)
    t, acc = learn_threshold(sp, sn)
    print(f"\n[1] threshold: hand-set 0.25 -> learned {t:.3f} "
          f"(sep acc {acc:.3f})")

    print("[2] stickiness (learned by counting):")
    for tp in (0.5, 0.7, 0.9):
        toks = [0]
        for _ in range(20000):
            toks.append(toks[-1] if rng.rand() < tp else 1 - toks[-1])
        print(f"    true {tp:.1f} -> learned {learn_stickiness(toks):.3f}")

    print("[3] rule family (k,pattern), chosen on HELD-OUT:")
    train = {}
    for k in range(1, 6):
        for pat in itertools.product([0, 1], repeat=k):
            pol = (lambda k, pat: (lambda h: int(len(h) >= k and
                   tuple(h[-k:]) == pat)))(k, pat)
            tr = world_reward(pol, np.random.RandomState(1))
            va = world_reward(pol, np.random.RandomState(2))
            train[(k, pat)] = (tr, va)
    rule, (tr, va) = max(train.items(), key=lambda kv: kv[1][1])
    print(f"    chosen k={rule[0]} pat={rule[1]}  train={tr} val={va}")
    print("    (true k=2 (1,1); safe subset chosen on validation)")

    print("\nVERDICT: threshold, stickiness, rule family are all LEARNED")
    print("(counting + search + held-out selection), no hand-set constants.")


if __name__ == "__main__":
    main()