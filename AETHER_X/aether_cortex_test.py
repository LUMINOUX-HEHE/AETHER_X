"""
aether_cortex_test.py -- Cortex2045+AETHER_X vs Cortex2045 vs MLP.

THE COMBINED NEURON (what we are testing)
  Cortex2045 FINDS the support (which variables matter) -- cheap, online.
  AETHER_X   SOLVES exactly over that support (bits + AND-pairs, GF(2)).

  Why it can win:
    Cortex2045 alone  : greedy additive fit -> stuck at chance on XOR-of-AND
    AETHER_X alone    : exact, but C(n,k) over ALL vars -> explodes
    combined          : finder shrinks the var set, solver enumerates only
                        within it -> exact AND fast.

HARD TASK (fast): n=16
  y = PARITY(bits 0..4) XOR AND(5,6) XOR AND(7,8), 7 noise distractors.
  Parity -> no low-order correlation. AND -> needs degree 2. Noise -> traps.

Run:  python aether_cortex_test.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from cortex2045 import Cortex2045

try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


# ------------------------------------------------------------- GF(2)
def gf2_solve(feats, y):
    N, m = len(y), len(feats)
    rows = []
    for i in range(N):
        v = 0
        for j in range(m):
            if feats[j][i]:
                v |= (1 << j)
        if y[i]:
            v |= (1 << m)
        rows.append(v)
    mask = (1 << m) - 1
    piv, r = {}, 0
    for col in range(m):
        sel = -1
        for i in range(r, N):
            if (rows[i] >> col) & 1:
                sel = i
                break
        if sel < 0:
            continue
        rows[r], rows[sel] = rows[sel], rows[r]
        for i in range(N):
            if i != r and ((rows[i] >> col) & 1):
                rows[i] ^= rows[r]
        piv[col] = r
        r += 1
    for i in range(N):
        if (rows[i] & mask) == 0 and ((rows[i] >> m) & 1):
            return None
    return [c for c in piv if (rows[piv[c]] >> m) & 1]


def _eval(feats_te, sol):
    p = np.zeros(len(feats_te[0]), dtype=np.uint8)
    for c in sol:
        p ^= feats_te[c]
    return p


# ------------------------------------------------------------- task
def task(seed=0, N=700, n=16):
    rng = np.random.RandomState(seed)
    X = (rng.rand(N, n) > 0.5).astype(np.uint8)   # 0/1 bits
    par = X[:, 0].copy()
    for i in range(1, 5):
        par ^= X[:, i]
    y = (par ^ (X[:, 5] & X[:, 6]) ^ (X[:, 7] & X[:, 8])).astype(np.uint8)
    ntr = int(N * 0.75)
    return X[:ntr], y[:ntr], X[ntr:], y[ntr:]


# ------------------------------------------- Cortex2045 alone
def run_cortex(Xtr, ytr, Xte, yte):
    n = Xtr.shape[1]
    net = Cortex2045(n)
    t0 = time.perf_counter()
    for i in range(len(ytr)):
        x = Xtr[i].astype(float) * 2.0 - 1.0     # 0/1 -> -1/+1
        net.step(x)
        net.learn(float(ytr[i]))
    train_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    ok = 0
    for i in range(len(yte)):
        x = Xte[i].astype(float) * 2.0 - 1.0
        ok += int(net.predict(x) == int(yte[i]))
    inf_t = time.perf_counter() - t0
    return ok / len(yte), train_t, inf_t, net


# ------------------------------------------- support extraction
def cortex_support(net, w_thr=0.05):
    idxs = set()
    for e in net.experts:
        if abs(e.w) > w_thr:
            idxs.update(int(i) for i in e.idxs)
    for e in net.and_experts:
        idxs.update(int(i) for i in e.idxs)
    if net._exact_rule is not None:
        idxs.update(int(i) for i in net._exact_rule)
    return sorted(idxs)


# ------------------------------------------- Cortex2045 + AETHER_X
def run_combined(net, Xtr, ytr, Xte, yte, hybrid=True):
    """
    AETHER_X solves exactly.
      hybrid=True : all n bits (parity is degree-1) + AND-pairs only within
                    the Cortex2045 support (keeps C(s,2) small).
      hybrid=False: bits + AND-pairs only within the support.
    """
    n = Xtr.shape[1]
    sup = cortex_support(net)
    if not sup:
        sup = list(range(n))

    t0 = time.perf_counter()
    F, Fe = [], []
    if hybrid:
        base = list(range(n))
    else:
        base = sup
    for i in base:
        F.append(Xtr[:, i])
        Fe.append(Xte[:, i])
    for i, j in itertools.combinations(sup, 2):
        F.append(Xtr[:, i] & Xtr[:, j])
        Fe.append(Xte[:, i] & Xte[:, j])
    sol = gf2_solve(F, ytr)
    dt = time.perf_counter() - t0
    if sol is None:
        return 0.0, dt, sup, len(F)
    acc = float(np.mean(_eval(Fe, sol) == yte))
    return acc, dt, sup, len(F)


# ------------------------------------------- MLP
def run_mlp(Xtr, ytr, Xte, yte, steps=600, seed=0):
    if not HAVE_TORCH:
        return float("nan"), 0.0
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(),
                        nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        lf(net(Xt).squeeze(-1), yt).backward()
        opt.step()
    dt = time.perf_counter() - t0
    with torch.no_grad():
        Xe = torch.tensor(Xte, dtype=torch.float32)
        p = (torch.sigmoid(net(Xe).squeeze(-1)) >= 0.5).float().numpy()
    return float(np.mean(p == yte)), dt


# ------------------------------------------- main
def main():
    print("=" * 72)
    print("Cortex2045+AETHER_X  vs  Cortex2045  vs  MLP   (hard, fast)")
    print("=" * 72)

    Xtr, ytr, Xte, yte = task(seed=0)
    base = max(np.mean(yte == 1), np.mean(yte == 0))
    print(f"\nTask: n=16  y=PARITY(0..4) XOR AND(5,6) XOR AND(7,8) + 7 noise")
    print(f"train={len(ytr)} test={len(yte)} base_rate={base:.4f}\n")

    # -- Cortex2045 alone
    acc_c, ttr, tinf, net = run_cortex(Xtr, ytr, Xte, yte)
    sup = cortex_support(net)
    print(f"Cortex2045 (neuron)      : acc={acc_c:.3f}  "
          f"train={ttr:.1f}s inf={tinf:.2f}s")
    print(f"  recovered support      : {sup}")
    print(f"  experts={len(net.experts)} and_experts={len(net.and_experts)} "
          f"children={len(net.children)} exact={net._exact}")

    # -- combined (hybrid: all bits + AND-pairs in support)
    acc_h, dt_h, sup_h, f_h = run_combined(net, Xtr, ytr, Xte, yte,
                                           hybrid=True)
    print(f"\nCortex2045 + AETHER_X    : acc={acc_h:.3f}  solve={dt_h*1e3:.1f}ms"
          f"  feats={f_h}")

    # -- combined (strict: only support)
    acc_s, dt_s, sup_s, f_s = run_combined(net, Xtr, ytr, Xte, yte,
                                           hybrid=False)
    print(f"Cortex+AETHER (strict)   : acc={acc_s:.3f}  solve={dt_s*1e3:.1f}ms"
          f"  feats={f_s}")

    # -- ORACLE: AETHER_X with the TRUE support (isolates finder vs solver)
    class _O:
        pass
    o = _O()
    o.experts, o.and_experts, o._exact_rule = [], [], None
    o.experts = [type("E", (), {"w": 1.0, "idxs": (i,), "delay": 0})()
                 for i in range(9)]   # true support = bits 0..8
    acc_o, dt_o, sup_o, f_o = run_combined(o, Xtr, ytr, Xte, yte, hybrid=False)
    print(f"AETHER_X (TRUE support)  : acc={acc_o:.3f}  solve={dt_o*1e3:.1f}ms"
          f"  feats={f_o}   <- solver ceiling")

    # -- MLP
    acc_m, t_m = run_mlp(Xtr.astype(float), ytr, Xte.astype(float), yte)
    print(f"MLP baseline             : acc={acc_m:.3f}  train={t_m:.1f}s")

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    print(f"  Cortex2045 alone       : {acc_c:.3f}")
    print(f"  Cortex2045+AETHER_X    : {acc_h:.3f}")
    print(f"  MLP                    : {acc_m:.3f}")
    if acc_h >= 0.999 and acc_c < 0.9:
        print("  -> the FINDER+SOLVER split works: Cortex2045 supplies the")
        print("     support, AETHER_X solves it exactly. Combined beats both.")
    elif acc_h > acc_c + 0.05:
        print("  -> combined improves on the neuron alone (partial win).")
    else:
        print("  -> combined did NOT beat Cortex2045; support was wrong.")


if __name__ == "__main__":
    main()