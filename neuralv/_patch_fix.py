"""Concrete fix:
   (1) deterministic RNG (seed globals in __init__)
   (2) robust AND-gate selection by RELATIVE correlation
   (3) fast path: skip the expensive product search once AND explains data
"""
p = "cortex2045.py"
s = open(p, encoding="utf-8").read()
orig = s

# (1) deterministic RNG in __init__
a = "        self._child_dim = self.n_in + 1"
assert a in s
s = s.replace(
    a,
    a + "\n        random.seed(0)\n        np.random.seed(0)", 1)

# (2) replace the whole _try_and_expert body with a robust version
start = s.index("    def _try_and_expert(self):")
nxt = s.index("\n    def ", start + 10)
new_method = '''    def _try_and_expert(self):
        """Build ONE XOR-of-AND expert.

        Robust selection: rank every disjoint AND pair by |corr(AND_ij, r)|,
        then keep pairs whose correlation is within 60% of the TOP pair
        (relative threshold). True ANDs in an XOR-of-ANDs all score alike;
        noise pairs fall far below. An absolute floor picks 2 gates some runs
        and 3 others -- that was the 0.74/1.00 instability.
        """
        if self._exact or self.and_experts:
            return
        n_raw = len(self._raw_raw)
        if n_raw < 64:
            return
        Xr = np.array(list(self._raw_raw))
        ys = np.array([q[1] for q in list(self._raw)[-n_raw:]])
        m = min(len(Xr), len(ys))
        Xr, ys = Xr[-m:], ys[-m:]

        z = self._raw_margin(Xr)
        r = ys - _sigmoid(z)
        if np.abs(r).mean() < 0.02:
            return
        B = (Xr > 0.0).astype(np.float64)
        rc = r - r.mean()
        rn = np.linalg.norm(rc) + 1e-9
        n = Xr.shape[1]
        cands = []
        for i in range(n):
            for j in range(i + 1, n):
                col = B[:, i] * B[:, j]
                cc = col - col.mean()
                corr = abs(float(cc @ rc)) / (
                    (np.linalg.norm(cc) + 1e-9) * rn)
                cands.append((corr, (i, j)))
        cands.sort(reverse=True)
        if not cands:
            return
        top = cands[0][0]
        rel = 0.6 * top                      # relative threshold
        gates, gused = [], set()
        for c, (i, j) in cands:
            if c < rel or len(gates) >= 4:
                break
            if i in gused or j in gused:
                continue
            gates.append((i, j))
            gused.update((i, j))
        if len(gates) < 2:
            return

        exp = ANDProductExpert(gates)
        col = exp.raw_column(Xr)
        w = self._newton(col, z, ys)
        if abs(w) < 1e-6:
            return
        exp.w = w
        n_val = max(1, int(_VAL_FRAC * m))
        idx = list(range(m))
        random.shuffle(idx)
        vi = idx[:n_val]
        before = float(np.mean((_sigmoid(z[vi]) - ys[vi]) ** 2))
        after = float(np.mean((_sigmoid(z[vi] + w * col[vi]) - ys[vi]) ** 2))
        if after <= before + 1e-4:
            self.and_experts.append(exp)

'''
s = s[:start] + new_method + s[nxt + 1:]

# (3) fast path in consolidate: skip product search once AND explains data
a3 = "        before = self._val_loss(Xv, yv)\n        snap = self._snapshot()"
assert a3 in s
s = s.replace(
    a3,
    "        # SPEED: if an AND expert already explains the data, skip the\n"
    "        # expensive product search (combinations_with_replacement).\n"
    "        if self.and_experts:\n"
    "            self._joint_refit(X[fit_idx], y[fit_idx])\n"
    "            if self._val_loss(Xv, yv) < 0.05:\n"
    "                return\n\n" + a3, 1)

assert s != orig
open(p, "w", encoding="utf-8").write(s)
print("patched: deterministic + robust gates + fast path")