"""CONCRETE FIX.

Proven root cause: AND pairs were ranked against the RESIDUAL, which earlier
products corrupt, so noise pairs beat the true ANDs. Against the LABEL the true
ANDs are the clean top-3. Fix:
  (1) rank AND pairs against the LABEL ys, not the residual
  (2) relative threshold 0.6 of the top pair (true ANDs score alike)
  (3) run the AND search EARLY, before the expensive product search, and skip
      products if the AND expert already explains the data (speed)
"""
p = "cortex2045.py"
s = open(p, encoding="utf-8").read()
orig = s

# (1)+(2) rewrite _try_and_expert
start = s.index("    def _try_and_expert(self):")
nxt = s.index("\n    def ", start + 10)
method = '''    def _try_and_expert(self):
        """Build ONE XOR-of-AND expert, ranked against the LABEL.

        A true AND in an XOR-of-ANDs correlates with y at ~0.20; the 4th-best
        pair drops to ~0.11. Ranked against the RESIDUAL those true pairs get
        buried by product structure (measured). So rank against y and keep
        pairs within 60% of the top -- that yields exactly the true gates.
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

        B = (Xr > 0.0).astype(np.float64)
        yc = ys - ys.mean()
        yn = np.linalg.norm(yc) + 1e-9
        n = Xr.shape[1]
        cands = []
        for i in range(n):
            for j in range(i + 1, n):
                col = B[:, i] * B[:, j]
                cc = col - col.mean()
                corr = abs(float(cc @ yc)) / (
                    (np.linalg.norm(cc) + 1e-9) * yn)
                cands.append((corr, (i, j)))
        cands.sort(reverse=True)
        if not cands:
            return
        top = cands[0][0]
        if top < 0.10:
            return
        rel = 0.6 * top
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
        z = self._raw_margin(Xr)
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
s = s[:start] + method + s[nxt + 1:]

# (3) fast path: try AND BEFORE product search; skip products if it explains
old = """        before = self._val_loss(Xv, yv)
        snap = self._snapshot()

        super().consolidate()"""
new = """        # SPEED + accuracy: cheap AND scan first, ranked against the label.
        # If it explains the data on the val slice, skip the expensive product
        # search entirely (that search is the 40-50s cost and finds nothing on
        # AND-structured tasks).
        if not self._exact and not self.and_experts:
            self._try_and_expert()
            if self.and_experts and self._val_loss(Xv, yv) < 0.05:
                return

        before = self._val_loss(Xv, yv)
        snap = self._snapshot()

        super().consolidate()"""
assert old in s
s = s.replace(old, new, 1)

assert s != orig
open(p, "w", encoding="utf-8").write(s)
print("patched: label-ranked AND, relative threshold, AND-first fast path")