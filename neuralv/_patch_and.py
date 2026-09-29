"""Patch cortex2045.py: merge the AND-gate expert INTO Cortex2045."""
p = "cortex2045.py"
s = open(p, encoding="utf-8").read()
orig = s

# 1) insert ANDProductExpert class before class Cortex2045
cls = '''
class ANDProductExpert:
    """An XOR of AND gates, as ONE expert inside Cortex2045.

    column/activate: prod_g (2*AND_g(x) - 1), where AND_g = 1[all x_i>0].
    Evaluated on RAW signs (a threshold at 0 must not be moved by the running
    mean). This is the threshold basis + composition that products cannot give.
    """

    __slots__ = ("gates", "w", "macs", "kind", "idxs", "delay")

    def __init__(self, gates, w=0.0):
        self.gates = [tuple(int(i) for i in g) for g in gates]
        self.w = float(w)
        self.kind = "and"
        self.idxs = tuple(sorted(i for g in self.gates for i in g))
        self.delay = 0
        self.macs = sum(len(g) for g in self.gates) + len(self.gates)

    def raw_activate(self, xr):
        v = 1.0
        for g in self.gates:
            a = 1.0
            for i in g:
                if xr[i] <= 0.0:
                    a = 0.0
                    break
            v *= (2.0 * a - 1.0)
        return v

    def raw_column(self, X):
        T = X.shape[0]
        out = np.ones(T)
        for g in self.gates:
            a = np.ones(T)
            for i in g:
                a = a * (X[:, i] > 0.0)
            out = out * (2.0 * a - 1.0)
        return out


'''
anchor = "class Cortex2045(CortexNeuron):"
assert anchor in s
s = s.replace(anchor, cls + anchor, 1)

# 2) init: add and_experts list
a2 = "        self._child_dim = self.n_in + 1"
assert a2 in s
s = s.replace(a2, a2 + "\n        self.and_experts = []", 1)

# 3) step: add AND contribution after the normalized-expert loop
a3 = """        z = self.bias
        macs = 0
        for e in self.experts:
            tap = self._tap(e.delay)
            z += e.w * e.activate(tap)
            macs += e.macs
"""
assert a3 in s
s = s.replace(a3, a3 + """        for e in self.and_experts:
            z += e.w * e.raw_activate(raw)
            macs += e.macs
""", 1)

# 4) proba: add AND contribution
a4 = """        xa = self._normalize_apply(x)
        z = self.bias
        for e in self.experts:
            z += e.w * e.activate(xa)
"""
assert a4 in s
s = s.replace(a4, a4 + """        for e in self.and_experts:
            z += e.w * e.raw_activate(raw)
""", 1)

# 5) consolidate: call the AND search
a5 = "        self._joint_refit(X[fit_idx], y[fit_idx])"
assert a5 in s
s = s.replace(a5, a5 + "\n        self._try_and_expert()", 1)

# 6) methods: raw margin + AND search, inserted before _try_grow_child
a6 = "    def _try_grow_child(self):"
assert a6 in s
methods = '''    def _raw_margin(self, Xr):
        """Margin evaluated on RAW inputs (for AND experts)."""
        Xn = (Xr - self.mean) / (np.sqrt(self.var) + 1e-6)
        z = super()._margin(Xn)
        for e in self.and_experts:
            z = z + e.w * e.raw_column(Xr)
        return z

    def _try_and_expert(self):
        """After products stall, try an XOR-of-AND expert on the residual.

        AND pairs are ranked by |corr(AND_ij, residual)| -- a true AND in an
        XOR-of-ANDs carries a real signal the sign-product feature lacks.
        One expert = prod_g(2*AND_g - 1), i.e. an exact XOR of the gates.
        """
        if self._exact:
            return
        n_raw = len(self._raw_raw)
        if n_raw < 64 or len(self.and_experts) >= 4:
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
        used = set(i for e in self.and_experts for g in e.gates for i in g)
        n = Xr.shape[1]
        cands = []
        for i in range(n):
            if i in used:
                continue
            for j in range(i + 1, n):
                if j in used:
                    continue
                col = B[:, i] * B[:, j]
                cc = col - col.mean()
                corr = abs(float(cc @ rc)) / (
                    (np.linalg.norm(cc) + 1e-9) * rn)
                cands.append((corr, (i, j)))
        cands.sort(reverse=True)
        thr = 4.0 / np.sqrt(m)
        gates = [g for c, g in cands[:3] if c >= thr]
        if not gates:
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
s = s.replace(a6, methods + a6, 1)

assert s != orig
open(p, "w", encoding="utf-8").write(s)
print("patched cortex2045.py OK")