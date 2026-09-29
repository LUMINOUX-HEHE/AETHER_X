p = "cortex.py"
s = open(p, encoding="utf-8").read()
anchor = "    # -- compaction ---------------------------------------------------------"
assert anchor in s
method = '''    def _gf2_parity(self, X, y):
        """Exact parity-subset recovery over GF(2), O(T*n^2)."""
        T, n = X.shape
        rows, rhs = [], []
        for i in range(T):
            row = [1 if X[i, j] < 0 else 0 for j in range(n)]
            row.append(1)
            rows.append(row)
            rhs.append(0 if y[i] > 0.5 else 1)
        m, ncol = len(rows), n + 1
        piv = [-1] * ncol
        r = 0
        for c in range(ncol):
            sel = -1
            for i in range(r, m):
                if rows[i][c]:
                    sel = i
                    break
            if sel < 0:
                continue
            rows[r], rows[sel] = rows[sel], rows[r]
            rhs[r], rhs[sel] = rhs[sel], rhs[r]
            for i in range(m):
                if i != r and rows[i][c]:
                    for j in range(c, ncol):
                        rows[i][j] ^= rows[r][j]
                    rhs[i] ^= rhs[r]
            piv[c] = r
            r += 1
            if r == m:
                break
        for i in range(r, m):
            if not any(rows[i][:ncol]) and rhs[i]:
                return None
        sol = [0] * ncol
        for c in range(ncol):
            if piv[c] >= 0:
                sol[c] = rhs[piv[c]]
        subset = tuple(i for i in range(n) if sol[i])
        return subset if len(subset) >= 2 else None

    def _try_gf2(self):
        if len(self._raw) < self.n_in + 2:
            return False
        seq = list(self._raw)
        X = np.array([q[0] for q in seq])
        y = np.array([q[1] for q in seq])
        sub = self._gf2_parity(X, y)
        if sub is None:
            return False
        if any(e.kind == "prod" and set(e.idxs) == set(sub) for e in self.experts):
            return True
        z = self._margin(X)
        col = self._column(X, sub, 0)
        w = self._newton(col, z, y)
        if abs(w) < 1e-6:
            return False
        before = float(np.linalg.norm(y - _sigmoid(z)))
        after = float(np.linalg.norm(y - _sigmoid(z + w * col)))
        if after < 0.5 * before:
            self.experts.append(Expert(sub, 0, w))
            return True
        return False

'''
s = s.replace(anchor, method + anchor, 1)
old = """        if self.ticks - self._last_consolidate >= _CONSOLIDATE_EVERY:
            self.consolidate()"""
new = """        if self.ticks - self._last_consolidate >= _CONSOLIDATE_EVERY:
            if not self._try_gf2():
                self.consolidate()
            else:
                self._last_consolidate = self.ticks"""
assert old in s
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("gf2 installed")