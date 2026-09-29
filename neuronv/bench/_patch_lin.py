p = "cortex.py"
s = open(p, encoding="utf-8").read()

# predict
old_pred = """        xn = self._normalize_apply(x)
        z = self.bias
        for e in self.experts:
            v = 1.0
            for i in e.idxs:
                v *= xn[i]
            z += e.w * v
        return 1 if z >= 0.0 else 0"""
new_pred = """        xn = self._normalize_apply(x)
        z = self.bias
        for e in self.experts:
            z += e.w * e.activate(xn)
        return 1 if z >= 0.0 else 0"""
assert old_pred in s, "predict not found"
s = s.replace(old_pred, new_pred)

# margin
old_m2 = """        xn = self._normalize_apply(x)
        z = self.bias
        for e in self.experts:
            v = 1.0
            for i in e.idxs:
                v *= xn[i]
            z += e.w * v
        return z"""
new_m2 = """        xn = self._normalize_apply(x)
        z = self.bias
        for e in self.experts:
            z += e.w * e.activate(xn)
        return z"""
assert old_m2 in s, "margin not found"
s = s.replace(old_m2, new_m2)

# step inner loop
old_step = """        z = self.bias
        macs = 0
        for e in self.experts:
            tap = self._tap(e.delay)
            v = 1.0
            for i in e.idxs:
                v *= tap[i]
            z += e.w * v
            macs += e.macs"""
new_step = """        z = self.bias
        macs = 0
        for e in self.experts:
            tap = self._tap(e.delay)
            z += e.w * e.activate(tap)
            macs += e.macs"""
assert old_step in s, "step not found"
s = s.replace(old_step, new_step)

# consolidate round -> add linear candidate
old_round = """        r0 = float(np.linalg.norm(y - _sigmoid(self._margin(X))))
        added = 0
        for _ in range(_EXPERTS_PER_ROUND):
            z = self._margin(X)
            r = y - _sigmoid(z)
            if np.abs(r).mean() < 1e-3:
                break
            feat = self._best_feature(X, r)
            if feat is None:
                break
            idxs, delay = feat
            col = self._column(X, idxs, delay)
            w = self._newton(col, z, y)
            if abs(w) < 1e-6:
                break
            self.experts.append(Expert(idxs, delay, w))
            added += 1"""
new_round = """        r0 = float(np.linalg.norm(y - _sigmoid(self._margin(X))))
        added = 0
        lin = self._fit_linear(X, y)
        for _ in range(_EXPERTS_PER_ROUND):
            z = self._margin(X)
            r = y - _sigmoid(z)
            if np.abs(r).mean() < 1e-3:
                break
            feat = self._best_feature(X, r)
            w = 0.0
            prod_gain = 0.0
            if feat is not None:
                idxs, delay = feat
                col = self._column(X, idxs, delay)
                w = self._newton(col, z, y)
                prod_gain = r0 - float(np.linalg.norm(
                    y - _sigmoid(z + w * col)))
            lin_gain = 0.0
            lw = 0.0
            if lin is not None:
                lcol = X @ lin
                lw = self._newton(lcol, self._margin(X), y)
                lin_gain = r0 - float(np.linalg.norm(
                    y - _sigmoid(self._margin(X) + lw * lcol)))
            if lin is not None and lin_gain > prod_gain and lin_gain > 0.0:
                self.experts.append(LinearExpert(lin * lw))
                added += 1
            elif feat is not None and abs(w) >= 1e-6:
                self.experts.append(Expert(idxs, delay, w))
                added += 1
            else:
                break"""
assert old_round in s, "round not found"
s = s.replace(old_round, new_round)

# add _fit_linear before compaction
anchor = "    # -- compaction ---------------------------------------------------------"
add = """    def _fit_linear(self, X, y):
        \"\"\"Ridge least-squares dense weights ( form, no search).\"\"\"
        try:
            T, n = X.shape
            lam = 1e-3
            A = X.T @ X + lam * np.eye(n)
            yc = np.clip(y, 0.02, 0.98)
            t = np.log(yc / (1 - yc))
            w = np.linalg.solve(A, X.T @ t)
            if not np.all(np.isfinite(w)):
                return None
            return w
        except Exception:
            return None

    # -- compaction ---------------------------------------------------------"""
assert anchor in s, "compaction anchor not found"
s = s.replace(anchor, add, 1)

open(p, "w", encoding="utf-8").write(s)
print("linear expert wired")