p = "cortex.py"
s = open(p, encoding="utf-8").read()

old = """        r0 = float(np.linalg.norm(y - _sigmoid(self._margin(X))))
        added = 0
        lin = self._fit_linear(X, y)
        for _ in range(_EXPERTS_PER_ROUND):"""
new = """        r0 = float(np.linalg.norm(y - _sigmoid(self._margin(X))))
        added = 0
        lin = self._fit_linear(X, y)
        # SPEED: if a linear expert already explains the data, fit/store it
        # and RETURN -- never pay for the product search on a linear task.
        if lin is not None:
            zl = self._margin(X)
            lcol = X @ lin
            lw = self._newton(lcol, zl, y)
            lp = _sigmoid(zl + lw * lcol)
            if float(np.abs(y - lp).mean()) < 0.05:
                existing = [e for e in self.experts if e.kind == "lin"]
                if existing:
                    existing[0].wvec = lin
                    existing[0].w = lw
                else:
                    self.experts.append(LinearExpert(lin * lw))
                self._err_ema = 0.0
                self.experts = [e for e in self.experts if abs(e.w) > 1e-3]
                return
        for _ in range(_EXPERTS_PER_ROUND):"""
assert old in s, "consolidate head not found"
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("linear-early-return speed fix applied")