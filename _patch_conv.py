p = "cortex.py"
s = open(p, encoding="utf-8").read()
s = s.replace("        if self._err_ema < 0.005 and self.experts:\n            return",
              "        if self._err_ema < 0.02 and self.experts:\n            return")
old_lin = """            if lin is not None and lin_gain > prod_gain and lin_gain > 0.0:
                self.experts.append(LinearExpert(lin * lw))
                added += 1"""
new_lin = """            if lin is not None and lin_gain > prod_gain and lin_gain > 0.0:
                existing = [e for e in self.experts if e.kind == "lin"]
                if existing:
                    existing[0].wvec = lin
                    existing[0].w = lw
                else:
                    self.experts.append(LinearExpert(lin * lw))
                added += 1"""
assert old_lin in s, "lin add not found"
s = s.replace(old_lin, new_lin)
old_guard = """            feat = self._best_feature(X, r)
            w = 0.0
            prod_gain = 0.0"""
new_guard = """            has_lin = any(e.kind == "lin" for e in self.experts)
            if has_lin and np.abs(r).mean() < 0.05:
                break
            feat = self._best_feature(X, r)
            w = 0.0
            prod_gain = 0.0"""
assert old_guard in s, "guard not found"
s = s.replace(old_guard, new_guard)
open(p, "w", encoding="utf-8").write(s)
print("patched")
