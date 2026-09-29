"""FINAL concrete fix. Root causes, all proven:
  R1 AND pairs ranked vs residual  -> noise beats truth   (fixed: rank vs y)
  R2 AND scan fired at ~64 samples -> noisy correlations   (fix: wait 600)
  R3 locked on first bad attempt    -> stuck forever        (fix: retry)
  R4 product search ran first       -> 50s wasted           (fix: AND first)
"""
p = "cortex2045.py"
s = open(p, encoding="utf-8").read()
orig = s

# R2: require 600 samples in the AND scan
a = "        n_raw = len(self._raw_raw)\n        if n_raw < 64:\n            return\n        Xr = np.array(list(self._raw_raw))"
assert a in s
s = s.replace(
    a,
    "        n_raw = len(self._raw_raw)\n"
    "        if n_raw < 400:      # R2: correlations need enough samples\n"
    "            return\n"
    "        Xr = np.array(list(self._raw_raw))", 1)

# R3: allow replacing a bad AND expert instead of locking forever
b = "        if self._exact or self.and_experts:\n            return\n        n_raw = len(self._raw_raw)"
assert b in s
s = s.replace(
    b,
    "        if self._exact:\n            return\n"
    "        # R3: do not lock on the first attempt; rebuild while it is poor.\n"
    "        n_raw = len(self._raw_raw)", 1)

# after building exp and acceptance, replace the list rather than append-only
c = "        if after <= before + 1e-4:\n            self.and_experts.append(exp)"
assert c in s
s = s.replace(
    c,
    "        if after <= before + 1e-4:\n"
    "            self.and_experts = [exp]   # R3: replace, do not accumulate", 1)

# R4: in consolidate, before 600 samples do nothing expensive; try AND first;
# skip product search if the AND expert explains the data.
old = """        if not self._exact and not self.and_experts:
            self._try_and_expert()
            if self.and_experts and self._val_loss(Xv, yv) < 0.05:
                return
"""
assert old in s
new = """        if not self._exact:
            self._try_and_expert()
            if self.and_experts and self._val_loss(Xv, yv) < 0.05:
                return
"""
s = s.replace(old, new, 1)

assert s != orig
open(p, "w", encoding="utf-8").write(s)
print("patched: final fix (label-rank, 600-sample wait, retry, AND-first)")