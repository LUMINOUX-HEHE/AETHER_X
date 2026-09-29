"""Patch: AND-first. If the cheap AND expert explains the data, skip the
expensive product search (combinations_with_replacement) entirely."""
p = "cortex2045.py"
s = open(p, encoding="utf-8").read()
orig = s

# 1) init flag
a = "        self.and_experts = []"
assert a in s
s = s.replace(a, a + "\n        self._and_locked = False", 1)

# 2) learn(): try AND FIRST; if it locks, skip consolidate
old = """        if self.ticks - self._last_consolidate >= _CONSOLIDATE_EVERY:
            # exact GF(2) parity solve FIRST -- CortexNeuron.learn calls this
            # and our override was bypassing it, which is why parity5 stalled
            # at ~85% instead of the exact 100% the solver can reach.
            if self._try_gf2():
                self._maybe_lock_exact()
                self._last_consolidate = self.ticks
            else:
                self.consolidate()"""
new = """        if self.ticks - self._last_consolidate >= _CONSOLIDATE_EVERY:
            # SPEED: cheap AND-pair scan BEFORE the expensive product search.
            # If an AND expert nails the residual, lock it and skip the
            # combinations-with-replacement search (that is the 50s cost).
            if not self._exact and not self._and_locked:
                self._try_and_expert()
                if self._and_lock_check():
                    self._last_consolidate = self.ticks
                    return
            if self._try_gf2():
                self._maybe_lock_exact()
                self._last_consolidate = self.ticks
            else:
                self.consolidate()"""
assert old in s
s = s.replace(old, new, 1)

# 3) helper _and_lock_check, inserted before _try_and_expert
a3 = "    def _try_and_expert(self):"
assert a3 in s
helper = '''    def _and_lock_check(self):
        """Set _and_locked if the current AND expert already explains the data
        on a held-out slice. Then the product search is skipped."""
        if self._and_locked or not self.and_experts:
            return self._and_locked
        n_raw = len(self._raw_raw)
        if n_raw < 64:
            return False
        Xr = np.array(list(self._raw_raw)[-(self.n_in + 64):])
        ys = np.array([q[1] for q in list(self._raw)[-len(Xr):]])
        z = self._raw_margin(Xr)
        err = float(np.mean(np.abs(_sigmoid(z) - ys)))
        if err < 0.05:
            self._and_locked = True
        return self._and_locked

'''
s = s.replace(a3, helper + a3, 1)

assert s != orig
open(p, "w", encoding="utf-8").write(s)
print("patched: AND-first fast path")