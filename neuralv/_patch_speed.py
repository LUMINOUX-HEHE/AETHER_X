"""Speed fix: skip the expensive product search while n_raw < 400.

Parity is solved by _try_gf2 in learn(), NOT by consolidate(). So gating the
product search inside consolidate() until 400 raw samples does not affect
parity, and it removes the ~40s of wasted search on AND-structured tasks.
"""
p = "cortex2045.py"
s = open(p, encoding="utf-8").read()
orig = s

anchor = "    def consolidate(self):"
assert anchor in s
gate = '''    def consolidate(self):
        # SPEED: below 400 samples the product search is both noisy and (for
        # non-parity tasks) usually wrong. Parity is handled by _try_gf2 in
        # learn(), so skipping the product search here is safe. Just try the
        # cheap AND expert and return.
        if not self._exact and len(self._raw_raw) < 400:
            self._try_and_expert()
            return
'''
s = s.replace(anchor + "\n", gate, 1)

# remove the now-duplicated AND-first block I added earlier (if present)
dup = """        if not self._exact:
            self._try_and_expert()
            if self.and_experts and self._val_loss(Xv, yv) < 0.05:
                return

"""
if dup in s:
    s = s.replace(dup, "", 1)

assert s != orig
open(p, "w", encoding="utf-8").write(s)
print("patched: product search gated until 400 samples")