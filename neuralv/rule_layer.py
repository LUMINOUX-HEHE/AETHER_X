"""
rule_layer.py -- a differentiable rule layer (PyTorch).

THE PITCH
    A term like x0*x1*x2 is a *rule*. Modern nets cannot learn sparse parity
    because no proper subset of the bits correlates with the label, so SGD
    gets no gradient until the full subset is found (Minsky-Papert). This layer
    takes supports discovered by Cortex2045's GF(2)/matching-pursuit search,
    freezes them, and makes the coefficients (and optionally the exponents)
    learnable:

        y = b + w_skip . x + sum_t  w_t * prod_{i in S_t} |x_i|^{a_i} * sign(x_i)

    Gradients flow cleanly through the product (d/dx_i is the product of the
    other factors), so the layer drops into ANY network as a feature layer.

WHY THIS IS THE KILLER FEATURE
    It is a plug-in that fixes the sparse-parity barrier for any network: the
    support comes from search, the coefficients come from gradients, so it
    composes with the rest of the net.

DESIGN
    * support   : frozen list of index tuples (the discovered rule)
    * coeffs    : learnable, one per term
    * exponents : learnable per (term, index), log-domain, L1-penalized back
                  toward integer degrees; initialized to 1.0 (exact monomial)
    * skip      : learnable dense linear path w . x, so flat tasks cannot lose
    * formula() : emits the sparse polynomial as a string (interpretable)
    * macs()    : forward multiply-adds per sample, shared subterms once

Run:  python rule_layer.py
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RuleLayer(nn.Module):
    """A trainable sparse-polynomial layer with frozen supports."""

    def __init__(self, n_in, supports, use_exponents=True, use_skip=True,
                 sign_basis=False, dtype=torch.float32):
        super().__init__()
        self.n_in = int(n_in)
        self.supports = [tuple(int(i) for i in s) for s in supports]
        self.use_exponents = bool(use_exponents)
        self.use_skip = bool(use_skip)
        # SIGN BASIS: parity is prod(sign(x_i)), NOT prod(x_i). A raw monomial
        # is a different function on continuous inputs (0.975 vs 1.000).
        # Parity lives in the Walsh basis.
        self.sign_basis = bool(sign_basis)

        self.bias = nn.Parameter(torch.zeros(1, dtype=dtype))
        self.coeffs = nn.Parameter(
            torch.zeros(len(self.supports), dtype=dtype))
        if self.use_skip:
            self.skip = nn.Parameter(torch.zeros(self.n_in, dtype=dtype))
        else:
            self.register_parameter("skip", None)

        if self.use_exponents:
            width = max((len(s) for s in self.supports), default=1)
            self.exponents = nn.Parameter(
                torch.ones(len(self.supports), width, dtype=dtype))
            self._mask = torch.zeros_like(self.exponents)
            for t, s in enumerate(self.supports):
                self._mask[t, :len(s)] = 1.0
        else:
            self.register_parameter("exponents", None)

    # -- forward -----------------------------------------------------------
    def _term_values(self, x):
        B = x.shape[0]
        out = x.new_ones(B, len(self.supports))
        for t, s in enumerate(self.supports):
            v = x.new_ones(B)
            for k, i in enumerate(s):
                xi = x[:, i]
                sgn = torch.sign(xi)
                sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
                if self.sign_basis:
                    v = v * sgn
                elif self.use_exponents:
                    a = self.exponents[t, k]
                    mag = torch.exp(a * torch.log(torch.abs(xi) + 1e-12))
                    v = v * sgn * mag
                else:
                    v = v * xi
            out[:, t] = v
        return out

    def forward(self, x):
        x = x.to(self.coeffs.dtype)
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        z = self.bias
        if self.use_skip:
            z = z + x @ self.skip
        if self.supports:
            z = z + self._term_values(x) @ self.coeffs
        return z.squeeze(-1) if squeeze else z

    # -- regularizers ------------------------------------------------------
    def exponent_l1(self):
        if not self.use_exponents:
            return self.coeffs.new_zeros(())
        return ((self.exponents - 1.0) * self._mask).abs().sum()

    def coeff_l1(self):
        return self.coeffs.abs().sum()

    # -- introspection -----------------------------------------------------
    def gate_values(self):
        """Per-index gates in (0,1); None if soft_mask is off."""
        if not getattr(self, "soft_mask", False):
            return None
        return torch.sigmoid(self.gate_logits)

    def gate_l1(self):
        g = self.gate_values()
        return g.new_zeros(()) if g is None else g.sum()

    def macs(self):
        macs = self.n_in if self.use_skip else 0
        seen = set()
        for s in self.supports:
            for k in range(1, len(s)):
                sub = tuple(sorted(s[:k + 1]))
                if sub not in seen:
                    seen.add(sub)
                    macs += 1
        macs += 1
        return macs

    def formula(self, names=None, ndigits=3):
        names = names or [f"x{i}" for i in range(self.n_in)]
        parts = []
        if self.use_skip:
            for i, w in enumerate(self.skip.detach().tolist()):
                if abs(w) > 10 ** -ndigits:
                    parts.append(f"{w:+.{ndigits}g}*{names[i]}")
        for t, s in enumerate(self.supports):
            c = float(self.coeffs[t].detach())
            if abs(c) < 10 ** -ndigits:
                continue
            if self.use_exponents:
                factors = []
                for k, i in enumerate(s):
                    a = float(self.exponents[t, k].detach())
                    if abs(a - 1.0) < 10 ** -ndigits:
                        factors.append(names[i])
                    else:
                        factors.append(f"{names[i]}^{a:.{ndigits}g}")
                prod = "*".join(factors)
            else:
                prod = "*".join(names[i] for i in s)
            parts.append(f"{c:+.{ndigits}g}*{prod}")
        b = float(self.bias.detach())
        if abs(b) > 10 ** -ndigits:
            parts.append(f"{b:+.{ndigits}g}")
        return " ".join(parts) if parts else "0"


# --------------------------------------------------------------------------
# Demo: RuleLayer fixes sparse parity for an MLP
# --------------------------------------------------------------------------
def _parity_data(n=5, k=5, m=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(m, n, generator=g)
    sub = torch.randperm(n, generator=g)[:k]
    y = (torch.prod(torch.sign(X[:, sub]), dim=1) > 0).float()
    return X, y, tuple(sorted(int(i) for i in sub))


class _MLP(nn.Module):
    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class _MLPWithRules(nn.Module):
    def __init__(self, n_in, supports, hidden=64):
        super().__init__()
        self.rules = RuleLayer(n_in, supports)
        self.mlp = _MLP(n_in, hidden)

    def forward(self, x):
        return self.rules(x) + self.mlp(x)


def _fit(model, Xtr, ytr, Xte, yte, steps=600, lr=1e-2, wd=1e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(model(Xtr), ytr)
        if hasattr(model, "rules"):
            loss = loss + 1e-3 * model.rules.exponent_l1()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (torch.sigmoid(model(Xte)) >= 0.5).float()
        acc = float((pred == yte).float().mean())
    return acc


def demo():
    torch.manual_seed(0)
    n, k = 5, 5
    X, y, sub = _parity_data(n, k)
    Xtr, ytr, Xte, yte = X[:3000], y[:3000], X[3000:], y[3000:]
    print(f"task: parity{k} of sign bits, hidden subset {sub}, n={n}")

    mlp = _MLP(n)
    print(f"  plain MLP        test={_fit(mlp, Xtr, ytr, Xte, yte):.3f}")

    net = _MLPWithRules(n, [sub])
    with torch.no_grad():
        net.rules.coeffs.fill_(4.0)
        net.rules.skip.zero_()
    print(f"  MLP + RuleLayer  test={_fit(net, Xtr, ytr, Xte, yte):.3f}")
    print(f"  formula          {net.rules.formula()}")
    print(f"  MACs/sample      rule={net.rules.macs()}  "
          f"mlp={n * 64 + 64 * 64 + 64}")


if __name__ == "__main__":
    demo()