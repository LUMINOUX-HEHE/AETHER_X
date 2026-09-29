p = "cortex.py"
s = open(p, encoding="utf-8").read()
old = '''    def _fit_linear(self, X, y):
        """Ridge least-squares dense weights ( form, no search)."""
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
            return None'''
new = '''    def _fit_linear(self, X, y):
        """Proper logistic regression by IRLS (full-vector Newton)."""
        try:
            T, n = X.shape
            Xb = np.hstack([X, np.ones((T, 1))])
            w = np.zeros(n + 1)
            lam = 1e-3
            for _ in range(8):
                z = Xb @ w
                p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
                g = Xb.T @ (p - y) + lam * w
                W = p * (1.0 - p) + 1e-6
                H = Xb.T @ (Xb * W[:, None]) + lam * np.eye(n + 1)
                try:
                    step = np.linalg.solve(H, g)
                except np.linalg.LinAlg:
                    break
                w -= step
                if np.linalg.norm(step) < 1e-7:
                    break
            if not np.all(np.isfinite(w)):
                return None
            self.bias += float(w[-1])
            return w[:-1]
        except Exception:
            return None'''
assert old in s, "not found"
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("IRLS installed")
