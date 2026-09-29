"""Diagnose: rank AND pairs against y vs against a corrupted residual."""
import numpy as np

rng = np.random.RandomState(0)
X = rng.randn(3000, 12)
b = (X > 0).astype(int)
a = np.stack([b[:, 0] & b[:, 1], b[:, 2] & b[:, 3], b[:, 4] & b[:, 5]], 1)
y = (a[:, 0] ^ a[:, 1] ^ a[:, 2]).astype(float)
Xtr, ytr = X[:2000], y[:2000]
B = (Xtr > 0).astype(float)


def top(target, label):
    tc = target - target.mean()
    tn = np.linalg.norm(tc) + 1e-9
    c = []
    for i in range(12):
        for j in range(i + 1, 12):
            col = B[:, i] * B[:, j]
            cc = col - col.mean()
            corr = abs(float(cc @ tc)) / ((np.linalg.norm(cc) + 1e-9) * tn)
            c.append((corr, (i, j)))
    c.sort(reverse=True)
    print(f"  {label}: " + "  ".join(f"{p}:{v:.3f}" for v, p in c[:6]))


print("TRUE AND pairs = (0,1),(2,3),(4,5)")
top(ytr, "vs label       ")
r2 = ytr - 0.4 + 0.3 * np.sign(Xtr[:, 0])
top(r2, "vs corrupted r ")