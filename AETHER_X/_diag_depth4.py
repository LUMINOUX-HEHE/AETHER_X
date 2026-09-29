"""Is degree-4 failure data-limited or architecture-limited?
Give AetherNet more samples and see if it solves."""
import numpy as np
from aether_net2 import AetherNet, task_xor_ands, _col, _mask, gf2_solve_masks

for N in [700, 2000, 5000, 20000]:
    Xtr, ytr, Xte, yte = task_xor_ands(16, 4, seed=0, N=N)
    net = AetherNet(16, max_depth=4).fit(Xtr, ytr, verbose=False)
    acc = net.score(Xte, yte) if net._fitted else 0.0
    print(f"N_train={len(ytr):>6d}  solved={net._fitted}  "
          f"depth={net.depth}  test={acc:.3f}")