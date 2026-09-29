import random, time, cProfile, pstats, io
import numpy as np
from column import GatedColumn, BLOCKS, N_IN, _make_sample

random.seed(0)
np.random.seed(0)
rng = random.Random(0)
col = GatedColumn(n_in=N_IN)
pr = cProfile.Profile()
pr.enable()
t = time.time()
for name, start, width, fn in BLOCKS:
    for _ in range(1000):
        x, y = _make_sample(start, width, fn, rng)
        col.step_learn(x, y)
dt = time.time() - t
pr.disable()
print(f"column 4000 ticks: {dt:.2f}s cells={len(col.cells)}")
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(12)
print(s.getvalue())