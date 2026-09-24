import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq.model import *
pi = 0.004; e = Stationary(pi=pi); k1 = floor_cap(e)
def runs(k, fee, d=0.999): return run_exists(Fund(pi=pi, kappa=k, delta=d, fee=fee, fee_trigger=k1, T=500))[0]
rows = []
for k in [0.045, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7]:
    lo, hi = 0.0, 0.3
    if not runs(k, 0.0): rows.append((k, 0.0)); continue
    for _ in range(18):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if runs(k, m) else (lo, m)
    rows.append((k, hi)); print(k, hi, float(robust_fee(k, e)))
np.savetxt("results/minfee_delta1.csv", np.array(rows), delimiter=",", header="kappa,minfee", comments="")
