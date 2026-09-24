"""Robustness of the tight-gate trap to phi at fixed V_n -- corrected solver
(renormalised state; shocked terminal value = NAV). Same grid as robust_phi.py."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from scipy.optimize import brentq
from gateq.model import Stationary, franchise, floor_cap, critical_cap
from gateq import fast
for phi in [0.03, 0.06, 0.10]:
    for Vt in [1.02, 1.05]:
        pi = brentq(lambda p: franchise(Stationary(pi=p, phi=phi)) - Vt, 1e-4, 0.05)
        e = Stationary(pi=pi, phi=phi); row = []
        for k in [0.05, 0.075, 0.1, 0.15, 0.2]:
            if k <= phi + 1e-9: row.append((k, "n/a")); continue
            res = None
            for d in np.round(np.arange(0.05, 1.001, 0.05), 2):
                ex, L, ok, B = fast.run_exists(pi, 0.03, 0.08, 0.015, -np.log(1 - phi), k, d, 1.0, 500)
                if ex: res = (k, d, L, round(B)); break
            row.append(res or (k, None))
        print("phi %.2f Vn %.2f pi %.4f k1 %.4f mbar %.4f" % (phi, Vt, pi, floor_cap(e), critical_cap(e)), row, flush=True)
