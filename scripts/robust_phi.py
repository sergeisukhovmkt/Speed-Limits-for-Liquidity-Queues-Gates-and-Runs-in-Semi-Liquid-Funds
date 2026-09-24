"""Robustness of the tight-gate trap to the shock hazard phi, holding franchise V_n fixed.
Prints, per cap kappa: smallest attentive share delta* admitting a run, and run length (windows)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from scipy.optimize import brentq
from gateq.model import *
for phi in [0.03, 0.06, 0.10]:
    for Vt in [1.02, 1.05]:
        pi = brentq(lambda p: franchise(Stationary(pi=p, phi=phi)) - Vt, 1e-4, 0.05)
        e = Stationary(pi=pi, phi=phi)
        row = []
        for k in [0.05, 0.075, 0.1, 0.15, 0.2]:
            if k <= phi + 1e-9: row.append((k, "n/a")); continue
            ds = L = None
            for d in np.round(np.arange(0.05, 1.001, 0.05), 2):
                ex, ten, _ = run_exists(Fund(pi=pi, phi=phi, kappa=k, delta=d, T=500))
                if ex: ds, L = d, int(ten.sum()); break
            row.append((k, ds, L))
        print("phi %.2f Vn %.2f pi %.4f k1 %.3f mbar %.3f" % (phi, Vt, pi, floor_cap(e), critical_cap(e)), row)
