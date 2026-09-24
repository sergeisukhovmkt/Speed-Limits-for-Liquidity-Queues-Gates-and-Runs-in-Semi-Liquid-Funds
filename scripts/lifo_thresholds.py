"""delta* under LIFO-C (mixed entry) and FIFO-C (cross-check), quarterly windows."""
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq import lifo
from gateq.fast import params_window, franchise_disc
phi = -np.log(0.97); T = 300
def run(order, pi, k, d):
    w = params_window(pi, 0.03, 0.08, 0.015, phi, k, 1.0); Vn = franchise_disc(w["pi"], 0.03, 0.08, w["mu"], w["phi"])
    for eta, it in ((2.0, 4000), (0.5, 12000)):
        sig, q, res = lifo.solve(order, w["pi"], 0.03, 0.08, w["mu"], w["phi"], w["kappa"], d, Vn, np.ones(T), eta, it)
        if res < 1e-6:
            return sig.sum() > 1e-6, res
    return sig.sum() > 1e-6, res     # unconverged: report with residual
out = {}
for pi in (0.0032, 0.004):
    for order, name in ((1, "LIFO-C"), (-1, "FIFO-C")):
        row = []
        for k in (0.05, 0.075, 0.1, 0.15, 0.2):
            lo, hi, maxres = 0.0, 0.999, 0.0
            r, res = run(order, pi, k, hi)
            if not r:
                row.append((k, None, res)); continue
            while hi - lo > 0.01:
                m = 0.5 * (lo + hi); r, res = run(order, pi, k, m); maxres = max(maxres, res)
                if r: hi = m
                else: lo = m
            row.append((k, hi, maxres))
            print(pi, name, k, round(hi, 3), "maxres %.1e" % maxres, flush=True)
        out[f"{pi}|{name}"] = row
json.dump(out, open("results/lifo_thresholds.json", "w"), default=float)
print("DONE")
