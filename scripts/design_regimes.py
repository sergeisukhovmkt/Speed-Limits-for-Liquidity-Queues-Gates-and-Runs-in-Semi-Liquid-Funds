"""delta*(kappa) under queue-design regimes (Part III)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, json
from gateq import design
phi = -np.log(0.97)
KS = [0.045, 0.05, 0.06, 0.075, 0.1, 0.15, 0.2, 0.3]
REG = {"PR-R": (0, 0.0), "PR-C": (1, 0.0), "FIFO-C": (2, 0.0),
       "PR-R+H50": (3, 0.5), "PR-R+H100": (3, 1.0)}
out = {}
D = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
for pi in (0.0032, 0.004):
    for name, (reg, om) in REG.items():
        ds = [design.delta_star(reg, pi, 0.03, 0.08, 0.015, phi, k, D, 500, omega=om, tol=0.01) for k in KS]
        out[f"{pi}|{name}"] = ds
        print(pi, name.ljust(10), " ".join("%5.2f" % d for d in ds), flush=True)
json.dump(dict(kappas=KS, Delta=D, res=out), open(f"results/design_D{D:.3f}.json", "w"))
