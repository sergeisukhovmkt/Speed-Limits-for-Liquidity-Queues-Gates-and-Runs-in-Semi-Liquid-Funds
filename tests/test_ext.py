import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq.ext import Econ
from gateq import design
PHI = -np.log(0.97)

def test_ext_reduces_to_design_without_leverage():
    e = Econ(pi=0.004, phi=PHI, horizon=500)
    for reg, om in ((0, 0.0), (1, 0.0), (3, 0.5)):
        for k in (0.05, 0.1):
            for d in (0.5, 0.9):
                a = e.solve(k, d, reg, om); b = design.run_exists(reg, 0.004, 0.03, 0.08, 0.015, PHI, k, d, 1.0, 500, omega=om)
                assert a["run"] == b[0] and int(a["tender"].sum()) == b[1]
