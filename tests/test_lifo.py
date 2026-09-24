import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq import lifo, design
from gateq.fast import params_window, franchise_disc
PHI = -np.log(0.97)
def solve(order, k, d, T=300):
    w = params_window(0.0032, 0.03, 0.08, 0.015, PHI, k, 1.0); Vn = franchise_disc(w["pi"], 0.03, 0.08, w["mu"], w["phi"])
    return lifo.solve(order, w["pi"], 0.03, 0.08, w["mu"], w["phi"], w["kappa"], d, Vn, np.ones(T), 2.0, 4000)

def test_mixed_solver_reproduces_pure_fifo():
    # pure-strategy FIFO-C threshold is 0.265 at kappa = 5% (design.py)
    s, q, r = solve(-1, 0.05, 0.25); assert r < 1e-6 and s.sum() < 1e-6
    s, q, r = solve(-1, 0.05, 0.30); assert r < 1e-6 and s.sum() > 1e-6

def test_lifo_c_admits_runs_and_no_mass_entry_equilibrium():
    s, q, r = solve(1, 0.10, 0.5); assert r < 1e-6 and s.sum() > 1e-6
    # pure all-enter-at-once is not an equilibrium (best response iteration cycles)
    w = params_window(0.0032, 0.03, 0.08, 0.015, PHI, 0.10, 1.0)
    ten, q, ok = design._eq(4, w["pi"], 0.03, 0.08, w["mu"], w["phi"], w["kappa"], 0.9, 0.0, 0.0, np.inf, 300,
                            franchise_disc(w["pi"], 0.03, 0.08, w["mu"], w["phi"]), 200)
    assert ok == 0

def test_no_run_equilibrium_exists_under_lifo():
    w = params_window(0.0032, 0.03, 0.08, 0.015, PHI, 0.10, 1.0); Vn = franchise_disc(w["pi"], 0.03, 0.08, w["mu"], w["phi"])
    s, q, r = lifo.solve(1, w["pi"], 0.03, 0.08, w["mu"], w["phi"], w["kappa"], 0.9, Vn, np.zeros(300), 2.0, 50)
    assert r < 1e-9 and s.sum() == 0
