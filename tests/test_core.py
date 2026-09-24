import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq.model import *

def test_floor_is_root():
    for pi in (0.002, 0.004, 0.006):
        e = Stationary(pi=pi); k1 = floor_cap(e)
        assert abs(float(rho(k1, 1 + e.theta, e)) - 1) < 1e-12

def test_no_run_below_floor():
    e = Stationary(pi=0.004); k1 = floor_cap(e)
    for k in (e.phi + 0.002, 0.5 * (e.phi + k1), k1 - 1e-4):
        for d in (0.2, 0.6, 0.99):
            assert not run_exists(Fund(pi=e.pi, kappa=k, delta=d, T=400))[0]

def test_run_above_ceiling():
    e = Stationary(pi=0.004); mb = critical_cap(e)
    assert run_exists(Fund(pi=e.pi, kappa=mb + 0.05, delta=0.6, T=400))[0]

def test_swing_limit():
    e = Stationary()
    assert abs(float(robust_fee(1.0, e)) - (1 - (1 - e.lam * (1 - e.mu)) / (1 + e.theta))) < 1e-12

def test_robust_fee_sufficient():
    e = Stationary(pi=0.004); k1 = floor_cap(e)
    for k in (0.06, 0.1, 0.3):
        fd = float(robust_fee(k, e))
        for d in (0.5, 0.9, 0.999):
            assert not run_exists(Fund(pi=e.pi, kappa=k, delta=d, fee=fd + 1e-4, fee_trigger=k1, T=400))[0]

def test_simulation_matches_rho():
    e = Stationary(pi=0.004)
    f = Fund(pi=e.pi, kappa=0.1, delta=0.9, T=50)
    p = simulate(f, np.ones(f.T, int))
    for t in range(5):
        assert abs(p["a"][t + 1] / p["a"][t] - float(rho(p["q"][t], 1 + e.theta, e))) < 1e-10
