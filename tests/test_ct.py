import sys, os, warnings; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from scipy.optimize import brentq
from gateq.ct import CT
from gateq import fast
warnings.simplefilter("ignore")
PHI = -np.log(0.97)

def test_floor_and_franchise():
    for pi in (0.0032, 0.004, 0.01):
        c = CT(pi, phi=PHI)
        assert abs(c.g(c.kappa1)) < 1e-14
        assert (c.Vn >= 1) == (c.phi <= c.kappa1)

def test_W_single_crossing():
    c = CT(0.004, phi=PHI)
    for k in (0.05, 0.1, 0.3):
        xs = c.xstar(k); assert 0 < xs < 1
        assert abs(c.W(xs, k) - 1) < 1e-8
        xx = np.linspace(0.02, 0.999, 60); W = np.array([c.W(x, k) for x in xx])
        assert np.all((W - 1)[xx < xs] < 0) and np.all((W - 1)[xx > xs] > 0)

def test_discrete_converges_to_ct():
    c = CT(0.004, phi=PHI)
    for k in (0.05, 0.1):
        d_ct = c.delta_star(k)
        d_disc = fast.delta_star(0.004, 0.03, 0.08, 0.015, PHI, k, 1/13, 600, tol=0.002)
        assert abs(d_disc - d_ct) < 0.01

def test_run_timing_matches_discrete_greatest_eq():
    c = CT(0.004, phi=PHI)
    tau, T = c.run_profile(0.95, 0.075)[-1]          # long root
    ex, L, ok, B = fast.run_exists(0.004, 0.03, 0.08, 0.015, PHI, 0.075, 0.95, 1/13, 600)
    assert ex and abs(L / 13 - tau) < 0.5 and abs(B - T) < 0.5

def test_phi10_anomaly_removed():
    phi = 0.10
    from gateq.model import Stationary, franchise, Fund, run_exists
    pi = brentq(lambda p: franchise(Stationary(pi=p, phi=phi)) - 1.05, 1e-4, 0.05)
    for T in (500, 700):
        assert not run_exists(Fund(pi=pi, phi=phi, kappa=0.15, delta=0.05, T=T))[0]
