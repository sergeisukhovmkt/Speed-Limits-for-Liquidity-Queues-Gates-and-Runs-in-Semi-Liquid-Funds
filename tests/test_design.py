import sys, os, warnings; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from scipy.optimize import brentq
from gateq import design, fast
from gateq.ct import CT, delta_star_fast
from gateq.model import Stationary, rho, franchise
warnings.simplefilter("ignore")
PHI = -np.log(0.97)

def test_regime0_equals_fast():
    for k in (0.05, 0.1, 0.2):
        for d in (0.4, 0.8):
            a = design.run_exists(0, 0.004, 0.03, 0.08, 0.015, PHI, k, d); b = fast.run_exists(0.004, 0.03, 0.08, 0.015, PHI, k, d)
            assert a[:2] == b[:2]

def test_full_hardship_priority_kills_backlog_channel():
    # below the lump region (kappa < mbar) no run for any delta
    for pi in (0.0032, 0.004):
        for k in (0.05, 0.1, 0.15):
            assert not design.run_exists(3, pi, 0.03, 0.08, 0.015, PHI, k, 0.999, 1/3, 500, omega=1.0)[0]

def test_design_ranking_ct_scale_free():
    rng = np.random.default_rng(0)
    for _ in range(6):
        phq = rng.uniform(0.02, 0.12); phi = -np.log(1 - phq); Vt = rng.uniform(1.01, 1.08)
        pi = brentq(lambda p: CT(p, phi=phi).Vn - Vt, 1e-6, 0.3); c = CT(pi, phi=phi)
        k = c.kappa1 * rng.uniform(1.1, 3.0)
        a = c.delta_star(k); b = delta_star_fast(c, k, "PR-C"); f = delta_star_fast(c, k, "FIFO-C")
        assert f <= b + 2e-3 and b <= a + 2e-3

def test_time_rescaling_invariance():
    vals = []
    for phq in (0.02, 0.06, 0.12):
        phi = -np.log(1 - phq); pi = brentq(lambda p: CT(p, phi=phi).Vn - 1.03, 1e-6, 0.3); c = CT(pi, phi=phi)
        vals.append(c.delta_star(1.5 * c.kappa1))
    assert max(vals) - min(vals) < 1e-4

def test_one_window_run_benchmark():
    # uncapped fund (kappa = 1): run iff rho(q0) V_n <= rho_n, q0 = phi + delta (1 - phi)
    e = Stationary(pi=0.004); rn = float(rho(e.phi, 1 + e.theta, e)); Vn = franchise(e)
    for d in np.linspace(0.05, 0.95, 10):
        q0 = e.phi + d * (1 - e.phi)
        theory = float(rho(q0, 1 + e.theta, e)) * Vn <= rn
        sim = fast.run_exists(0.004, 0.03, 0.08, 0.015, PHI, 1.0, d, 1.0, 300)[0]
        assert theory == sim
