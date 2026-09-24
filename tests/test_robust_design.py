import sys, os, warnings, json; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq.ct import CT, CTw
warnings.simplefilter("ignore")
PHI = -np.log(0.97)

def test_omega_zero_reduces():
    assert abs(CTw(0.0032, omega=0.0, phi=PHI).delta_star_w(0.05) - CT(0.0032, phi=PHI).delta_star(0.05)) < 1e-3

def test_ct_omega_matches_discrete_monthly():
    d3 = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'results', 'design_D0.333.json')))
    c = CTw(0.0032, omega=0.5, phi=PHI)
    for i, k in enumerate(d3["kappas"][:5]):
        assert abs(c.delta_star_w(k) - d3["res"]["0.0032|PR-R+H50"][i]) < 0.02

def test_envelope_decreasing_in_omega():
    for d in (0.4, 0.8):
        m = [CTw(0.004, omega=o, phi=PHI).envelope(0.075, 1 - d)[1].max() for o in (0, 0.3, 0.6, 0.9)]
        assert np.all(np.diff(m) < 0)

def test_runs_exist_near_delta_one_for_any_omega_below_one():
    # Theorem 5 necessity: sup of attainable backlog -> 1 as delta -> 1
    for o in (0.5, 0.9, 0.99):
        c = CTw(0.0032, omega=o, phi=PHI)
        smax = c.envelope(0.15, 1e-7, n=20000)[1].max()
        assert smax > 1 - c.xstar(0.15)

def test_minimal_robust_fee_is_floor_fee():
    c = CT(0.004, phi=PHI); k = 0.08
    Lam = c.Lam; fd = 1 - (k + c.pi + Lam * c.mu) / ((1 + Lam) * (1 + c.theta) * k)
    assert abs(CT(0.004, phi=PHI, fee=fd).kappa1 - k) < 1e-12
    assert CT(0.004, phi=PHI, fee=fd - 1e-3).kappa1 < k < CT(0.004, phi=PHI, fee=fd + 1e-3).kappa1
