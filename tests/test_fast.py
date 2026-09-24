import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq.model import Fund, run_exists as run_slow, simulate
from gateq import fast

def test_fast_matches_reference():
    for pi in (0.0032, 0.004):
        for k in (0.04, 0.05, 0.08, 0.2):
            for d in (0.3, 0.6, 0.9):
                s = run_slow(Fund(pi=pi, kappa=k, delta=d, T=500))
                f = fast.run_exists(pi, 0.03, 0.08, 0.015, -np.log(1 - 0.03), k, d, 1.0, 500)
                assert s[0] == f[0] and int(s[1].sum()) == f[1]

def test_fast_path_matches_reference():
    f = Fund(pi=0.004, kappa=0.1, delta=0.7, T=200)
    ten = np.r_[np.ones(20, int), np.zeros(180, int)]
    p = simulate(f, ten)
    P, x, q, PT, VT = fast._sim(0.004, 0.03, 0.08, 0.015, 0.03, 0.1, 0.7, 0.0, np.inf, ten.astype(np.int64), 1.0)
    assert np.allclose(P, p["P"], rtol=1e-12) and np.allclose(x, p["x"], rtol=1e-12)
