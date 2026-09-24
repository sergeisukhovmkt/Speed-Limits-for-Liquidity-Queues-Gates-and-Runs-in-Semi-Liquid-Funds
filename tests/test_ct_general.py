import sys, os, warnings; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq.ct import CT, backlog_envelope, delta_star_backlog
warnings.simplefilter("ignore")
PHI = -np.log(0.97)

def test_envelope_equals_closed_form_single_interval():
    c = CT(0.004, phi=PHI)
    for k in (0.05, 0.1):
        for d in (0.5, 0.9):
            I, s = backlog_envelope(c, k, 1 - d, 0.0)
            ref = np.array([c.backlog(i, d, k) for i in I[5:-5]])
            assert np.max(np.abs(s[5:-5] - ref)) < 2e-4

def test_envelope_monotone_in_delta():
    c = CT(0.0032, phi=PHI)
    for k in (0.05, 0.15):
        m = [backlog_envelope(c, k, 1 - d, 0.0)[1].max() for d in np.linspace(0.1, 0.95, 12)]
        assert np.all(np.diff(m) > 0)

def test_tipping_threshold():
    c = CT(0.004, phi=PHI); k = 0.075; xs = c.xstar(k)
    assert delta_star_backlog(c, k, 1 - xs + 1e-3) == 0.0
    d0 = c.delta_star(k); d1 = delta_star_backlog(c, k, 0.5 * (1 - xs))
    assert abs(delta_star_backlog(c, k, 0.0) - d0) < 2e-3 and d1 < d0
