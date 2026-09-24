"""Phase diagram with the corrected fast solver (Delta = 1) + CT boundary delta*(kappa)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, warnings
from gateq import fast
from gateq.ct import CT
from gateq.model import Stationary, floor_cap, critical_cap
KAPPAS = np.round(np.concatenate([np.arange(0.032, 0.1, 0.004), np.arange(0.1, 0.5, 0.02)]), 4)
DELTAS = np.round(np.arange(0.05, 1.0001, 0.05), 3)
phi = -np.log(0.97)
for pi in (0.0032, 0.004):
    R = np.array([[int(fast.run_exists(pi, 0.03, 0.08, 0.015, phi, k, d, 1.0, 500)[0]) for k in KAPPAS] for d in DELTAS])
    e = Stationary(pi=pi); c = CT(pi, phi=phi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dct = np.array([c.delta_star(k) if k > c.kappa1 else np.nan for k in KAPPAS])
    np.savez(f"results/phase_v2_pi{pi}.npz", R=R, kappas=KAPPAS, deltas=DELTAS, k1=floor_cap(e), mbar=critical_cap(e), dstar_ct=dct)
    print(pi, "k1=%.4f mbar=%.4f runs at k<=k1: %d" % (floor_cap(e), critical_cap(e), R[:, KAPPAS <= floor_cap(e)].sum()))
    # delta*(kappa) from grid
    ds = [DELTAS[R[:, j] == 1].min() if R[:, j].any() else np.nan for j in range(len(KAPPAS))]
    for k, d, dc in zip(KAPPAS, ds, dct):
        print("  k=%.3f  delta*_disc=%s  delta*_ct=%.3f" % (k, d, dc))
