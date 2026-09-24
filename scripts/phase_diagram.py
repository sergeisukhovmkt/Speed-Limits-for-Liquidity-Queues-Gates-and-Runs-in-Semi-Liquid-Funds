"""Phase diagram of strategic-run equilibria in (cap kappa, attentive share delta)."""
import sys, os, time; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from gateq.model import Fund, Stationary, run_exists, floor_cap, critical_cap
from multiprocessing import Pool

KAPPAS = np.round(np.concatenate([np.arange(0.032, 0.1, 0.004), np.arange(0.1, 0.5, 0.02)]), 4)
DELTAS = np.round(np.arange(0.05, 1.0001, 0.05), 3)

def cell(args):
    pi, k, d = args
    return int(run_exists(Fund(pi=pi, kappa=k, delta=d, T=500))[0])

if __name__ == "__main__":
    for pi in (0.0032, 0.004):
        t0 = time.time()
        jobs = [(pi, k, d) for d in DELTAS for k in KAPPAS]
        with Pool() as p:
            R = np.array(p.map(cell, jobs)).reshape(len(DELTAS), len(KAPPAS))
        e = Stationary(pi=pi)
        np.savez(f"results/phase_pi{pi}.npz", R=R, kappas=KAPPAS, deltas=DELTAS,
                 k1=floor_cap(e), mbar=critical_cap(e))
        print(pi, "k1=%.4f mbar=%.4f" % (floor_cap(e), critical_cap(e)), "time %.1fs" % (time.time() - t0))
        # Theorem 1 check: no run for kappa <= k1
        print("  runs at kappa<=k1:", int(R[:, KAPPAS <= floor_cap(e)].sum()))
