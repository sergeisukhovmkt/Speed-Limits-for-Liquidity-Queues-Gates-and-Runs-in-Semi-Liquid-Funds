"""Policy map (CT): delta*(cap multiple m = kappa/kappa1, franchise V_n) for three queue rules.
By time-rescaling invariance the map does not depend on phi (verified in tests)."""
import sys, os, warnings; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq
from gateq.ct import CT, delta_star_fast
warnings.simplefilter("ignore")
phi = -np.log(0.97)
M = np.array([1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0])
VN = [1.01, 1.02, 1.03, 1.05, 1.08]
res = {}
for Vt in VN:
    pi = brentq(lambda p: CT(p, phi=phi).Vn - Vt, 1e-6, 0.2); c = CT(pi, phi=phi)
    res[Vt] = dict(pi=pi, k1=c.kappa1,
                   PRR=[c.delta_star(m * c.kappa1) for m in M],
                   PRC=[delta_star_fast(c, m * c.kappa1, "PR-C") for m in M],
                   FIFO=[delta_star_fast(c, m * c.kappa1, "FIFO-C") for m in M])
    print("Vn %.2f pi %.4f k1 %.4f" % (Vt, pi, c.kappa1))
    for key in ("PRR", "PRC", "FIFO"):
        print("  %-5s" % key, " ".join("%.3f" % d for d in res[Vt][key]))
fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, key, title in zip(axs, ("PRR", "PRC", "FIFO"),
                          ("pro-rata, requests lapse (rescission)", "pro-rata, carried forward (irrevocable)", "FIFO, irrevocable")):
    for Vt in VN:
        ax.plot(M, res[Vt][key], "o-", ms=3, label=f"$V_n$ = {Vt:.2f}")
    ax.set_xscale("log"); ax.set_title(title, fontsize=10); ax.set_xlabel(r"cap / floor, $\kappa/\kappa_1$")
    ax.set_xticks([1, 1.5, 2, 3, 4, 6]); ax.set_xticklabels(["1", "1.5", "2", "3", "4", "6"]); ax.set_ylim(0, 1.02)
axs[0].set_ylabel(r"$\delta^*$: attentive share needed for a run"); axs[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/fig6_policy_map.png", dpi=150)
np.save("results/policy_map.npy", dict(M=M, res=res), allow_pickle=True)
