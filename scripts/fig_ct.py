"""Fig 5: delta*(kappa) -- continuous-time closed form vs discrete solver at window length Delta."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, warnings, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gateq.ct import CT
from gateq import fast
warnings.simplefilter("ignore")
phi = -np.log(0.97)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
rows = []
for ax, pi in zip(axs, (0.0032, 0.004)):
    c = CT(pi, phi=phi)
    kk = np.linspace(c.kappa1 + 1e-4, 0.4, 120)
    ax.plot(kk * 100, [c.delta_star(k) for k in kk], "k-", lw=2, label="continuous time (closed form)")
    ks = np.array([0.045, 0.05, 0.06, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4])
    for D, m in ((1.0, "o"), (1/3, "s"), (1/13, "^")):
        ds = [fast.delta_star(pi, 0.03, 0.08, 0.015, phi, k, D, 600, tol=0.004) for k in ks]
        ax.plot(ks * 100, ds, m, ms=5, label=f"discrete, window = {D:.3g} q")
        rows += [(pi, D, k, d) for k, d in zip(ks, ds)]
    ax.axvline(c.kappa1 * 100, ls=":", c="gray")
    ax.set_title(f"π = {pi*100:.2f}%/q   κ₁(ct) = {c.kappa1*100:.2f}%")
    ax.set_xlabel("cap κ, % of shares per quarter"); ax.set_ylim(0, 1.02)
axs[0].set_ylabel("δ*: min attentive share with a run"); axs[0].legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig("figs/fig5_ct_vs_discrete.png", dpi=150)
np.savetxt("results/dstar_convergence.csv", np.array(rows), delimiter=",", header="pi,Delta,kappa,dstar", comments="")
print("ok")
