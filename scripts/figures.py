import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gateq.model import *

plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

# F1 phase diagrams
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, pi in zip(axs, (0.0032, 0.004)):
    z = np.load(f"results/phase_pi{pi}.npz"); R, K, D = z["R"], z["kappas"], z["deltas"]
    ax.pcolormesh(K, D, R, shading="nearest", cmap="Greys", vmin=0, vmax=1.6)
    ax.axvline(z["k1"], color="C0", lw=1.5, label=r"$\kappa_1$ (floor)")
    ax.axvline(z["mbar"], color="C3", lw=1.5, ls="--", label=r"$\bar m$ (ceiling)")
    ax.axvline(0.05, color="C2", lw=1, ls=":", label="5% industry cap")
    ax.set_xscale("log"); ax.set_xlabel(r"cap $\kappa$ (fraction of shares per window)")
    ax.set_title(r"$\pi$ = %.2f%% per window" % (100 * pi))
axs[0].set_ylabel(r"attentive share $\delta$"); axs[0].legend(loc="lower right", fontsize=7)
fig.suptitle("Strategic-run equilibria (dark = run exists)", fontsize=10)
fig.tight_layout(); fig.savefig("figs/fig1_phase.png")

# F2 robust fee frontier
e = Stationary(pi=0.004); k1 = floor_cap(e)
ks = np.linspace(k1, 1.0, 300)
fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.plot(ks, 100 * robust_fee(ks, e), label=r"$f^\dagger(\kappa)$ (closed form)")
ax.plot(ks, 100 * (e.theta + e.lam - (e.pi + e.lam * e.mu) / ks), ":", label="first-order approx.")
pts = np.loadtxt("results/minfee_delta1.csv", delimiter=",", skiprows=1)
ax.plot(pts[:, 0], 100 * pts[:, 1], "o", ms=3, label=r"solver, $\delta\to1$")
ax.axhline(100 * (1 - (1 - e.lam * (1 - e.mu)) / (1 + e.theta)), color="grey", lw=0.8, ls="--",
           label=r"swing level ($\kappa=1$)")
ax.set_ylim(0, 12); ax.set_xscale("log")
ax.set_xlabel(r"cap $\kappa$"); ax.set_ylabel("fee on triggered windows (%)")
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig("figs/fig2_fee_frontier.png")

# F3 calibration map of floor cap
th = np.linspace(0.0, 0.10, 101); la = np.linspace(0.02, 0.20, 91)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, pi in zip(axs, (0.002, 0.004)):
    Z = np.array([[floor_cap(Stationary(pi=pi, theta=t, lam=l)) for t in th] for l in la])
    cs = ax.contourf(100 * th, 100 * la, 100 * Z, levels=[0, 2, 3, 4, 5, 6, 8, 10, 15], cmap="RdYlGn")
    ax.contour(100 * th, 100 * la, 100 * Z, levels=[5], colors="k", linewidths=1.5)
    ax.set_xlabel(r"NAV overstatement $\theta$ (%)"); ax.set_ylabel(r"fire-sale haircut $\lambda$ (%)")
    ax.set_title(r"floor cap $\kappa_1$ (%%), $\pi$=%.1f%%/window" % (100 * pi)); fig.colorbar(cs, ax=ax)
fig.tight_layout(); fig.savefig("figs/fig3_floor_map.png")

# F4 trap path
f = Fund(pi=0.0032, kappa=0.04, delta=0.7, T=300)
ex, ten, p = run_exists(f)
fig, axs = plt.subplots(1, 3, figsize=(10, 3))
tt = np.arange(140)
axs[0].plot(tt, p["P"][:140]); axs[0].set_title("exit price (normalised)")
axs[1].plot(tt, p["x"][:140]); axs[1].set_title("fill ratio $x_t$")
axs[2].plot(tt, p["req"][:140], label="requests / shares"); axs[2].axhline(f.kappa, color="k", lw=.8, ls=":")
axs[2].set_title("requests vs cap")
for a in axs:
    a.axvspan(0, ten.nonzero()[0].max() + 1, color="C1", alpha=.12); a.set_xlabel("window")
fig.suptitle(r"Tight-gate trap: $\kappa$=4%, $\delta$=0.7, $\pi$=0.32%; shaded = strategic tendering", fontsize=9)
fig.tight_layout(); fig.savefig("figs/fig4_trap_path.png")
print("ok")
