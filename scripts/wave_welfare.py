"""Fundamental wave (hazard 12%/q for 4 quarters) under different caps and queue rules:
tipping (no-run equilibrium destroyed), fire-sale deadweight, waiting of shocked investors."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gateq.ext import Econ
from gateq.model import Stationary, floor_cap, robust_fee
phi = -np.log(0.97); phiH = -np.log(1 - 0.12)
e = Econ(pi=0.0032, phi=phi, horizon=400)
phis = np.full(e.T, e.phw); phis[4:8] = 1 - np.exp(-phiH)
k1 = floor_cap(Stationary(pi=0.0032))
KS = [0.025, 0.035, 0.05, 0.075, 0.10, 0.15, 0.25, 1.0]
RULES = {"PR-R": dict(reg=0), "PR-C": dict(reg=1), "Hardship priority": dict(reg=3, omega=1.0),
         "PR-R + fee f†": dict(reg=0, fee="dagger")}
res = {}
for delta in (0.15, 0.4):
    for name, r in RULES.items():
        rows = []
        for k in KS:
            kw = dict(reg=r["reg"], omega=r.get("omega", 0.0), phis=phis)
            if r.get("fee") == "dagger":
                f = float(robust_fee(k, Stationary(pi=0.0032)))
                kw.update(fee=max(f, 0.0) + 1e-4, fee_trig=k1)
            g = e.solve(k, delta, start=1, **kw); z = e.solve(k, delta, start=0, **kw)
            rows.append(dict(kappa=k, run=g["run"], tip=z["run"], fire=g["fire"], wait=g["wait"],
                             fire0=z["fire"], wait0=z["wait"], strat=int(g["tender"].sum())))
        res[f"{delta}|{name}"] = rows
        print(f"delta={delta} {name:18s}", " ".join(
            f"[{x['kappa']*100:.1f}%: run={int(x['run'])} tip={int(x['tip'])} fire={x['fire']*100:.2f} wait={x['wait']:.2f}]" for x in rows), flush=True)
json.dump(res, open("results/wave_welfare.json", "w"), indent=0, default=float)
# welfare frontier figure (delta = 0.4): greatest equilibrium
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for name, m in zip(RULES, "osD^"):
    rows = res[f"0.4|{name}"]
    ax[0].plot([x["wait"] for x in rows], [100 * x["fire"] for x in rows], m + "-", label=name, ms=5)
    for x in rows:
        if x["run"]:
            ax[0].plot(x["wait"], 100 * x["fire"], m, mfc="none", mec="k", ms=10)
ax[0].set_xlabel("waiting of liquidity-shocked investors (NAV-quarters)"); ax[0].set_ylabel("fire-sale deadweight, % of initial equity")
ax[0].set_title("Wave of shocks (12%/q for 4q), δ = 0.4; circled = run", fontsize=9); ax[0].legend(fontsize=7)
# leverage clock path
el = Econ(pi=0.004, phi=phi, lev_tgt=0.85, lev_max=1.0, cdebt=0.0025, horizon=400)
g = el.solve(0.05, 0.7)
n = 40; t = np.arange(n)
ax2 = ax[1]; ax2.plot(t, g["P"][:n] / g["P"][0], "b-", label="exit price / initial")
ax2.plot(t, g["lev"][:n], "g--", label="debt / equity")
ax2.fill_between(t, 0.6, 1.25, where=g["tender"][:n] == 1, color="r", alpha=0.12, label="strategic requests")
ax2.axhline(1.0, c="gray", ls=":"); ax2.set_ylim(0.6, 1.25); ax2.set_xlabel("quarter")
ax2.set_title("Leverage clock: line 1.0x, cost 0.25%/q, κ = 5%, δ = 0.7", fontsize=9); ax2.legend(fontsize=7)
plt.tight_layout(); plt.savefig("figs/fig9_wave_leverage.png", dpi=150)
i0 = int(np.argmax(g["lev"][:n] >= 0.999)); print("leverage hits limit at q", i0, "strategic windows", int(g["tender"].sum()),
      "price at q0..6", np.round(g["P"][:7] / g["P"][0], 4))
