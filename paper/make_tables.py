"""Generates LaTeX tables/macros for the paper from results (all numbers recomputed)."""
import sys, os, json, warnings; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, pandas as pd
warnings.simplefilter("ignore")
from gateq.model import Stationary, floor_cap, critical_cap
from gateq.ct import CT
from gateq import fast
P = os.path.dirname(__file__)
phi = -np.log(0.97)
out = []
# Table 1: speed limit -- required pi (per quarter, %) for a 5% cap to be run-proof (CT floor)
rows = []
for th in (0.0, 0.01, 0.03, 0.05):
    r = []
    for lam in (0.05, 0.08, 0.12):
        Lam = lam / (1 - lam); zeta = (1 + th) * (1 + Lam) - 1
        for mu in (0.005, 0.015):
            r.append(100 * (0.05 * zeta - Lam * mu))
    rows.append((th, r))
with open(f"{P}/tab_speedlimit.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "rr" * 3 + "}\\toprule\n & \\multicolumn{2}{c}{$\\lambda=5\\%$} & \\multicolumn{2}{c}{$\\lambda=8\\%$} & \\multicolumn{2}{c}{$\\lambda=12\\%$}\\\\\n")
    f.write("$\\theta$ & $\\mu=0.5\\%$ & $1.5\\%$ & $0.5\\%$ & $1.5\\%$ & $0.5\\%$ & $1.5\\%$\\\\\\midrule\n")
    for th, r in rows:
        f.write(f"{100*th:.0f}\\% & " + " & ".join(f"{v:.2f}" for v in r) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# Table 2: convergence of delta* (PR-R)
conv = pd.read_csv(f"{P}/../results/dstar_convergence.csv")
with open(f"{P}/tab_convergence.tex", "w") as f:
    f.write("\\begin{tabular}{rr rrr r}\\toprule\n$\\pi$ & $\\kappa$ & $\\Delta=1$ & $\\Delta=1/3$ & $\\Delta=1/13$ & continuous time\\\\\\midrule\n")
    for pi in (0.0032, 0.004):
        c = CT(pi, phi=phi)
        for k in (0.05, 0.075, 0.1, 0.15, 0.2, 0.3):
            v = [conv[np.isclose(conv.pi, pi) & np.isclose(conv.kappa, k) & (np.isclose(conv.Delta, D))].dstar.values[0] for D in (1, 1/3, 1/13)]
            f.write(f"{100*pi:.2f}\\% & {100*k:.1f}\\% & " + " & ".join(f"{x:.3f}" for x in v) + f" & {c.delta_star(k):.3f}\\\\\n")
        if pi == 0.0032: f.write("\\midrule\n")
    f.write("\\bottomrule\\end{tabular}\n")
# Table 3: design regimes, quarterly and monthly windows
d1 = json.load(open(f"{P}/../results/design_D1.000.json")); d3 = json.load(open(f"{P}/../results/design_D0.333.json"))
KS = d1["kappas"]; sel = [1, 3, 4, 6]
names = [("PR-R", "Pro-rata, requests lapse"), ("PR-C", "Pro-rata, carried forward"), ("FIFO-C", "FIFO, carried forward"),
         ("PR-R+H50", "Pro-rata + priority for 50\\% of shocks"), ("PR-R+H100", "Pro-rata + priority for all shocks")]
with open(f"{P}/tab_design.tex", "w") as f:
    f.write("\\begin{tabular}{l " + "r" * len(sel) * 2 + "}\\toprule\n & \\multicolumn{%d}{c}{quarterly windows} & \\multicolumn{%d}{c}{monthly windows}\\\\\n" % (len(sel), len(sel)))
    f.write("Queue rule & " + " & ".join(f"{100*KS[i]:.1f}\\%" for i in sel) * 1 + " & " + " & ".join(f"{100*KS[i]:.1f}\\%" for i in sel) + "\\\\\\midrule\n")
    for pi in (0.0032, 0.004):
        f.write(f"\\multicolumn{{{1+2*len(sel)}}}{{l}}{{\\emph{{$\\pi={100*pi:.2f}\\%$ per quarter}}}}\\\\\n")
        for key, lab in names:
            a = d1["res"][f"{pi}|{key}"]; b = d3["res"][f"{pi}|{key}"]
            fmt = lambda x: "none" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.2f}"
            f.write(lab + " & " + " & ".join(fmt(a[i]) for i in sel) + " & " + " & ".join(fmt(b[i]) for i in sel) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# Table 4: 2026 episodes
df = pd.read_csv(f"{P}/../empirics/tender_panel.csv")
d = df[(df.expiry >= "2025-10-01") & (df.R > df.cap * 1.001)].sort_values(["fund", "expiry"])
with open(f"{P}/tab_episodes.tex", "w") as f:
    f.write("\\begin{tabular}{llrrrr}\\toprule\nFund & Offer expiry & Tendered & Offer & Filled & Unfilled backlog\\\\\n & & (\\% shares) & (\\% shares) & (\\% tendered) & (\\% shares)\\\\\\midrule\n")
    for _, r in d.iterrows():
        x = "n/a" if pd.isna(r.x) else f"{100*r.x:.1f}"
        b = "--" if (pd.isna(r.x) or r.x >= 0.999) else f"{100*(r.R-r.x*r.R)/(1-r.x*r.R):.1f}"
        f.write(f"{r.fund.replace('_', ' ')} & {r.expiry} & {100*r.R:.2f} & {100*r.cap:.2f} & {x} & {b}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# macros
s = json.load(open(f"{P}/../empirics/emp_summary.json"))
e = {r["k"]: r for r in s["es"]}
by = {int(r["exp"]): r for r in s["byyear"]}
mac = {
 "EmpObs": s["obs"], "EmpFunds": s["funds"], "EmpQmin": s["qmin"], "EmpQmax": s["qmax"],
 "EmpPone": f"{s['p1']:.2f}", "EmpPzero": f"{s['p0']:.2f}", "EmpAR": f"{s['ar']:.2f}",
 "EmpOver": f"{100*by[2026]['share_over_cap']:.0f}", "EmpPror": f"{100*by[2026]['prorated']:.0f}",
 "EmpOverPre": f"{100*max(by[y]['share_over_cap'] for y in by if y<2026):.0f}",
 "EsMfour": f"{e[-4]['mean_rc']:.2f}", "EsMtwo": f"{e[-2]['mean_rc']:.2f}", "EsMone": f"{e[-1]['mean_rc']:.2f}",
 "EsZero": f"{e[0]['mean_rc']:.2f}", "EsOne": f"{e[1]['mean_rc']:.2f}", "EsXzero": f"{100*e[0]['x']:.0f}", "EsXone": f"{100*e[1]['x']:.0f}",
 "EsN": e[0]["n"],
}
with open(f"{P}/macros.tex", "w") as f:
    for k, v in mac.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(mac)

# ---------------- Part IV tables ----------------
tip = np.load(f"{P}/../results/tipping.npy", allow_pickle=True).item()
VNS = (1.01, 1.02, 1.03, 1.05, 1.08)
with open(f"{P}/tab_tipping.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "r" * len(VNS) + "}\\toprule\n$\\kappa/\\kappa_1$ & " + " & ".join(f"$V_n={v:.2f}$" for v in VNS) + "\\\\\\midrule\n")
    for m, r in tip.items():
        f.write(f"{m:.1f} & " + " & ".join(f"{100*x:.1f}" for x in r) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
lev = np.load(f"{P}/../results/leverage.npy")
with open(f"{P}/tab_leverage.tex", "w") as f:
    f.write("\\begin{tabular}{rrrrrrr}\\toprule\nMax debt/equity & Debt cost (\\%/q) & $V_n$ & Floor, CT (\\%) & Floor, quarterly (\\%) & $\\delta^*$ at 5\\% & $\\delta^*$ at 7.5\\%\\\\\\midrule\n")
    for lm, cd, vn, fct, fl, d5, d75 in lev:
        g = lambda x: "none" if np.isnan(x) else f"{x:.2f}"
        f.write(f"{lm:.2f} & {100*cd:.2f} & {vn:.3f} & {100*fct:.2f} & {100*fl:.2f} & {g(d5)} & {g(d75)}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
ww = json.load(open(f"{P}/../results/wave_welfare.json"))
KSW = [0.035, 0.05, 0.075, 0.10, 0.15]
with open(f"{P}/tab_wave.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "r" * len(KSW) + "}\\toprule\nRule \\,/\\, cap & " + " & ".join(f"{100*k:.1f}\\%" for k in KSW) + "\\\\\\midrule\n")
    for dl in ("0.15", "0.4"):
        f.write(f"\\multicolumn{{{1+len(KSW)}}}{{l}}{{\\emph{{attentive share $\\delta={dl}$: run? / fire-sale loss (\\% equity) / waiting (equity-quarters)}}}}\\\\\n")
        for name in ("PR-R", "PR-C", "Hardship priority", "PR-R + fee f†"):
            rows = {round(x["kappa"], 4): x for x in ww[f"{dl}|{name}"]}
            lab = name.replace("f†", "$f^\\dagger$")
            cells = []
            for k in KSW:
                x = rows[round(k, 4)]
                cells.append(("\\textbf{run}" if x["run"] else "no") + f" / {100*x['fire']:.2f} / {x['wait']:.2f}")
            f.write(lab + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
mu = pd.read_csv(f"{P}/../empirics/xbrl_mu.csv")
mac2 = {"MuFY": len(mu), "MuFunds": mu.fund.nunique(),
        "MuMedTwo": f"{100*mu[mu.year==2022].mu_q.median():.1f}", "MuMedFive": f"{100*mu[mu.year>=2024].mu_q.median():.1f}",
        "MuQone": f"{100*mu.mu_q.quantile(.25):.1f}", "MuQthree": f"{100*mu.mu_q.quantile(.75):.1f}"}
with open(f"{P}/macros.tex", "a") as f:
    for k, v in mac2.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(mac2)
bc = pd.read_csv(f"{P}/../empirics/by_cat_year.csv")
with open(f"{P}/tab_bycat.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrrr}\\toprule\n & \\multicolumn{4}{c}{Private credit / BDC} & \\multicolumn{4}{c}{Private equity, real estate, multi-asset}\\\\\n"
            "Year & $N$ & Median req. & Oversubscr. & Prorated & $N$ & Median req. & Oversubscr. & Prorated\\\\\\midrule\n")
    for y in sorted(bc.y.unique()):
        cells = []
        for c in ("credit", "pe_re"):
            r = bc[(bc.cat == c) & (bc.y == y)]
            cells += (["--"] * 4 if r.empty else [f"{int(r.n.iloc[0])}", f"{100*r.medR.iloc[0]:.1f}\\%", f"{100*r.over.iloc[0]:.0f}\\%", f"{100*r.pror.iloc[0]:.0f}\\%"])
        f.write(f"{y} & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
allp = pd.read_csv(f"{P}/../empirics/tender_panel_all.csv")
with open(f"{P}/macros.tex", "a") as f:
    f.write(f"\\newcommand{{\\EmpObsAll}}{{{len(allp)}}}\n\\newcommand{{\\EmpFundsAll}}{{{allp.fund.nunique()}}}\n")
