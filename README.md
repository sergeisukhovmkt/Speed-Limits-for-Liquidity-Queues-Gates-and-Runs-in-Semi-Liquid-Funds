# gateq — run incentives in capped, pro-rata, NAV-priced funds

Working code for paper 7 (Part I). Model, closed-form thresholds and an equilibrium solver.

```
gateq/model.py          stationary closed forms (rho, V_n, floor_cap, critical_cap, robust_fee)
                        + dynamic simulator and best-response equilibrium solver
scripts/phase_diagram.py  (kappa, delta) phase maps  -> results/phase_pi*.npz
scripts/minfee.py         solver minimal fee, delta -> 1 -> results/minfee_delta1.csv
scripts/figures.py        figs/fig1..fig4
tests/test_core.py        6 checks (pytest)
NOTE_part1.md             working note: model, results, verification, open items
```

Reproduce: `python scripts/phase_diagram.py && python scripts/minfee.py && python scripts/figures.py && pytest -q`
