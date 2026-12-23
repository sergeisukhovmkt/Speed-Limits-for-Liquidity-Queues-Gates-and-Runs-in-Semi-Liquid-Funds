# Speed Limits for Liquidity: Queues, Gates, and Runs in Semi-Liquid Funds

Replication code for Sukhov, S. (2026). *Speed Limits for Liquidity: Queues, Gates, and Runs in Semi-Liquid Funds.* Working paper. SSRN: [10.2139/ssrn.7518480](https://doi.org/10.2139/ssrn.7518480).

Semi-liquid funds (non-traded BDCs, interval and tender-offer funds) repurchase shares each quarter at net asset value up to a cap and ration excess requests pro rata. The package `gateq` implements the paper's equilibrium model of this mechanism: closed-form thresholds for the redemption cap and the exit fee, a dynamic simulator, and a best-response equilibrium solver.

## Contents

```
gateq/model.py            stationary closed forms (rho, V_n, floor_cap, critical_cap, robust_fee)
                          + dynamic simulator and best-response equilibrium solver
scripts/phase_diagram.py  (kappa, delta) phase maps  -> results/phase_pi*.npz
scripts/minfee.py         minimal fee from the solver, delta -> 1 -> results/minfee_delta1.csv
scripts/figures.py        figs/fig1..fig4
tests/test_core.py        6 checks (pytest)
NOTE_part1.md             working note: model, results, verification, open items
```

## Reproducing the results

```bash
python scripts/phase_diagram.py
python scripts/minfee.py
python scripts/figures.py
pytest -q
```

## License

MIT
