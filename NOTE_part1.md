# Speed Limits for Liquidity: Run Incentives in Capped, Pro-Rata, NAV-Priced Funds

*Working note, Part I — 23 September 2026. Model, first results, numerical verification. Not a draft for circulation.*

---

## Status

| Item | Status |
|---|---|
| Lemma 1 (pro-rata neutrality / queue value) | proved |
| Theorem 1 (floor cap $\kappa_1$: run-proof for **every** investor base) | proved (stationary economy); verified by solver, 0 violations on 2 × 380 grid cells |
| Proposition 2 (ceiling $\bar m$: runs exist above it) | proof sketch; verified numerically |
| Proposition 3 (corridor and tight-gate trap) | **numerical only**; mechanism identified, no analytic boundary yet |
| Proposition 4 (δ-free sufficient fee $f^\dagger(\kappa)$, nests swing pricing) | proved (sufficiency); tight near $\kappa_1$ only |
| Leverage / repurchases payable, time-varying θ, inflows, welfare | not started |

---

## 1. Question and gap

Semi-liquid funds (non-traded BDCs, interval and tender-offer funds, evergreen private-markets vehicles) offer quarterly repurchases at NAV, capped at a fraction $\kappa$ (typically 5%) of shares, with **pro-rata fills** when requests exceed the cap; unfilled shares simply remain invested and can be re-tendered next quarter. Fang, Goldstein and Zeng (2026) document that this design does not remove run-like dynamics. The theory closest to the question does not model this mechanism:

- Huang and Keister (2025) derive optimal redemption **fees** for MMFs in an Engineer-type three-period model and treat gates as suspension of convertibility.
- Kiss, Rosa García and Voellmy (2025) test fees versus gates in the lab; their gate is also suspension.
- Zeng (2017) generates runs from cash-buffer rebuilding in a daily open-end fund.
- Capponi, Glasserman and Weber (2020) derive swing pricing for daily funds with no quantity limit.

None of these contains a **quantity cap with pro-rata rationing and rollover of unfilled requests**, which is the defining feature of the vehicles now under stress. This note builds that model.

## 2. Model

Discrete windows $t = 0,1,\dots$ (quarters). Values are normalised by the investor's outside-option growth, so exit cash does not grow.

**Fund.** True NAV per share $a_t$; reported NAV $(1+\theta)a_t$ with $\theta\ge 0$ (stale or overstated marks). Illiquid assets earn an excess return $\pi$ per window over the outside option, $G = 1+\pi$. Each window a fraction $\mu$ of assets repays at par (costless liquidity). Any further cash is raised by fire sales at haircut $\lambda$, with $\Lambda = \lambda/(1-\lambda)$.

**Policy.** Cap $\kappa$: at most $\kappa S_t$ shares are filled per window, pro rata across tendered shares; unfilled shares stay invested. Exit price $P_t = (1-f_t)(1+\theta)a_t$, where the fee $f_t$ may be triggered when requests exceed a threshold. Fee revenue stays in the fund.

**Investors.** A continuum. Each holder is hit by a liquidity shock with hazard $\phi$ per window; shocked holders tender every window until filled. A fraction $\delta$ of holders is *attentive*: unshocked attentive holders choose each window whether to tender. The rest never tender unless shocked.

**Law of motion.** If a fraction $q$ of shares is filled at price multiple $p = (1-f)(1+\theta)$,

$$a_{t+1} = \rho(q;p)\,a_t,\qquad \rho(q;p) = \frac{G\,[\,1 - qp - \Lambda(qp-\mu)^+\,]}{1-q}.$$

**Normal-times franchise.** With no strategic tendering, fills equal $\phi$ and $\rho_n = \rho(\phi;1+\theta)$. The value of staying, relative to exiting at NAV now, is

$$V_n = \mathbb E[\rho_n^{\tau}] = \frac{\phi\rho_n}{1-(1-\phi)\rho_n},\qquad \tau\sim\text{Geom}(\phi).$$

We assume $V_n\ge 1$ (staying is worthwhile in normal times; otherwise exit is fundamental, not a run) and $\kappa>\phi$ (the cap does not bind in normal times).

## 3. Results

### Lemma 1 (pro-rata neutrality; queue value)
Let $W_t$ be the value of a share carried unfilled into window $t+1$ under optimal continuation. With fill ratio $x_t\in(0,1]$, tendering is worth $x_tP_t + (1-x_t)W_t$ and not tendering is worth $W_t$. Hence **tendering is optimal iff $P_t \ge W_t$, independently of $x_t$**. Moreover $W_t$ is a convex combination of future exit prices and the terminal holding value, with weights given by future fill ratios and shock probabilities.

*Proof.* Direct from the payoff; $W_t=\phi U_{t+1}+(1-\phi)V_{t+1}$ with $U_t=x_tP_t+(1-x_t)U_{t+1}$ and $V_t=\max\{x_tP_t+(1-x_t)W_t,\;W_t\}$. Unrolling gives the convex-combination form. ∎

The cap therefore never deters tendering directly. It acts only through the price path it induces, and through how far into the future the queue pushes a holder's effective exit.

### Theorem 1 (floor cap)
Define $\kappa_1$ as the root of $\rho(\kappa;1+\theta)=1$:

$$\kappa_1=\begin{cases}\dfrac{G-1}{G(1+\theta)-1}, & \text{if }\kappa_1(1+\theta)\le\mu,\\[2ex] \dfrac{G(1+\Lambda\mu)-1}{G(1+\theta)(1+\Lambda)-1}, & \text{otherwise,}\end{cases}\qquad \kappa_1\approx\frac{\pi+\lambda\mu}{\pi+\theta+\lambda}.$$

If $\phi\le\kappa<\kappa_1$, the fund is run-proof **for every attentive share $\delta\in[0,1]$**: the only equilibrium has no strategic tendering.

*Proof.* $h(q)=1-qp-\Lambda(qp-\mu)^+-(1-q)/G$ is concave with $h(0)=1-1/G>0$, so $\{q\in[0,1):\rho(q)\ge1\}=[0,\kappa_1]$. Under any tender profile fills satisfy $q_t\le\kappa<\kappa_1$, so $\rho(q_t)>1$ and the exit price is strictly increasing along every path. Since $\kappa_1\ge\phi$, $V_n\ge1$ and the terminal value weakly exceeds the last exit price. By Lemma 1, $W_t>P_t$ for every $t$, so tendering is strictly dominated. ∎

**Reading.** A gate works when it is a *speed limit*: per-window drain at the cap, $\kappa(\theta+\lambda)$, must not exceed the premium plus costless liquidity, $\pi+\lambda\mu$. It is the only region in which run-proofness does not depend on the unobservable composition of the investor base.

### Proposition 2 (ceiling)
Let $\bar m$ solve $\rho(\bar m;1+\theta)\,V_n=1$ (closed form: replace 1 by $1/V_n$ in the numerators and denominators of Theorem 1). If $\kappa>\bar m$, a strategic-run equilibrium exists whenever the attentive mass exceeds a small multiple of one window's capacity.

*Sketch.* Along the all-tender path, prices fall at rate $\rho(\kappa)<1/V_n<1$. Every outcome available to a deviating holder — later exit during the run or backlog clearance, or survival into normal times worth $P_\tau\rho(\kappa)V_n<P_\tau$ — is worth less than the current price, so $W_t<P_t$. The boundary windows with partial fills need care; this is where the formal proof is still open. The solver confirms runs for $\kappa>\bar m$ at all $\delta\ge 0.35$ in both calibrations.

### Proposition 3 (corridor and tight-gate trap) — numerical
For $\kappa\in(\kappa_1,\bar m)$, whether a run exists depends on $\delta$, and the dependence on $\kappa$ is **non-monotone** (Figure 1):

- At intermediate caps there is a safe pocket that survives until $\delta$ is close to 1.
- Just above the floor there is a **tight-gate trap**: a *tighter* cap admits runs at *lower* attentive shares. With $\pi=0.32\%$, runs exist at $\kappa=4\%$ for $\delta\ge0.5$, but at $\kappa=10\%$ only for $\delta\ge0.7$.

*Mechanism.* A tight cap turns a run into a long queue, of length about $\delta/(\kappa-\phi)$ windows. Over that horizon an unshocked holder is likely to be hit by a liquidity shock, with probability $1-(1-\phi)^n$. Once shocked, the holder must join the queue at a lower price. The franchise $V_n$, which is what makes staying worthwhile, becomes unreachable. Even a very slow price decline ($\rho(\kappa)$ just below 1) then sustains a run. The shocked backlog left behind also keeps the fund at the cap after strategic tendering stops (Figure 4). This is the rationing-plus-rollover channel that suspension-type models of gates cannot produce.

### Proposition 4 (δ-free sufficient fee; nesting of swing pricing)
With the fee triggered when requests reach $\kappa_1$, the fee

$$f^\dagger(\kappa)=1-\frac{y(\kappa)}{\kappa(1+\theta)},\qquad y=\frac{1+\Lambda\mu-(1-\kappa)/G}{1+\Lambda}\quad(\text{fire-sale branch}),$$

restores $\rho(\kappa;p)\ge1$ and therefore makes the fund run-proof for every $\delta$ (Theorem 1 argument). To first order, $f^\dagger\approx\theta+\lambda-(\pi+\lambda\mu)/\kappa$. It is increasing in $\kappa$, zero at $\kappa_1$, and at $\kappa=1$ it equals $1-(1-\lambda(1-\mu))/(1+\theta)\approx\theta+\lambda(1-\mu)$, which is full-internalisation swing pricing. **Gates and fees are substitutes along one frontier, with swing pricing as its endpoint.**

The exact δ-robust fee (solver, $\delta\to1$) coincides with $f^\dagger$ near the floor (κ = 4.5%: 0.538% vs 0.539%; κ = 5%: 1.57% vs 1.59%). Above that it lies strictly below $f^\dagger$ and is itself non-monotone, peaking near κ ≈ 8–10% (Figure 2). So $f^\dagger$ is a tight sufficient bound only in the policy-relevant region of low caps.

## 4. Calibration (illustrative, quarterly)

Base values: $\theta=3\%$, $\lambda=8\%$, $\mu=1.5\%$, $\phi=3\%$, $\pi\in\{0.32\%, 0.40\%\}$.

| π per window | $\kappa_1$ | $\bar m$ | 5% cap is… |
|---|---|---|---|
| 0.32% | 3.66% | 21.5% | inside the corridor, in the trap lobe (runs for δ ≥ 0.55) |
| 0.40% | 4.28% | 33.5% | inside the corridor (runs for δ ≥ 0.85) |

Figure 3 maps $\kappa_1$ over $(\theta,\lambda)$. The industry-standard 5% cap sits at the floor only when marks are close to true value and the premium is healthy. Stress raises $\theta$ and $\lambda$ and lowers $\pi$ and $\mu$, which moves the fund into the corridor. The quantities that decide the regime are $\pi+\lambda\mu$ against $\theta+\lambda$, and the ceiling is very sensitive to $\pi$ ($\bar m$ goes from 4% to 33% as π goes from 0.24% to 0.40%).

**Testable prediction.** Construct $\hat\kappa_1$ fund by fund from observables: $\theta$ from the NAV premium over twin or loan-MF prices (FGZ, §5.4), $\lambda$ from secondary loan discounts, $\mu$ from repayments in 10-Q cash flows, and $\pi$ from the yield spread net of fees and expected losses. Run-like outflows should concentrate where $\kappa>\hat\kappa_1$. The model also predicts that, within the corridor, fragility rises with the ratio of attentive (e.g., adviser-intermediated, wealth-platform) capital to capacity. Both are checkable on the FGZ sample.

## 5. Verification

- `tests/test_core.py`: 6/6 pass. They check the root property of $\kappa_1$; no runs below the floor across δ; runs above the ceiling; the swing limit of $f^\dagger$; sufficiency of $f^\dagger$ across δ; and that the simulator reproduces $\rho(q;p)$ exactly.
- Phase diagrams: 2 × 380 equilibrium solves, horizon-invariant (T = 300/700/1500 give identical classifications on test cells), zero runs at κ ≤ κ₁.
- Equilibrium search: best-response iteration from the all-tender profile, plus delayed-start profiles. It finds symmetric pure-strategy equilibria only; mixed and asymmetric equilibria are not searched.

## 6. Weak points (to fix before writing the paper)

1. **π is the hardest input.** It is the excess value of staying over the investor's actual alternative, not the loan spread. The ceiling and the corridor are very sensitive to it; the floor is far less sensitive (π from 0.24% to 0.40% moves $\kappa_1$ from about 3% to 4.3%, versus 4% to 33% for $\bar m$).
2. **Proposition 2 boundary windows** (partial fills at the end of a run) need a real proof.
3. **Proposition 3 has no analytic boundary** $\delta^*(\kappa)$. The naive survival heuristic does not fit the solver. A continuous-time queue approximation is the next attempt.
4. **Deterministic economy.** Fundamental demand is a constant hazard. HK-style uncertainty about whether high requests are fundamental would add a detection problem. With pro-rata fills, request data are also contaminated by over-tendering; not yet modelled.
5. **No inflows.** FGZ show inflows fall when outflows rise; inflows at an inflated NAV transfer value to incumbents and should raise $\kappa_1$ in normal times.
6. **Queue lengths in the trap are long.** In the Figure 4 example strategic tendering lasts 83 windows (about 20 years); at the 5% cap the trap needs runs of several dozen quarters. Observed backlogs (40.7% requests against a 5% cap ≈ 8 quarters) are an order of magnitude shorter. Before the trap is claimed as economically relevant, it must be re-checked with a higher shock hazard φ (retail/401(k) base), program termination by the board, and fund wind-down. At present it is a qualitative result.
7. **Closest possible overlap not yet checked:** Chernenko and Scharfstein (2026) BDC stress tests and Capponi–Glasserman–Weber (2020); neither is in the downloaded set.

## 7. Next steps (ordered)

1. **Leverage and repurchases payable.** Add a credit line with a 1940-Act coverage limit. Conjecture: debt financing lowers drain at first, then creates a "leverage clock" to forced deleveraging, and the queue value of Lemma 1 turns that future cliff into preemptive tendering today.
2. Time-varying $\theta_t$ (marks catching up): treat mark catch-up as an additional price drain.
3. Analytic corridor via continuous-time queue.
4. Welfare frontier over (κ, f): delay cost to shocked investors versus fee incidence.
5. Empirical section on the FGZ sample (EDGAR 10-Q/10-K, N-CEN).

## References

Capponi, A., Glasserman, P., Weber, M. (2020). Swing pricing for mutual funds. *Management Science* 66(8).
Engineer, M. (1989). Bank runs and the suspension of deposit convertibility. *JME* 24.
Fang, C., Goldstein, I., Zeng, Y. (2026). The fragility of semi-liquid private credit funds. NBER WP 35385.
Huang, X., Keister, T. (2025). Can redemption fees prevent runs on funds? FRBNY Staff Report 1160.
Kiss, H. J., Rosa García, A., Voellmy, L. (2025). Redemption fees and gates in the lab. SNB WP 10/2025.
Zeng, Y. (2017). A dynamic theory of mutual fund runs and liquidity management. Working paper.

---
Figures: `figs/fig1_phase.png`, `fig2_fee_frontier.png`, `fig3_floor_map.png`, `fig4_trap_path.png`. Reproduce: `python scripts/phase_diagram.py && python scripts/minfee.py && python scripts/figures.py`.
