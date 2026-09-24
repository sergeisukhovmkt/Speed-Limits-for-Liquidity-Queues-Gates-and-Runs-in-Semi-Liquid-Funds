# Part II — Overlap check, φ = 10% anomaly, continuous-time model

*Working note, 23 September 2026. Continues NOTE_part1.md. Status tags: **proved** / **sketch** / **numerical**.*

---

## 0. Reproduction and corrections to Part I

All Part-I numbers were re-run from the original code (`gateq_orig`, untouched) and from the corrected code.

| Claim in HANDOFF / NOTE_part1 | Re-run | Verdict |
|---|---|---|
| κ₁ = 3.66% / 4.28%, m̄ = 21.5% / 33.5% (π = 0.32% / 0.40%) | 3.661% / 4.280%, 21.48% / 33.50% | reproduced |
| 0 runs at κ ≤ κ₁ on the phase grid | 0 (both codes) | reproduced; grid is **2 × 740** cells, not 2 × 380 |
| runs at κ = 5% for δ ≥ 0.55 / 0.85 | 0.55 (κ = 4.8%, 5.2%) / 0.85 | reproduced |
| exact fee vs f† at κ = 4.5%, 5% | 0.538% vs 0.539%; 1.572% vs 1.588% | reproduced |
| robust_phi, φ = 3% and 6% rows | identical δ* and run lengths | reproduced |
| φ = 10%: runs at δ = 0.05, 140+ windows | reproduced by old code; **artifact** (§2) | **withdrawn** |
| κ₁ ≈ (π+λμ)/(π+θ+λ) | gives 3.89% vs exact 3.66% (+6%) | **wrong**; use κ₁ ≈ (π+Λμ)/(π+θ+Λ(1+θ)) = 3.669% |
| f† ≈ θ+λ−(π+λμ)/κ | κ = 4.5%: −0.56% vs 0.54%; κ = 5%: 0.60% vs 1.59% | **wrong near the floor**, i.e. exactly where it is used. Use the exact f† only |
| φ = 6%, V_n = 1.05: "κ = 7.5% robust" | κ₁ = 8.07% > 7.5% | not a robustness result — Theorem 1 applies (below the floor) |

Near the floor f† is a difference of O(κ) terms; the window convention (redeemed shares forgo that window's π) moves it by ≈ π/((1+Λ)(1+θ)) ≈ 0.36 pp. The level of f† near κ₁ is therefore convention-dependent at order π — state this in the paper.

Code fixes (retroactive, `gateq/model.py`):
1. State renormalised by shares outstanding every window (dynamics are homogeneous of degree 1). Removes the φ = 10% artifact.
2. Terminal value of a shocked holder at T: was P_T·V_n, now P_T. No phase-grid cell changes (0/1480), but it was wrong.

New: `gateq/fast.py` (numba, window length Δ, identical to the reference on tests), `gateq/ct.py` (closed forms of §3). Tests: 13/13.

## 1. Overlap check (task 1)

Read: Goldstein–Pauzner (2005), Zeng (2017), Roncalli (2021, LST report), Huang–Keister (2025), Kiss–Rosa García–Voellmy (2025; now JMCB 2026), Chernenko–Scharfstein (Dec 2025), Fang–Goldstein–Zeng (July 2026). CGW was **not** in the archive; the OFR WP 18-04 version was fetched and read. The second archive announced in the request ("[имя zip]") was not uploaded: He–Xiong (2012), Cheng–Milbradt (2012), Frankel–Morris–Pauzner (2003) were not available as files.

| Paper | What it models | Pro-rata + rollover with strategic re-tendering? |
|---|---|---|
| Capponi–Glasserman–Weber | daily fund, first/second movers, swing pricing; suspension only mentioned | no |
| Chernenko–Scharfstein | stress-test simulation; redemptions **exogenous** 5%/q for 4 quarters; ACR rules, DRIP | no (no investor choice) |
| FGZ 2026 | empirics; describes proration and board termination right | no model |
| Roncalli (2021), §3.2.1 | describes a gate with **FIFO** deferral (earlier requests take precedence), numerical table | no equilibrium; different priority rule |
| HK 2025, KRV 2025, Zeng 2017, GP 2005 | suspension / fees / cash rebuilding / global game with sequential service | no |

Targeted web search (non-traded REIT repurchase plans, redemption-queue models, gate theory) found no equilibrium model of the mechanism. Two practitioner facts are directly usable: (i) US open-end real-estate funds moved from FIFO to pro-rata queues because FIFO "encourages runs" (PREA); (ii) under pro-rata, investors over-tender to secure their share (Goodwin). Both are testable design comparisons inside this model (priority rule; partial-position tendering).

**Verdict: no overlap found; continue.** Not yet checked and must be before submission: Voellmy (2024, JEDC, sequential revelation of liquidity needs), Cipriani–Martin–McCabe–Parigi (2014), Andolfatto–Nosal (2024), Ang–Bollen (2010, gate valuation), proof-of-stake exit-queue design (Neuder et al. 2024, FCFS, no pricing).

## 2. The φ = 10% anomaly (task 2) — resolved

**Cause (proved by diagnosis).** Share accounting kept absolute masses. With φ = 10% and T = 500, S_T ≈ 0.9^500 ≈ 10⁻²³. Rounding errors of order 10⁻¹⁷, introduced while S was O(1), do not scale down, so after t ≈ 330 the identity S = att + ina + Q fails by more than 100%. Requests then exceed κS by orders of magnitude, fills x → 0, fire-sale losses appear, and the price path falls. Direct evidence: under the **no-tender** profile the old code shows q rising from 0.100 to 0.150 and x → 0 after t ≈ 330; the "runs" start at t ≈ 330–340 for every δ, and disappear for T ≤ 300. The δ = 0.05 "runs" were tender indicators for an attentive stock that had already been absorbed, driven by a phantom price collapse near the horizon.

**Scope.** Relative error ~10⁻¹⁶/S_T: φ = 3%, T = 500 → 4·10⁻¹⁰ (harmless); φ = 6% → ~10⁻³ in the last windows (harmless for the grid, re-verified); φ = 10% → fatal.

**Corrected table** (`scripts/robust_phi_v2.py`; δ*, strategic windows, cap-binding windows):

| φ | V_n | κ₁ | κ = 5% | 7.5% | 10% | 15% | 20% |
|---|---|---|---|---|---|---|---|
| 3% | 1.02 | 3.46% | 0.40 / 14 / 22 | 0.50 / 10 / 13 | 0.50 / 6 / 8 | 0.35 / 2 / 3 | 0.15 / 1 / 1 |
| 3% | 1.05 | 4.12% | 0.75 / 32 / 57 | 0.85 / 27 / 36 | 0.90 / 22 / 27 | 0.95 / 18 / 20 | 0.95 / 12 / 14 |
| 6% | 1.02 | 6.87% | n/a | 0.35 / 13 / 26 | 0.35 / 5 / 9 | 0.30 / 2 / 3 | 0.15 / 1 / 2 |
| 6% | 1.05 | 8.07% | n/a | below floor | 0.75 / 19 / 30 | 0.80 / 11 / 14 | 0.80 / 6 / 8 |
| 10% | 1.02 | 11.31% | n/a | n/a | n/a | 0.30 / 4 / 6 | 0.20 / 1 / 2 |
| 10% | 1.05 | 13.11% | n/a | n/a | n/a | 0.70 / 12 / 20 | 0.70 / 6 / 9 |

Consequence: with a retail-type hazard (φ = 10%) runs do exist at plausible queue lengths (6–20 quarters), but they need δ ≥ 0.7 at V_n = 1.05. The "trap" (δ* rising in κ) is present at φ = 3% (V_n = 1.05) and φ = 6% (V_n = 1.05); at V_n = 1.02 the discrete δ* is hump-shaped because the lump channel (§3.6) takes over at larger κ.

## 3. Continuous-time model (task 3)

### 3.1 Primitives
Time t ≥ 0 in quarters. Fill rate q_t ∈ [0, κ] (fraction of shares per unit time). Exit price P = p·a, p = (1−f)(1+θ). True NAV per share:

  ȧ/a = g(q),  g(q) = π + q(1−p) − Λ(pq − μ)⁺.

g is concave, piecewise linear, g(0) = π, decreasing when p ≥ 1. Liquidity shocks at hazard φ; shocked holders queue until filled; attentive unshocked holders choose at every instant whether to be in the queue (rescission allowed, as in Part I). If the tendering mass is R_t > 0, the cap binds: fills κS_t, each tendering share filled at hazard h_t = κ/r_t, r_t = R_t/S_t. If R_t = 0, shocked holders are filled on arrival (q = φ < κ).

### 3.2 Floor and franchise — **proved**
κ₁ solves g(κ₁) = 0; on the fire-sale branch

  κ₁ = (π + Λμ) / (p(1+Λ) − 1).

Normal-times franchise V_n = E[e^{g(φ)τ}], τ ~ Exp(φ): V_n = φ/(φ − g(φ)). Since g is decreasing, **V_n ≥ 1 ⇔ φ ≤ κ₁**: the standing assumption of Part I is exactly "the cap is above the fundamental exit rate and below the floor is where the fundamental exit rate sits". Theorem 1 carries over verbatim (P non-decreasing along every path if κ ≤ κ₁).

### 3.3 Lemma 1′ (neutrality, HJB form) — **proved**
For an unshocked attentive holder with value V_t and a shocked holder with value U_t,

  −V̇ = max_{σ∈{0,1}} σ h_t (P_t − V_t) + φ (U_t − V_t),  −U̇ = h_t (P_t − U_t).

Queueing is optimal iff P_t ≥ V_t, independent of h_t. In ratios v = V/P, u = U/P, with γ_t = −g(q_t):
  v̇ = −σh(1−v) − φ(u−v) + γv,  u̇ = −h(1−u) + γu.

### 3.4 Queue kinematics — **proved**
While the cap binds, dS/S = −κ dt. Let i = unshocked non-queueing fraction, β = κ − φ > 0. Then i̇ = β i and r = 1 − i, so a queue that starts with non-queueing fraction i₀ clears in finite time ln(1/i₀)/β (the fill hazard h = κ/(1−i) → ∞ as the queue empties). Along an episode in which all attentive queue from t = 0 (no initial backlog), i_t = (1−δ)e^{βt}, and the attentive still in the queue are

  a(i) = δ · (i/(1−δ))^{−φ/β} · ((1−i)/δ)^{κ/β},

so the **shocked backlog** is s(i) = 1 − i − a(i), i ∈ [1−δ, 1).
*Proof.* ȧ = a(κ − φ − κ/(1−i)); integrate using ∫κ/(1−ce^{βt})dt = κt − (κ/β)ln(1−ce^{βt}). ∎

### 3.5 Backlog phase — **proved**
Suppose strategic tendering has stopped and the non-queueing fraction is x. Only shocked holders queue until x reaches 1. Write A = (κ+γ)/β, B = κ/β, C = (φ+γ)/β, γ = −g(κ) > 0 (κ > κ₁). Changing variable t → x (dt = dx/(βx)) the linear ODEs of §3.3 integrate to

  1 − u(x) = (γ/β)(1−x)^{−B} ∫ₓ¹ (x/s)^A (1−s)^B ds/s ∈ (0, 1),
  W(x) = x^C V_n + (φ/β) ∫ₓ¹ u(s)(x/s)^C ds/s,

where W(x) is the ratio (value of holding)/(price) at the start of the backlog phase.

(i) u < 1 on the whole binding phase. (ii) W(1) = V_n > 1 and W(0+) ≤ φ/(φ+γ) < 1. (iii) At any x with W(x) = 1, dW/dx = [(φ+γ) − φu]/(βx) > 0. Hence **W crosses 1 exactly once, at a unique x* ∈ (0,1)**. (iv) Forward in time, once w = 1 the holder's ratio satisfies ẇ = φ(1−u) + γ > 0, so w ≥ 1 for the rest of the backlog phase.

### 3.6 Theorem 2 (backlog channel: exact run boundary) — **proved** within interval profiles
Let φ < κ, κ > κ₁. An equilibrium in which the attentive queue on [0, τ) and hold afterwards exists **iff**

  max_{i∈[1−δ,1)} s(i) ≥ 1 − x*(κ).

Its switch point solves s(i_τ) = 1 − x*, τ = ln(i_τ/(1−δ))/β, and the cap binds until T = τ + ln(1/x*)/β. The no-run equilibrium always exists, so for δ > δ*(κ) there are generically **three** equilibria (no run, short run, long run).

*Proof.* Sufficiency: on [τ, T] use §3.5(iv) with w(τ) = W(x*) = 1. On [0, τ): v(τ) = 1 and, at v = 1, v̇ = φ(1−u) + γ > 0; going backward, v cannot return to 1, so v < 1 and queueing is optimal. Necessity: at the last instant of strategic queueing, indifference requires the post-exit ratio W(1 − s_τ) = 1, i.e. s_τ = 1 − x*; the backlog attainable along the interval profile is s(i) of §3.4. A delayed start is a pure time shift (with no binding, all masses shrink at rate φ and fractions are constant). ∎
*Open:* profiles with several strategic intervals (**sketch** only: each interval ends at an indifference point with the same condition, and the backlog built by split intervals appears to be dominated by a single interval; not proved).

**Reading.** In continuous time a run cannot be sustained by strategic tendering alone. Near its end the few remaining strategic queuers would rather leave the queue and collect the franchise. The run survives only if it leaves behind a **shocked backlog** large enough that the forced decline while that backlog clears makes staying worse than leaving. The run is self-fulfilling through the liquidity-shocked investors it traps in the queue. This is the rationing-plus-rollover mechanism, now in closed form, and the analytic δ*(κ) that Part I lacked.

### 3.7 Corollaries
- **No ceiling in continuous time** (**proved**): δ*(κ) > 0 for every κ, because s = O(δ) while 1 − x* is bounded away from 0.
- δ*(κ) → 1 as κ ↓ κ₁ (**proved**: γ → 0 ⇒ W > 1 on compacts ⇒ x* → 0), but only logarithmically: at π = 0.32%, δ* = 0.97 / 0.79 / 0.53 at κ − κ₁ = 10⁻⁷ / 10⁻⁴ / 3·10⁻³.
- δ*(κ) → 1 as κ → ∞ (**sketch**: κ/β → 1 ⇒ s → 0 while x* → x*_∞ < 1; x*_∞ ≈ 0.785 / 0.621 numerically).
- Between these limits δ* is increasing in κ beyond a thin boundary layer above κ₁ (**numerical**): π = 0.32%: minimum ≈ 0.52 at κ ≈ 4.4%, then 0.79 at 10%, 0.95 at 20%. π = 0.40%: minimum ≈ 0.84 at κ ≈ 5.2%. **The tight-gate trap is the backlog channel, and it is now an analytic object.**
- s_max is increasing in δ on all tested cells (**numerical**, 0 violations on 19 × 200 cells), so δ* is a threshold.

### 3.8 Two channels in the quarterly model — **numerical**
Refining the discrete model (Δ = 1, 1/3, 1/13 quarter; rates held fixed) converges to the closed form: e.g. π = 0.40%, κ = 10%: δ* = 0.913 / 0.933 / 0.940 → 0.940 (CT). The discrete solver started from all-tender selects the **long** root: π = 0.40%, κ = 7.5%, δ = 0.95: CT (τ, T) = (52.9, 64.9) quarters; discrete Δ = 1/13: (52.9, 64.7). Figure 5.

Everything the quarterly model shows beyond the CT curve is the **lump channel**: all fills in a window are paid at one stale NAV, so a one-window drain ρ(κ)V_n < 1 sustains a run without any backlog. It switches on around m̄ (π = 0.32%: δ* falls from 0.66 at κ = 15% to 0.35 at 20% and 0.19 at 25%) and vanishes as Δ → 0. Proposition 2 (ceiling) is a statement about this channel only. Institutional windows are quarterly, so both channels are real; the paper should present them separately.

### 3.9 Quantitative plausibility — **numerical**
Long-root durations (quarters, δ = δ* + 0.05): φ = 3%, V_n = 1.02: T = 14–29; V_n = 1.05: T = 23–86. φ = 6%/10%, V_n = 1.05: T = 18–60. Observed episodes (BREIT: proration for about 16 months; elevated requests for about 7 quarters) match only the thin-franchise cases (V_n ≈ 1.02) or the short root. **The backlog channel is economically relevant only when the value of staying is thin** — which is precisely the stressed state, but it must be said openly.

### 3.10 Global games: status — obstruction **proved**, uniqueness **open**
- Dominance regions exist (**proved**): κ ≤ κ₁(ψ) ⇒ holding strictly dominant for all profiles; φ > κ₁(ψ) (V_n < 1) ⇒ fills are ≥ φ on every path, g < 0, tendering strictly dominant. With ψ = π, both regions are non-empty intervals.
- Monotonicity in the **state** (**proved**): V is decreasing in the path of the queue fraction r(·) (longer binding set lowers prices; lower h lowers u during a decline).
- **No supermodularity in strategy profiles** (**proved** by example). Let σ queue on [0, ∞) and σ′ queue only from t₁ > 0; σ ≥ σ′ pointwise. Under σ, r(t₁) = 1 − (1−δ)e^{βt₁} < δ; under σ′, r(t₁⁺) = δ. More tendering earlier drains the attentive pool and shortens the later queue. Tarski/Topkis therefore do not justify "all-tender start ⇒ greatest equilibrium". Under common knowledge the equilibrium set is not a lattice in the natural order (three equilibria, §3.6).
- Implication: Goldstein–Pauzner / FMP cannot be applied off the shelf. The route that keeps a single state variable is He–Xiong-type staggered decisions: attentive holders get Poisson review opportunities and commit until the next review. The state then becomes (ψ_t, r_t, attentive stock), and the drain effect enters through the attentive stock. The next concrete step is to test, in the onset game with private signals of π, whether the payoff gap from joining is monotone in the joining mass along the long-root continuation. If it is not, uniqueness will not hold and the paper should instead be built on the exact boundary δ*(κ) (Theorem 2) plus equilibrium selection by stability.

## 4. What changes for the paper
1. The core theoretical result is now Theorem 2: closed-form run boundary, run timing, and the backlog mechanism. Part I's Proposition 3 (numerical only) is replaced by it.
2. Proposition 2 is reframed as the lump channel of quarterly windows. A proof still needs to handle the boundary windows.
3. Mathematics is still elementary (linear ODEs, incomplete beta integrals). It is clean and fully verifiable (discrete limit, run timing to 0.2 quarters), but no deep theory.
4. Empirical hook sharpened: runs need backlog ≥ 1 − x*(κ); proration ratios and repeat tender requests in 10-Q/SC TO-I filings measure the backlog directly.
