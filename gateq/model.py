"""
gateq -- run incentives in quantity-capped, pro-rata, NAV-priced funds.

Units: one window = one redemption period (a quarter). All values are
normalised by the investor's outside-option growth, so an exiting investor's
cash does not grow; the fund's illiquid asset grows by G = 1 + pi per window
(pi = excess return of staying over the outside option).

Stationary objects (Section 2 of the note):
    rho(q; p)  per-window growth of the exit price when a fraction q of shares
               is filled at price p * a  (a = true NAV per share)
    V_n        franchise multiplier of an unshocked holder in normal times
Criterion (Theorem 1): run-proof  <=>  rho(q_run; p) * V_n >= 1.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np


# ----------------------------------------------------------------------------
# Stationary economy
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Stationary:
    pi: float = 0.005      # per-window excess return of staying
    theta: float = 0.03    # NAV overstatement (reported / true - 1)
    lam: float = 0.08      # fire-sale haircut on illiquid assets
    mu: float = 0.015      # costless liquidity per window (repayments), frac. of assets
    phi: float = 0.03      # per-window liquidity-shock hazard of each investor

    @property
    def G(self):
        return 1.0 + self.pi

    @property
    def Lam(self):
        return self.lam / (1.0 - self.lam)


def rho(q, p, e: Stationary):
    """Growth of true NAV/share (hence of exit price at const theta) when a
    fraction q of shares is filled at price p*a."""
    q = np.asarray(q, float)
    loss = e.Lam * np.maximum(q * p - e.mu, 0.0)
    return e.G * (1.0 - q * p - loss) / (1.0 - q)


def franchise(e: Stationary, p_normal=None):
    """V_n = E[rho_n^tau], tau ~ Geometric(phi) on {1,2,...}."""
    p = (1 + e.theta) if p_normal is None else p_normal
    r = float(rho(e.phi, p, e))
    if (1 - e.phi) * r >= 1:
        return np.inf
    return e.phi * r / (1 - (1 - e.phi) * r)


def critical_cap(e: Stationary):
    """Largest fill rate q at which rho(q)*V_n >= 1 with no fee (p=1+theta)."""
    p = 1 + e.theta
    tau = 1.0 / franchise(e)
    G, Lam, mu = e.G, e.Lam, e.mu
    kA = (G - tau) / (G * p - tau)                    # no fire sale branch
    if kA * p <= mu:
        return kA
    return (G * (1 + Lam * mu) - tau) / (G * p * (1 + Lam) - tau)


def min_fee(kappa, e: Stationary):
    """Smallest fee f (fraction of reported NAV) applied on binding windows
    that makes the fund run-proof at cap kappa.  Negative => no fee needed."""
    kappa = np.asarray(kappa, float)
    tau = 1.0 / franchise(e)
    G, Lam, mu = e.G, e.Lam, e.mu
    yA = 1 - tau * (1 - kappa) / G
    yB = (1 + Lam * mu - tau * (1 - kappa) / G) / (1 + Lam)
    y = np.where(yA <= mu, yA, yB)
    return 1 - y / (kappa * (1 + e.theta))


# ----------------------------------------------------------------------------
# Dynamic economy with balance sheet, leverage and pro-rata queue
# ----------------------------------------------------------------------------
@dataclass
class Fund:
    # economics
    pi: float = 0.005
    lam: float = 0.08
    mu: float = 0.015
    phi: float = 0.03
    # NAV staleness path: theta_{t+1} = th_inf + psi (theta_t - th_inf)
    theta0: float = 0.03
    th_inf: float = 0.03
    psi: float = 1.0
    # balance sheet (fractions of total assets at t=0; equity = 1 share * a0)
    cash0: float = 0.0
    cash_target: float = 0.0      # fraction of assets kept as cash in normal times
    debt0: float = 0.0            # initial debt / equity
    lev_max: float = 0.0          # max debt/equity (0 = no credit line)
    spread: float = 0.0           # per-window cost of debt over outside option
    # investor base
    delta: float = 0.5            # attentive fraction of holders
    # policy
    kappa: float = 0.05           # cap: max fraction of shares filled per window
    fee: float = 0.0              # fee on reported NAV when triggered
    fee_trigger: float = np.inf   # requests / shares at or above which fee applies
    # numerics
    T: int = 400


def _franchise_terminal(f: Fund):
    e = Stationary(pi=f.pi, theta=f.th_inf, lam=f.lam, mu=f.mu, phi=f.phi)
    return franchise(e)


def simulate(f: Fund, tender: np.ndarray):
    """Deterministic path given the attentive tender indicator tender[t]∈{0,1}.
    Returns dict of per-window arrays (prices P, fills x, etc.)."""
    T = f.T
    E0 = 1.0
    A0 = E0 * (1 + f.debt0)
    cash = f.cash0 * A0
    L = A0 - cash
    debt = f.debt0 * E0
    S = 1.0
    att = f.delta * S          # attentive unshocked shares
    ina = (1 - f.delta) * S    # inattentive unshocked shares
    Q = 0.0                    # shocked shares waiting in queue
    theta = f.theta0
    out = {k: np.zeros(T) for k in
           ("P", "x", "a", "q", "req", "S", "debt", "cash", "loss", "fee", "theta", "logS")}
    logS = 0.0
    for t in range(T):
        # shocks
        Q += f.phi * (att + ina)
        att *= (1 - f.phi); ina *= (1 - f.phi)
        # repayments -> cash (costless liquidity)
        rep = f.mu * L
        L -= rep; cash += rep
        a = (cash + L - debt) / S
        req = Q + tender[t] * att
        cap = f.kappa * S
        F = min(req, cap)
        x = F / req if req > 0 else 1.0
        fee = f.fee if req / S >= f.fee_trigger - 1e-12 else 0.0
        P = (1 - fee) * (1 + theta) * a
        D = F * P
        # waterfall: cash -> credit line -> fire sale
        use = min(cash, D); cash -= use; X = D - use
        E_post = cash + L - debt - X        # equity after paying X from somewhere
        cap_b = max(0.0, f.lev_max * max(E_post, 0) - debt) if f.lev_max > 0 else 0.0
        b = min(cap_b, X); debt += b; X -= b
        loss = 0.0
        if X > 0:
            y = X / (1 - f.lam); L -= y; loss += f.lam * y
        # pro-rata fills
        Q -= x * Q
        if tender[t]:
            att -= x * att
        S -= F
        # excess cash: repay debt, then reinvest down to target (before growth)
        tgt = f.cash_target * (cash + L)
        if cash > tgt:
            ex = cash - tgt
            r = min(ex, debt); debt -= r; ex -= r
            L += ex; cash = tgt
        # grow
        L *= (1 + f.pi); debt *= (1 + f.spread)
        # forced deleveraging if above limit
        E = cash + L - debt
        if f.lev_max > 0 and debt > f.lev_max * E + 1e-15:
            u = min(cash, debt - f.lev_max * E); cash -= u; debt -= u
            E = cash + L - debt
            if debt > f.lev_max * E:
                y = (debt - f.lev_max * E) / ((1 - f.lam) - f.lev_max * f.lam)
                y = min(y, L); L -= y; debt -= (1 - f.lam) * y; loss += f.lam * y
        out["P"][t] = P; out["x"][t] = x; out["a"][t] = a; out["q"][t] = F / (S + F)
        out["req"][t] = req / (S + F); out["S"][t] = S * np.exp(logS); out["debt"][t] = debt
        out["cash"][t] = cash; out["loss"][t] = loss; out["fee"][t] = fee
        out["theta"][t] = theta
        theta = f.th_inf + f.psi * (theta - f.th_inf)
        # renormalise (dynamics are homogeneous of degree 1 in all stocks):
        # prevents underflow / loss of the identity S = att + ina + Q when S
        # decays below ~1e-15 (phi = 10%, T = 500 gave spurious runs).
        Sn = att + ina + Q
        if Sn > 0:
            logS += np.log(Sn)
            att /= Sn; ina /= Sn; Q /= Sn; cash /= Sn; L /= Sn; debt /= Sn
            S = 1.0
        out["logS"][t] = logS
    # terminal value of an unshocked share (normal times thereafter)
    aT = (cash + L - debt) / S
    out["terminal"] = (1 + theta) * aT * _franchise_terminal(f)
    out["P_terminal"] = (1 + theta) * aT      # shocked holder at T exits at ~NAV
    return out


def best_response(f: Fund, path):
    """Optimal tender indicator of an infinitesimal attentive unshocked holder.
    V_t: unshocked share at window t (after shocks); U_t: shocked share."""
    T = f.T
    P, x = path["P"], path["x"]
    V = np.zeros(T + 1); U = np.zeros(T + 1)
    V[T] = path["terminal"]; U[T] = path["P_terminal"]   # shocked at T exits at NAV (fixed: was P*V_n)
    br = np.zeros(T, dtype=int)
    for t in range(T - 1, -1, -1):
        cont = f.phi * U[t + 1] + (1 - f.phi) * V[t + 1]   # share carried to t+1
        # NB: shock at t+1 is realised before choice at t+1
        tend = x[t] * P[t] + (1 - x[t]) * cont
        hold = cont
        br[t] = 1 if tend > hold + 1e-14 else 0
        V[t] = max(tend, hold)
        U[t] = x[t] * P[t] + (1 - x[t]) * U[t + 1]
    return br, V, U


def equilibrium(f: Fund, start="run", maxit=200):
    """Best-response iteration on the symmetric tender path."""
    tender = np.ones(f.T, int) if start == "run" else np.zeros(f.T, int)
    for it in range(maxit):
        path = simulate(f, tender)
        br, V, U = best_response(f, path)
        if np.array_equal(br, tender):
            return tender, path, True
        # update: move to best response (monotone in practice)
        tender = br
    return tender, path, False


def run_exists(f: Fund):
    """True if an equilibrium with strategic tendering (cap binding) exists."""
    tender, path, ok = equilibrium(f, "run")
    return bool(ok and tender.sum() > 0), tender, path


# ----------------------------------------------------------------------------
# Thresholds
# ----------------------------------------------------------------------------
def _cap_root(e: Stationary, tau: float, p=None):
    p = (1 + e.theta) if p is None else p
    G, Lam, mu = e.G, e.Lam, e.mu
    kA = (G - tau) / (G * p - tau)
    if kA * p <= mu:
        return kA
    return (G * (1 + Lam * mu) - tau) / (G * p * (1 + Lam) - tau)


def floor_cap(e: Stationary):
    """kappa_1: largest cap at which the exit price cannot fall (rho(kappa)=1).
    Run-proof for every investor base at kappa <= kappa_1 (Theorem 2)."""
    return _cap_root(e, 1.0)


def robust_fee(kappa, e: Stationary):
    """f_dagger(kappa): smallest fee (on triggered windows) with rho(kappa;p)>=1,
    i.e. run-proof for every investor base.  <=0 means no fee needed."""
    kappa = np.asarray(kappa, float)
    G, Lam, mu = e.G, e.Lam, e.mu
    yA = 1 - (1 - kappa) / G
    yB = (1 + Lam * mu - (1 - kappa) / G) / (1 + Lam)
    y = np.where(yA <= mu, yA, yB)
    return 1 - y / (kappa * (1 + e.theta))
