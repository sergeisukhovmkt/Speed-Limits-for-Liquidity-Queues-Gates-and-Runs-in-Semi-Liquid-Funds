"""
Extended engine (Part IV): leverage, time-varying liquidity-shock hazard
(fundamental waves), queue regimes 0 (PR-R), 1 (PR-C), 3 (PR-R + hardship
priority omega), and welfare accounting.  With lev_max = lev_tgt = 0 and a
constant hazard it reproduces design.py exactly (tests/test_ext.py).

Balance sheet per share (renormalised each window): illiquid assets L, debt B,
equity E = L - B, true NAV a = E/S, exit price P = (1-f)(1+theta) a.
Funding waterfall for repurchases: repayments (mu L) -> credit line up to
lev_max * equity -> fire sales at haircut lam.  Surplus cash repays debt down to
lev_tgt * equity, then is reinvested; the fund re-levers up to lev_tgt.
Debt grows at 1 + cdebt per window (cost over the investor's outside option).
Forced deleveraging if B > lev_max * E after growth.
Welfare (absolute units, initial equity = 1): deadweight fire-sale losses and
value-weighted waiting of liquidity-shocked investors (dollar-windows).
"""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def _dyn(reg, pi, theta, lam, mu, phis, kappa, delta, omega, fee, fee_trig,
         lev_tgt, lev_max, cdebt, tender, Vn):
    T = tender.shape[0]
    L = 1.0 + lev_tgt; B = lev_tgt
    ao = delta; ina = 1.0 - delta; ac = 0.0; Qn = 0.0; Qv = 0.0
    P = np.zeros(T); xn = np.ones(T); xv = np.ones(T); q = np.zeros(T)
    lev = np.zeros(T); fire = 0.0; wait = 0.0; logS = 0.0
    for t in range(T):
        phi = phis[t]
        sh = phi * (ao + ina)
        ao *= (1.0 - phi); ina *= (1.0 - phi)
        if reg == 3:
            Qv += omega * sh; Qn += (1.0 - omega) * sh
        else:
            Qn += sh
        S = ao + ina + ac + Qn + Qv
        E = L - B
        a = E / S
        att_req = 0.0
        if reg == 1:
            ent = tender[t] * ao; ao -= ent; ac += ent
            req = Qn + ac
        else:
            att_req = tender[t] * ao
            req = Qv + Qn + att_req
        f = fee if req / S >= fee_trig - 1e-12 else 0.0
        Pt = (1.0 - f) * (1.0 + theta) * a
        cap = kappa * S
        F = req if req < cap else cap
        if reg == 3:
            Fv = Qv if Qv < F else F
            xv[t] = Fv / Qv if Qv > 0 else 1.0
            rest = Qn + att_req
            xn[t] = (F - Fv) / rest if rest > 0 else 1.0
            Qv -= xv[t] * Qv
        else:
            xn[t] = F / req if req > 0 else 1.0
        Qn -= xn[t] * Qn
        if reg == 1:
            ac -= xn[t] * ac
        else:
            ao -= xn[t] * att_req
        # cash waterfall
        D = F * Pt
        rep = mu * L
        L -= rep
        cash = rep - D
        scale = np.exp(logS)
        if cash < 0.0:
            X = -cash
            E1 = L - B - X
            b = 0.0
            if lev_max > 0.0:
                head = lev_max * E1 - B
                if head > 0.0:
                    b = X if X < head else head
            B += b; X -= b
            if X > 0.0:
                y = X / (1.0 - lam)
                if y > L:
                    y = L
                L -= y; fire += lam * y * scale
            cash = 0.0
        else:
            E1 = L - B + cash
            if B > lev_tgt * E1:
                r = B - lev_tgt * E1
                if r > cash:
                    r = cash
                B -= r; cash -= r
            L += cash
        E2 = L - B
        if B < lev_tgt * E2:
            L += lev_tgt * E2 - B; B = lev_tgt * E2
        wait += (Qn + Qv) * a * scale
        # growth
        L *= (1.0 + pi); B *= (1.0 + cdebt)
        E = L - B
        if lev_max > 0.0 and B > lev_max * E + 1e-15:
            y = (B - lev_max * E) / ((1.0 - lam) - lev_max * lam)
            if y > L:
                y = L
            L -= y; B -= (1.0 - lam) * y; fire += lam * y * scale
        Sn = ao + ina + ac + Qn + Qv
        logS += np.log(Sn)
        ao /= Sn; ina /= Sn; ac /= Sn; Qn /= Sn; Qv /= Sn; L /= Sn; B /= Sn
        P[t] = Pt; q[t] = F / S; lev[t] = B / (L - B)
    PT = (1.0 + theta) * (L - B)
    return P, xn, xv, q, lev, PT, PT * Vn, fire, wait


@njit(cache=True)
def _br(reg, phis, omega, P, xn, xv, PT, VT):
    T = P.shape[0]
    V = np.zeros(T + 1); Un = np.zeros(T + 1); Uv = np.zeros(T + 1)
    V[T] = VT; Un[T] = PT; Uv[T] = PT
    br = np.zeros(T, np.int64)
    w = omega if reg == 3 else 0.0
    for t in range(T - 1, -1, -1):
        Un[t] = xn[t] * P[t] + (1.0 - xn[t]) * Un[t + 1]
        Uv[t] = xv[t] * P[t] + (1.0 - xv[t]) * Uv[t + 1]
        ph = phis[t + 1] if t + 1 < T else phis[T - 1]
        cont = ph * (w * Uv[t + 1] + (1.0 - w) * Un[t + 1]) + (1.0 - ph) * V[t + 1]
        if reg == 1:
            tend = Un[t]
        else:
            tend = xn[t] * P[t] + (1.0 - xn[t]) * cont
        if tend > cont + 1e-13 * abs(cont):
            br[t] = 1; V[t] = tend
        else:
            V[t] = cont
    return br


@njit(cache=True)
def _eq(reg, pi, theta, lam, mu, phis, kappa, delta, omega, fee, fee_trig,
        lev_tgt, lev_max, cdebt, Vn, start, maxit):
    T = phis.shape[0]
    tender = np.ones(T, np.int64) if start == 1 else np.zeros(T, np.int64)
    for it in range(maxit):
        P, xn, xv, q, lev, PT, VT, fire, wait = _dyn(reg, pi, theta, lam, mu, phis, kappa, delta, omega,
                                                     fee, fee_trig, lev_tgt, lev_max, cdebt, tender, Vn)
        br = _br(reg, phis, omega, P, xn, xv, PT, VT)
        same = True
        for t in range(T):
            if br[t] != tender[t]:
                same = False; break
        if same:
            return tender, P, q, lev, fire, wait, 1
        tender = br
    return tender, P, q, lev, fire, wait, 0


class Econ:
    """Quarterly-window economy; all rates per quarter (window length Delta)."""
    def __init__(self, pi=0.004, theta=0.03, lam=0.08, mu=0.015, phi=0.03, lev_tgt=0.0,
                 lev_max=0.0, cdebt=0.0, Delta=1.0, horizon=400.0):
        self.__dict__.update(locals()); del self.__dict__["self"]
        self.T = int(round(horizon / Delta))
        self.phw = 1 - np.exp(-phi * Delta)
        self.Vn = self.franchise()

    def _args(self, kappa):
        D = self.Delta
        return (self.pi * D, self.theta, self.lam, self.mu * D)

    def franchise(self):
        """Normal-times growth of the exit price with target leverage, measured on
        the no-request path; V_n = phi rho / (1 - (1-phi) rho)."""
        phis = np.full(400, self.phw)
        P = _dyn(0, *self._args(1.0), phis, 1.0, 0.0, 0.0, 0.0, np.inf, self.lev_tgt, self.lev_max,
                 self.cdebt * self.Delta, np.zeros(400, np.int64), 1.0)[0]
        rho = P[-1] / P[-2]
        if (1 - self.phw) * rho >= 1:
            return np.inf
        return self.phw * rho / (1 - (1 - self.phw) * rho)

    def solve(self, kappa, delta, reg=0, omega=0.0, fee=0.0, fee_trig=np.inf, phis=None, start=1):
        if phis is None:
            phis = np.full(self.T, self.phw)
        r = _eq(reg, *self._args(kappa), phis, kappa * self.Delta, delta, omega, fee, fee_trig,
                self.lev_tgt, self.lev_max, self.cdebt * self.Delta, self.Vn, start, 400)
        ten, P, q, lev, fire, wait, ok = r
        return dict(run=bool(ok and ten.sum() > 0), tender=ten, P=P, q=q, lev=lev, fire=fire,
                    wait=wait * self.Delta, ok=bool(ok))

    def delta_star(self, kappa, reg=0, omega=0.0, tol=0.01, **kw):
        f = lambda d: self.solve(kappa, d, reg, omega, **kw)["run"]
        if not f(0.999):
            return np.nan
        lo, hi = 0.0, 0.999
        while hi - lo > tol:
            m = 0.5 * (lo + hi)
            if f(m): hi = m
            else: lo = m
        return hi


def floor_levered(pi, theta, lam, mu, lev_max, cdebt=0.0, fee=0.0):
    """Continuous-time sufficient floor with a credit line: the root of the
    constrained-phase drift (fire-sale branch)."""
    p = (1 - fee) * (1 + theta)
    k = pi * (1 + lev_max) - cdebt * lev_max
    LamL = lam * (1 + lev_max) / (1 - lam * (1 + lev_max))
    num = k * (1 + LamL * lev_max / (1 + lev_max)) + LamL * mu
    kB = num / (p * (1 + LamL) - 1)
    kA = k / (p - 1) if p > 1 else np.inf
    return min(kA, kB)
