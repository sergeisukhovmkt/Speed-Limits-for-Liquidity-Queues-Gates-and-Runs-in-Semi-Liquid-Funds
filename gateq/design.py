"""
Queue-design regimes (Part III).  Same economy as fast.py (no leverage, no cash
buffer, window length Delta, per-window renormalisation).  Regimes:

  0  PR-R   pro-rata fills, requests lapse each window (rescission / cancel-and-
            resubmit).  Identical to fast.py.
  1  PR-C   pro-rata fills, requests are irrevocable and carried forward.
  2  FIFO-C first-in-first-out by request window (pro-rata within a window),
            irrevocable.
  3  PR-R + hardship priority: a fraction omega of liquidity shocks is verifiable
            and served before everybody else; the rest as in PR-R.

Strategy of attentive unshocked holders: tender[t] in {0,1}.  In regimes 1-2
"tender" means "enter the queue now"; once in, a holder stays until filled.
"""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def _dyn(reg, pi, theta, lam, mu, phi, kappa, delta, omega, fee, fee_trig, tender, Vn):
    T = tender.shape[0]
    G = 1.0 + pi
    L = 1.0
    ao = delta; ina = 1.0 - delta
    ac = 0.0                 # committed attentive (regimes 1,2) / tendering pool (0,3)
    Qn = 0.0; Qv = 0.0
    P = np.zeros(T); xn = np.ones(T); xv = np.ones(T); q = np.zeros(T)
    # FIFO cohort book
    cm = np.zeros(T); crf = np.ones(T); cval = np.zeros(T)
    head = 0
    stk = np.zeros(T, np.int64); top = 0; qtot = 0.0     # LIFO stack (reg 4)
    for t in range(T):
        sh = phi * (ao + ina + (ac if reg == 0 or reg == 3 else 0.0))
        ao *= (1.0 - phi); ina *= (1.0 - phi)
        if reg == 0 or reg == 3:
            ac *= (1.0 - phi)          # (unused: tendering pool is rebuilt below)
        Qv += omega * sh if reg == 3 else 0.0
        if reg == 3:
            Qn += (1.0 - omega) * sh
        else:
            Qn += sh
        qold = 0.0
        if reg == 2:
            for c in range(head, t):
                qold += cm[c]
        elif reg == 4:
            qold = qtot
        S = ao + ina + ac + Qn + Qv + qold
        a = L / S
        cap = kappa * S
        f = 0.0
        if reg == 0 or reg == 3:
            att_req = tender[t] * ao
            req = Qv + Qn + att_req
        elif reg == 1:
            ent = tender[t] * ao; ao -= ent; ac += ent
            req = Qn + ac
        elif reg == 4:
            ent = tender[t] * ao; ao -= ent
            cm[t] = Qn + ent; Qn = 0.0
            stk[top] = t; top += 1; qtot += cm[t]
            req = qtot
        else:
            ent = tender[t] * ao; ao -= ent
            cm[t] = Qn + ent; Qn = 0.0          # new cohort: this window's shocks + entrants
            req = 0.0
            for c in range(head, t + 1):
                req += cm[c]
        if req / S >= fee_trig - 1e-12:
            f = fee
        Pt = (1.0 - f) * (1.0 + theta) * a
        F = req if req < cap else cap
        # allocation
        if reg == 3:
            Fv = Qv if Qv < F else F
            xv[t] = Fv / Qv if Qv > 0 else 1.0
            rest = Qn + att_req; Fn = F - Fv
            xn[t] = Fn / rest if rest > 0 else 1.0
            Qv -= xv[t] * Qv; Qn -= xn[t] * Qn; ao -= xn[t] * att_req
        elif reg == 0:
            xn[t] = F / req if req > 0 else 1.0
            Qn -= xn[t] * Qn; ao -= xn[t] * att_req
        elif reg == 1:
            xn[t] = F / req if req > 0 else 1.0
            Qn -= xn[t] * Qn; ac -= xn[t] * ac
        elif reg == 4:
            rem = F
            while rem > 0 and top > 0:
                c = stk[top - 1]
                if cm[c] <= rem:
                    cval[c] += crf[c] * Pt; rem -= cm[c]; qtot -= cm[c]; crf[c] = 0.0; cm[c] = 0.0
                    top -= 1
                else:
                    fr = rem / cm[c]
                    cval[c] += crf[c] * fr * Pt; crf[c] *= (1.0 - fr); cm[c] -= rem; qtot -= rem; rem = 0.0
            if qtot < 1e-300:
                qtot = 0.0
        else:
            rem = F
            c = head
            while c <= t and rem > 0:
                if cm[c] <= rem:
                    cval[c] += crf[c] * Pt; rem -= cm[c]; crf[c] = 0.0; cm[c] = 0.0
                    head = c + 1
                else:
                    fr = rem / cm[c]
                    cval[c] += crf[c] * fr * Pt; crf[c] *= (1.0 - fr); cm[c] -= rem; rem = 0.0
                c += 1
            # committed attentive mass is inside cohorts; track total queue as Qn-equivalent
        D = F * Pt
        rep = mu * L
        if D <= rep:
            L = L - D
        else:
            L = L - rep - (D - rep) / (1.0 - lam)
        L *= G
        if reg == 2:
            qt2 = 0.0
            for c in range(head, t + 1):
                qt2 += cm[c]
            Sn = ao + ina + qt2
            for c in range(head, t + 1):
                cm[c] /= Sn
        elif reg == 4:
            Sn = ao + ina + qtot
            for j in range(top):
                cm[stk[j]] /= Sn
            qtot /= Sn
        else:
            Sn = ao + ina + ac + Qn + Qv
        ao /= Sn; ina /= Sn; ac /= Sn; Qn /= Sn; Qv /= Sn; L /= Sn
        P[t] = Pt; q[t] = F / S
    PT = (1.0 + theta) * L
    # FIFO: unfilled remainder valued at terminal price
    E = np.zeros(T)
    if reg == 2 or reg == 4:
        for c in range(T):
            E[c] = cval[c] + crf[c] * PT
    return P, xn, xv, q, E, PT, PT * Vn


@njit(cache=True)
def _br(reg, phi, omega, P, xn, xv, E, PT, VT):
    T = P.shape[0]
    V = np.zeros(T + 1); Un = np.zeros(T + 1); Uv = np.zeros(T + 1)
    V[T] = VT; Un[T] = PT; Uv[T] = PT
    br = np.zeros(T, np.int64)
    for t in range(T - 1, -1, -1):
        Un[t] = xn[t] * P[t] + (1.0 - xn[t]) * Un[t + 1]
        Uv[t] = xv[t] * P[t] + (1.0 - xv[t]) * Uv[t + 1]
        if reg == 2 or reg == 4:
            Un[t] = E[t]
        w = omega if reg == 3 else 0.0
        cont = phi * (w * Uv[t + 1] + (1.0 - w) * Un[t + 1]) + (1.0 - phi) * V[t + 1]
        if reg == 0 or reg == 3:
            tend = xn[t] * P[t] + (1.0 - xn[t]) * cont
        else:
            tend = Un[t]                   # enter and stay: committed queue value
        if tend > cont + 1e-13 * abs(cont):
            br[t] = 1; V[t] = tend
        else:
            V[t] = cont
    return br


@njit(cache=True)
def _eq(reg, pi, theta, lam, mu, phi, kappa, delta, omega, fee, fee_trig, T, Vn, maxit):
    tender = np.ones(T, np.int64)
    q = np.zeros(T)
    for it in range(maxit):
        P, xn, xv, q, E, PT, VT = _dyn(reg, pi, theta, lam, mu, phi, kappa, delta, omega, fee, fee_trig, tender, Vn)
        br = _br(reg, phi, omega, P, xn, xv, E, PT, VT)
        same = True
        for t in range(T):
            if br[t] != tender[t]:
                same = False; break
        if same:
            return tender, q, 1
        tender = br
    return tender, q, 0


def run_exists(reg, pi, theta, lam, mu, phi, kappa, delta, Delta=1.0, horizon=500.0,
               omega=0.0, fee=0.0, fee_trig=np.inf, maxit=400):
    from .fast import params_window, franchise_disc
    w = params_window(pi, theta, lam, mu, phi, kappa, Delta)
    Vn = franchise_disc(w["pi"], theta, lam, w["mu"], w["phi"])
    T = int(round(horizon / Delta))
    ten, q, ok = _eq(reg, w["pi"], theta, lam, w["mu"], w["phi"], w["kappa"], delta, omega,
                     fee, fee_trig, T, Vn, maxit)
    binding = (q > w["phi"] * 1.0000001).sum() * Delta
    return bool(ok and ten.sum() > 0), int(ten.sum()), bool(ok), float(binding)


def delta_star(reg, pi, theta, lam, mu, phi, kappa, Delta=1.0, horizon=500.0, omega=0.0, tol=0.005):
    f = lambda d: run_exists(reg, pi, theta, lam, mu, phi, kappa, d, Delta, horizon, omega)[0]
    if not f(0.999):
        return np.nan
    lo, hi = 0.0, 0.999
    while hi - lo > tol:
        m = 0.5 * (lo + hi)
        if f(m): hi = m
        else: lo = m
    return hi
