"""
Fast (numba) solver for the no-leverage, no-cash-buffer economy of model.py,
with an explicit window length Delta (in quarters). Rates are per quarter:
    pi, mu, phi (hazard), kappa (cap per quarter).  Per window:
    pi*D, mu*D, 1-exp(-phi*D), kappa*D.
State is renormalised by shares outstanding every window (homogeneity), so
arbitrarily long horizons are safe.  Matches model.simulate/best_response
(tests/test_fast.py).
"""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def _sim(pi, theta, lam, mu, phi, kappa, delta, fee, fee_trig, tender, Vn):
    T = tender.shape[0]
    Lam = lam / (1.0 - lam)
    G = 1.0 + pi
    L = 1.0            # illiquid assets per share (true NAV a = L)
    att = delta; ina = 1.0 - delta; Q = 0.0
    P = np.zeros(T); x = np.zeros(T); q = np.zeros(T)
    for t in range(T):
        Q += phi * (att + ina)
        att *= (1.0 - phi); ina *= (1.0 - phi)
        S = att + ina + Q                  # == 1 by renormalisation
        a = L / S
        req = Q + tender[t] * att
        cap = kappa * S
        F = req if req < cap else cap
        xt = F / req if req > 0 else 1.0
        f = fee if req / S >= fee_trig - 1e-12 else 0.0
        Pt = (1.0 - f) * (1.0 + theta) * a
        D = F * Pt
        rep = mu * L
        if D <= rep:
            L = L - D
        else:
            L = L - rep - (D - rep) / (1.0 - lam)
        Q -= xt * Q
        if tender[t] == 1:
            att -= xt * att
        L *= G
        Sn = att + ina + Q
        att /= Sn; ina /= Sn; Q /= Sn; L /= Sn
        P[t] = Pt; x[t] = xt; q[t] = F / S
    PT = (1.0 + theta) * L
    return P, x, q, PT, PT * Vn


@njit(cache=True)
def _br(phi, P, x, PT, VT):
    T = P.shape[0]
    V = np.zeros(T + 1); U = np.zeros(T + 1)
    V[T] = VT; U[T] = PT
    br = np.zeros(T, np.int64)
    for t in range(T - 1, -1, -1):
        cont = phi * U[t + 1] + (1.0 - phi) * V[t + 1]
        tend = x[t] * P[t] + (1.0 - x[t]) * cont
        if tend > cont + 1e-13 * abs(cont):
            br[t] = 1; V[t] = tend
        else:
            V[t] = cont
        U[t] = x[t] * P[t] + (1.0 - x[t]) * U[t + 1]
    return br, V, U


@njit(cache=True)
def _eq(pi, theta, lam, mu, phi, kappa, delta, fee, fee_trig, T, Vn, maxit):
    tender = np.ones(T, np.int64)
    for it in range(maxit):
        P, x, q, PT, VT = _sim(pi, theta, lam, mu, phi, kappa, delta, fee, fee_trig, tender, Vn)
        br, V, U = _br(phi, P, x, PT, VT)
        same = True
        for t in range(T):
            if br[t] != tender[t]:
                same = False; break
        if same:
            return tender, q, 1
        tender = br
    return tender, q, 0


def franchise_disc(pi, theta, lam, mu, phi):
    Lam = lam / (1 - lam); p = 1 + theta
    r = (1 + pi) * (1 - phi * p - Lam * max(phi * p - mu, 0)) / (1 - phi)
    if (1 - phi) * r >= 1:
        return np.inf
    return phi * r / (1 - (1 - phi) * r)


def params_window(pi, theta, lam, mu, phi, kappa, Delta):
    """Per-window parameters for window length Delta (quarters)."""
    return dict(pi=pi * Delta, theta=theta, lam=lam, mu=mu * Delta,
                phi=1 - np.exp(-phi * Delta), kappa=kappa * Delta)


def run_exists(pi, theta, lam, mu, phi, kappa, delta, Delta=1.0, horizon=500.0,
               fee=0.0, fee_trig=np.inf, maxit=400):
    """Greatest-equilibrium test (best-response iteration from all-tender).
    Returns (run?, strategic windows, converged, cap-binding windows) --
    the last is measured in quarters."""
    w = params_window(pi, theta, lam, mu, phi, kappa, Delta)
    Vn = franchise_disc(w["pi"], theta, lam, w["mu"], w["phi"])
    T = int(round(horizon / Delta))
    ten, q, ok = _eq(w["pi"], theta, lam, w["mu"], w["phi"], w["kappa"], delta,
                     fee, fee_trig, T, Vn, maxit)
    binding = (q > w["phi"] * 1.0000001).sum() * Delta
    return bool(ok and ten.sum() > 0), int(ten.sum()), bool(ok), float(binding)


def delta_star(pi, theta, lam, mu, phi, kappa, Delta=1.0, horizon=500.0, tol=0.005):
    """Smallest attentive share admitting a run (bisection; assumes monotone in delta)."""
    if not run_exists(pi, theta, lam, mu, phi, kappa, 0.999, Delta, horizon)[0]:
        return np.nan
    lo, hi = 0.0, 0.999
    while hi - lo > tol:
        m = 0.5 * (lo + hi)
        if run_exists(pi, theta, lam, mu, phi, kappa, m, Delta, horizon)[0]:
            hi = m
        else:
            lo = m
    return hi
