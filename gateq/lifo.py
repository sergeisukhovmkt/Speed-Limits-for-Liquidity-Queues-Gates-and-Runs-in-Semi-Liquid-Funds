"""
LIFO with irrevocable requests (LIFO-C), fractional entry.  sigma[t] in [0,1] is
the share of attentive out-of-queue holders who enter in window t.  Equilibrium:
sigma_t > 0 => E_t >= C_t, sigma_t < 1 => E_t <= C_t, where E_t is the value of
entering (cohort t, newest served first, pro rata within the window) and C_t the
continuation of staying out (enter optimally later; shocked holders must enter).
Solved by a damped projected fixed point on sigma with a complementarity residual.
Also supports reg 0 (PR-R) and 2 (FIFO-C) for cross-checks.
"""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def _dyn(order, pi, theta, lam, mu, phi, kappa, delta, sigma, Vn):
    """order: +1 LIFO (newest first), -1 FIFO (oldest first)."""
    T = sigma.shape[0]
    G = 1.0 + pi; L = 1.0
    ao = delta; ina = 1.0 - delta
    cm = np.zeros(T); crf = np.ones(T); cval = np.zeros(T)
    P = np.zeros(T); q = np.zeros(T)
    for t in range(T):
        sh = phi * (ao + ina)
        ao *= (1.0 - phi); ina *= (1.0 - phi)
        qold = 0.0
        for c in range(t):
            qold += cm[c]
        S = ao + ina + sh + qold
        a = L / S
        Pt = (1.0 + theta) * a
        ent = sigma[t] * ao; ao -= ent
        cm[t] = sh + ent
        req = qold + cm[t]
        cap = kappa * S
        F = req if req < cap else cap
        rem = F
        if order == 1:
            c = t
            while rem > 1e-300 and c >= 0:
                if cm[c] > 0:
                    if cm[c] <= rem:
                        cval[c] += crf[c] * Pt; rem -= cm[c]; crf[c] = 0.0; cm[c] = 0.0
                    else:
                        fr = rem / cm[c]; cval[c] += crf[c] * fr * Pt; crf[c] *= (1.0 - fr); cm[c] -= rem; rem = 0.0
                c -= 1
        else:
            c = 0
            while rem > 1e-300 and c <= t:
                if cm[c] > 0:
                    if cm[c] <= rem:
                        cval[c] += crf[c] * Pt; rem -= cm[c]; crf[c] = 0.0; cm[c] = 0.0
                    else:
                        fr = rem / cm[c]; cval[c] += crf[c] * fr * Pt; crf[c] *= (1.0 - fr); cm[c] -= rem; rem = 0.0
                c += 1
        D = F * Pt; rep = mu * L
        if D <= rep:
            L = L - D
        else:
            L = L - rep - (D - rep) / (1.0 - lam)
        L *= G
        qt = 0.0
        for c in range(t + 1):
            qt += cm[c]
        Sn = ao + ina + qt
        ao /= Sn; ina /= Sn; L /= Sn
        for c in range(t + 1):
            cm[c] /= Sn
        P[t] = Pt; q[t] = F / S
    PT = (1.0 + theta) * L
    E = np.zeros(T)
    for c in range(T):
        E[c] = cval[c] + crf[c] * PT
    return P, q, E, PT, PT * Vn


@njit(cache=True)
def _cont(phi, E, P, VT):
    T = E.shape[0]
    V = np.zeros(T + 1); V[T] = VT
    C = np.zeros(T)
    Enext = np.zeros(T + 1); Enext[:T] = E; Enext[T] = P[T - 1]
    for t in range(T - 1, -1, -1):
        C[t] = phi * Enext[t + 1] + (1.0 - phi) * V[t + 1]
        V[t] = max(E[t], C[t])
    return C


@njit(cache=True)
def solve(order, pi, theta, lam, mu, phi, kappa, delta, Vn, sigma0, eta, iters):
    sigma = sigma0.copy(); T = sigma.shape[0]
    res = 1.0
    for it in range(iters):
        P, q, E, PT, VT = _dyn(order, pi, theta, lam, mu, phi, kappa, delta, sigma, Vn)
        C = _cont(phi, E, P, VT)
        res = 0.0
        for t in range(T):
            g = (E[t] - C[t]) / P[t]
            s_new = sigma[t] + eta * g
            if s_new < 0.0: s_new = 0.0
            if s_new > 1.0: s_new = 1.0
            # complementarity residual
            r = 0.0
            if sigma[t] > 1e-9 and g < 0: r = -g
            if sigma[t] < 1 - 1e-9 and g > 0: r = max(r, g)
            if r > res: res = r
            sigma[t] = s_new
    P, q, E, PT, VT = _dyn(order, pi, theta, lam, mu, phi, kappa, delta, sigma, Vn)
    return sigma, q, res
