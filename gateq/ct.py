"""
Continuous-time version (Part II of the note).  All rates per quarter.

    g(q)   = pi + q(1-p) - Lam (p q - mu)^+       drift of the exit price at fill rate q
    kappa1 = (pi + Lam mu) / (p(1+Lam) - 1)       (fire-sale branch)   g(kappa1) = 0
    V_n    = phi / (phi - g(phi))                  franchise, V_n >= 1  <=>  phi <= kappa1
    gamma  = -g(kappa) > 0 for kappa > kappa1,  beta = kappa - phi > 0

Backlog phase (only shocked holders queue, attentive out), x = unshocked fraction:
    y(x) = 1 - u(x) = (gamma/beta) x^A (1-x)^(-B) int_x^1 s^(-1-A) (1-s)^B ds,
           A = (kappa+gamma)/beta, B = kappa/beta
    W(x) = x^C [ V_n + (phi/beta) int_x^1 u(s) s^(-1-C) ds ],  C = (phi+gamma)/beta
W is increasing, W(0+) = 0, W(1) = V_n  ->  unique x* with W(x*) = 1.

Attentive phase (all attentive queue), parametrised by the inattentive fraction
i in [1-delta, 1):
    backlog s(i) = 1 - i - delta (i/(1-delta))^(-phi/beta) ((1-i)/delta)^(kappa/beta)
Run equilibrium (attentive tender on [0, tau), then leave the queue) exists
iff  max_i s(i) >= 1 - x*.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar


class CT:
    def __init__(self, pi, theta=0.03, lam=0.08, mu=0.015, phi=0.03, fee=0.0):
        self.pi, self.theta, self.lam, self.mu, self.phi = pi, theta, lam, mu, phi
        self.Lam = lam / (1 - lam)
        self.p = (1 - fee) * (1 + theta)

    def g(self, q):
        return self.pi + q * (1 - self.p) - self.Lam * np.maximum(self.p * q - self.mu, 0.0)

    @property
    def kappa1(self):
        kA = self.pi / (self.p - 1) if self.p > 1 else np.inf
        if kA * self.p <= self.mu:
            return kA
        return (self.pi + self.Lam * self.mu) / (self.p * (1 + self.Lam) - 1)

    @property
    def Vn(self):
        gn = self.g(self.phi)
        return np.inf if gn >= self.phi else self.phi / (self.phi - gn)

    # --- backlog phase -----------------------------------------------------
    def _consts(self, kappa):
        gam = -self.g(kappa); beta = kappa - self.phi
        return gam, beta, (kappa + gam) / beta, kappa / beta, (self.phi + gam) / beta

    def y(self, x, kappa):
        gam, beta, A, B, C = self._consts(kappa)
        if x >= 1:
            return 0.0
        # scaled integrand (x/s)^A <= 1 avoids overflow for large A
        I, _ = quad(lambda s: (x / s) ** A * (1 - s) ** B / s, x, 1, limit=400)
        return (gam / beta) * (1 - x) ** (-B) * I

    def W(self, x, kappa):
        gam, beta, A, B, C = self._consts(kappa)
        I, _ = quad(lambda s: (1 - self.y(s, kappa)) * (x / s) ** C / s, x, 1, limit=400)
        return x ** C * self.Vn + (self.phi / beta) * I

    def xstar(self, kappa):
        if kappa <= self.kappa1:
            return 0.0                        # no decline: no backlog sustains a run
        lo = 0.5
        while self.W(lo, kappa) > 1.0:        # W increasing, W(0+) = 0
            lo *= 0.5
            if lo < 1e-12:
                return 0.0
        return brentq(lambda x: self.W(x, kappa) - 1.0, lo, 1 - 1e-12, xtol=1e-12)

    # --- attentive phase ---------------------------------------------------
    def backlog(self, i, delta, kappa):
        beta = kappa - self.phi
        return 1 - i - delta * (i / (1 - delta)) ** (-self.phi / beta) * ((1 - i) / delta) ** (kappa / beta)

    def backlog_max(self, delta, kappa):
        r = minimize_scalar(lambda i: -self.backlog(i, delta, kappa),
                            bounds=(1 - delta, 1 - 1e-12), method="bounded",
                            options={"xatol": 1e-12})
        return -r.fun, r.x

    def run_exists(self, delta, kappa):
        if kappa <= self.kappa1:
            return False
        return self.backlog_max(delta, kappa)[0] >= 1 - self.xstar(kappa)

    def delta_star(self, kappa):
        if kappa <= self.kappa1:
            return np.nan
        target = 1 - self.xstar(kappa)
        f = lambda d: self.backlog_max(d, kappa)[0] - target
        if f(1 - 1e-9) < 0:
            return np.nan
        return brentq(f, 1e-6, 1 - 1e-9, xtol=1e-7)

    def run_profile(self, delta, kappa):
        """Equilibrium switch points: tau (end of strategic tendering) and T (end of
        cap binding), for the short and long equilibrium (two roots)."""
        beta = kappa - self.phi; xs = self.xstar(kappa)
        smax, imax = self.backlog_max(delta, kappa)
        if smax < 1 - xs:
            return None
        f = lambda i: self.backlog(i, delta, kappa) - (1 - xs)
        out = []
        for lo, hi in ((1 - delta, imax), (imax, 1 - 1e-12)):
            if f(lo) * f(hi) < 0:
                i_tau = brentq(f, lo, hi, xtol=1e-13)
                tau = np.log(i_tau / (1 - delta)) / beta
                out.append((tau, tau + np.log(1 / xs) / beta))
        return out


# --- Part III: irrevocable requests (PR-C) and FIFO (FIFO-C) ----------------
def _hold_value_with_entry(ct, kappa, x0, enter_value, n=4000):
    """Ratio value of an unshocked holder outside the queue at state x0 who can
    enter (irrevocably) at any time, when entering at state x is worth
    enter_value(x) and a liquidity shock forces entry.  Aggregate kinematics:
    i' = beta i until i = 1 (cap binding), franchise V_n afterwards.
    Backward integration in x with stopping (RK2 on a geometric grid)."""
    gam, beta, A, B, C = ct._consts(kappa)
    phi = ct.phi
    xs = np.exp(np.linspace(0.0, np.log(x0), n))          # 1 -> x0
    z = ct.Vn
    for k in range(n - 1):
        x1, x2 = xs[k], xs[k + 1]
        f = lambda x, zz: ((phi + gam) * zz - phi * enter_value(x)) / (beta * x)
        k1 = f(x1, z); zp = z + (x2 - x1) * k1
        k2 = f(x2, zp); z = z + 0.5 * (x2 - x1) * (k1 + k2)
        z = max(z, enter_value(x2))
    return z


def run_exists_commit(ct, delta, kappa):
    """PR-C: all attentive enter at t=0 and stay; equilibrium iff immediate
    entry is optimal: u(1-delta) >= optimal out-value."""
    if kappa <= ct.kappa1:
        return False
    x0 = 1 - delta
    u = lambda x: 1 - ct.y(x, kappa)
    return u(x0) >= _hold_value_with_entry(ct, kappa, x0, u) - 1e-10


def run_exists_fifo(ct, delta, kappa):
    """FIFO-C: attentive form the t=0 cohort (pro-rata inside it), served first;
    a later entrant waits ln(1/x)/kappa while the price falls at gamma."""
    if kappa <= ct.kappa1:
        return False
    gam, beta, A, B, C = ct._consts(kappa)
    x0 = 1 - delta
    E0 = kappa * (1 - x0 ** ((kappa + gam) / kappa)) / ((kappa + gam) * delta)
    back = lambda x: x ** (gam / kappa)
    return E0 >= _hold_value_with_entry(ct, kappa, x0, back) - 1e-10


def delta_star_regime(ct, kappa, test, tol=1e-4):
    if kappa <= ct.kappa1 or not test(ct, 0.999, kappa):
        return np.nan
    lo, hi = 1e-4, 0.999
    if test(ct, lo, kappa):
        return lo
    while hi - lo > tol:
        m = 0.5 * (lo + hi)
        if test(ct, m, kappa): hi = m
        else: lo = m
    return hi


# --- fast tabulated versions (for grids) ------------------------------------
def u_table(ct, kappa, n=400):
    """u(x) tabulated on a grid dense near 0 and 1; returns interpolator."""
    xs = np.unique(np.concatenate([np.exp(np.linspace(np.log(1e-6), 0, n // 2)),
                                   1 - np.exp(np.linspace(np.log(1e-9), np.log(0.5), n // 2))]))
    xs = xs[(xs > 0) & (xs < 1)]
    us = np.array([1 - ct.y(x, kappa) for x in xs])
    xs = np.r_[xs, 1.0]; us = np.r_[us, 1.0]
    return lambda x: np.interp(x, xs, us)


def hold_value_fast(ct, kappa, x0, enter_value, n=3000):
    gam, beta, A, B, C = ct._consts(kappa)
    phi = ct.phi
    xs = np.exp(np.linspace(0.0, np.log(x0), n))
    ev = enter_value(xs)
    z = ct.Vn
    for k in range(n - 1):
        h = xs[k + 1] - xs[k]
        k1 = ((phi + gam) * z - phi * ev[k]) / (beta * xs[k])
        zp = z + h * k1
        k2 = ((phi + gam) * zp - phi * ev[k + 1]) / (beta * xs[k + 1])
        z = max(z + 0.5 * h * (k1 + k2), ev[k + 1])
    return z


def delta_star_fast(ct, kappa, regime, tol=1e-3):
    """regime in {'PR-C','FIFO-C'}; tabulated u, bisection in delta."""
    if kappa <= ct.kappa1:
        return np.nan
    gam, beta, A, B, C = ct._consts(kappa)
    if regime == "PR-C":
        ut = u_table(ct, kappa)
        test = lambda d: ut(1 - d) >= hold_value_fast(ct, kappa, 1 - d, ut) - 1e-10
    else:
        back = lambda x: np.asarray(x) ** (gam / kappa)
        def test(d):
            x0 = 1 - d
            E0 = kappa * (1 - x0 ** ((kappa + gam) / kappa)) / ((kappa + gam) * d)
            return E0 >= hold_value_fast(ct, kappa, x0, back) - 1e-10
    if not test(0.999):
        return np.nan
    lo, hi = 1e-4, 0.999
    if test(lo):
        return lo
    while hi - lo > tol:
        m = 0.5 * (lo + hi)
        if test(m): hi = m
        else: lo = m
    return hi


# --- Part IV: general profiles, initial backlog, tipping ---------------------
def backlog_envelope(ct, kappa, I0, s0, n=6000):
    """Upper envelope of the shocked backlog along ANY request profile, as a
    function of the inattentive fraction I (the clock of the binding phase):
        ds/dI = [phi (1-s) - kappa s I/(1-I)] / (beta I),   s(I0) = s0.
    Equality holds iff all attentive request (r = 1 - I).  Returns (I, s)."""
    gam, beta, A, B, C = ct._consts(kappa)
    phi = ct.phi
    I = np.linspace(I0, 1 - 1e-9, n); s = np.zeros(n); s[0] = s0
    F = lambda s_, I_: (phi * (1 - s_) - kappa * s_ * I_ / (1 - I_)) / (beta * I_)
    for k in range(n - 1):
        h = I[k + 1] - I[k]
        k1 = F(s[k], I[k]); sp = max(s[k] + h * k1, 0.0)
        k2 = F(sp, I[k + 1]); s[k + 1] = max(s[k] + 0.5 * h * (k1 + k2), 0.0)
    return I, s


def delta_star_backlog(ct, kappa, s0, tol=1e-4):
    """Run threshold when a fundamental (shocked) backlog s0 is already in the
    queue at t = 0.  Returns 0 if s0 >= 1 - x* (tipping: no-run equilibrium
    does not exist)."""
    if kappa <= ct.kappa1:
        return np.nan
    xs = ct.xstar(kappa)
    if s0 >= 1 - xs:
        return 0.0
    def smax(d):
        I0 = (1 - d) * (1 - s0)
        return backlog_envelope(ct, kappa, I0, s0)[1].max()
    if smax(0.999) < 1 - xs:
        return np.nan
    lo, hi = 1e-6, 0.999
    while hi - lo > tol:
        m = 0.5 * (lo + hi)
        if smax(m) >= 1 - xs: hi = m
        else: lo = m
    return hi


# --- Part V: partial verifiability omega (verifiable shocks get full priority) ---
class CTw(CT):
    """Continuous time with a fraction omega of liquidity shocks verifiable and
    served before everyone else; the rest pro rata with withdrawable requests."""
    def __init__(self, pi, omega=0.0, **kw):
        super().__init__(pi, **kw); self.omega = omega

    def _cw(self, kappa):
        gam, beta, A, B, C = self._consts(kappa)
        Bw = (kappa - self.omega * self.phi) / beta
        return gam, beta, A, Bw, C

    def y(self, x, kappa):      # 1 - u_n, unverifiable shocked in line
        gam, beta, A, Bw, C = self._cw(kappa)
        if x >= 1:
            return 0.0
        I, _ = quad(lambda s: (x / s) ** A * (1 - s) ** Bw / s, x, 1, limit=400)
        return (gam / beta) * (1 - x) ** (-Bw) * I

    def W(self, x, kappa):
        gam, beta, A, Bw, C = self._cw(kappa); w = self.omega
        I, _ = quad(lambda s: (w + (1 - w) * (1 - self.y(s, kappa))) * (x / s) ** C / s, x, 1, limit=400)
        return x ** C * self.Vn + (self.phi / beta) * I

    def envelope(self, kappa, I0, s0=0.0, n=6000):
        gam, beta, A, Bw, C = self._cw(kappa); phi, w = self.phi, self.omega
        I = np.linspace(I0, 1 - 1e-9, n); s = np.zeros(n); s[0] = s0
        F = lambda s_, I_: ((1 - w) * phi * (1 - s_) - (kappa - w * phi * (1 - s_)) * s_ / (1 - I_) + kappa * s_) / (beta * I_)
        for k in range(n - 1):
            h = I[k + 1] - I[k]
            k1 = F(s[k], I[k]); sp = max(s[k] + h * k1, 0.0)
            k2 = F(sp, I[k + 1]); s[k + 1] = max(s[k] + 0.5 * h * (k1 + k2), 0.0)
        return I, s

    def delta_star_w(self, kappa, tol=1e-4):
        if kappa <= self.kappa1:
            return np.nan
        if self.omega >= 1.0:
            return np.nan                      # Theorem 3: no run
        xs = self.xstar(kappa)
        smax = lambda d: self.envelope(kappa, 1 - d)[1].max()
        if smax(0.9999) < 1 - xs:
            return np.nan
        lo, hi = 1e-6, 0.9999
        while hi - lo > tol:
            m = 0.5 * (lo + hi)
            if smax(m) >= 1 - xs: hi = m
            else: lo = m
        return hi
