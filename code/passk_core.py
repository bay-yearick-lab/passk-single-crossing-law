r"""
Shared core for "the pass@k crossover is a theorem".

A policy induces a difficulty distribution H over benchmark problems: the law of
the per-sample solve probability p in [0,1].  With u = 1 - p (failure rate),

    miss@k = E[(1-p)^k] = E_H[u^k]   (the k-th moment of H),
    pass@k = 1 - miss@k,
    coverage = pass@infinity = 1 - H({p = 0}).

Continuous k:  miss@k = E[e^{-k x}] with x = -ln(1-p) >= 0, the Laplace transform
of the "difficulty in nats" distribution.  The kernel u^k = e^{-k x} is strictly
totally positive (Karlin), so miss@k is a variation-diminishing transform of H:
the difference of two policies' pass@k curves has no more sign changes than the
difference of their difficulty densities.

Smooth parts are mixtures of Beta(a,b) on p, for which the moments are analytic,
    E[(1-p)^k] = B(b+k, a) / B(b, a),
and the tail is the difficulty power law  miss@k -> pi0 + C k^{-a},
with C = w * Gamma(a+b)/Gamma(b)  and exponent a = the solve-rate density shape at p=0.
"""

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import beta as beta_dist

NU = 8001
U = np.linspace(0.0, 1.0, NU)                      # grid in u = 1 - p


class Difficulty:
    """Mixture of Beta(a,b) components on p, plus an atom of mass `atom0` at p=0
    (never solved).  Component weights sum to 1 - atom0."""

    def __init__(self, comps, atom0=0.0):
        self.comps = [(float(w), float(a), float(b)) for (w, a, b) in comps]
        self.atom0 = float(atom0)

    def miss(self, kgrid):
        kgrid = np.atleast_1d(np.asarray(kgrid, dtype=float))
        out = np.full_like(kgrid, self.atom0)
        for w, a, b in self.comps:
            out = out + w * np.exp(betaln(b + kgrid, a) - betaln(b, a))
        return out

    def passk(self, kgrid):
        return 1.0 - self.miss(kgrid)

    def pass1(self):
        eu = self.atom0 + sum(w * b / (a + b) for w, a, b in self.comps)
        return 1.0 - eu

    def coverage(self):
        return 1.0 - self.atom0

    def density_u(self, grid=U):
        d = np.zeros_like(grid)
        for w, a, b in self.comps:
            pdf = beta_dist.pdf(grid, b, a)            # u = 1 - p ~ Beta(b, a)
            pdf[~np.isfinite(pdf)] = 0.0
            d = d + w * pdf
        return d

    def density_p(self, grid=U):
        d = np.zeros_like(grid)
        for w, a, b in self.comps:
            pdf = beta_dist.pdf(grid, a, b)            # p ~ Beta(a, b)
            pdf[~np.isfinite(pdf)] = 0.0
            d = d + w * pdf
        return d

    def tail_const(self):
        """C in miss@k -> pi0 + C k^{-a}; returns (C, a) for a single component."""
        w, a, b = self.comps[0]
        return w * np.exp(gammaln(a + b) - gammaln(b)), a


def sign_changes(y, tol=1e-12):
    s = y[np.abs(y) > tol]
    if s.size < 2:
        return 0
    return int(np.sum(np.diff(np.sign(s)) != 0))


def density_sign_changes(Ha, Hb, tol=1e-9):
    diff = Ha.density_u() - Hb.density_u()
    mask = (U > 1e-3) & (U < 1.0 - 1e-3)
    scale = max(diff.max(), -diff.min(), 1e-12)
    return sign_changes(diff[mask], tol=tol * scale)


def crossover(Hb, Hr, kgrid):
    """Return (k* or None, sign-change count) of g = pass@k_RL - pass@k_base."""
    g = Hr.passk(kgrid) - Hb.passk(kgrid)
    sc = sign_changes(g, tol=1e-10)
    kstar = None
    nz = np.abs(g) > 1e-10
    gg, kk = g[nz], kgrid[nz]
    flips = np.where(np.diff(np.sign(gg)) != 0)[0]
    if len(flips):
        from scipy.optimize import brentq
        lo, hi = kk[flips[0]], kk[flips[0] + 1]
        f = lambda k: float(Hr.miss(k)[0] - Hb.miss(k)[0])
        try:
            kstar = brentq(f, lo, hi)
        except ValueError:
            kstar = float(np.sqrt(lo * hi))
    return kstar, sc


def pivot_formula(Hb, Hr):
    """Closed-form pivot under matched tail shape:
       k* = [ (C_b - C_r) / (pi0_r - pi0_b) ]^(1/a)."""
    Cb, ab = Hb.tail_const()
    Cr, ar = Hr.tail_const()
    a = 0.5 * (ab + ar)
    dpi = Hr.atom0 - Hb.atom0
    if dpi <= 0 or (Cb - Cr) <= 0:
        return None
    return ((Cb - Cr) / dpi) ** (1.0 / a)


def diagnose_passk(kgrid, base_passk, rl_passk, tol=1e-9):
    """One-bit certificate for a base-vs-RL pass@k pair (Section 5).

    Reads the sign structure of the gap g(k) = pass@k_RL - pass@k_base and returns
    the branch of the Single-Crossing Law the result lives on, the pivot, and the
    large-k gap that carries the verdict.  No model fitting; it reads the curves.

        diagnose_passk(kgrid, base_passk, rl_passk) -> {
            "branch": "sharpening" | "expansion" | "non_single_crossing" | "dominated",
            "pivot": k* or None,        # where RL stops leading (single crossover)
            "large_k_gap": g(k_max),    # sign settles the expansion question
            "n_crossings": int,
        }
    """
    kgrid = np.asarray(kgrid, dtype=float)
    g = np.asarray(rl_passk, dtype=float) - np.asarray(base_passk, dtype=float)
    nz = np.abs(g) > tol
    n_cross = sign_changes(g, tol=tol)
    large_k_gap = float(g[-1])
    pivot = None
    if n_cross == 1:
        gg, kk = g[nz], kgrid[nz]
        f = np.where(np.diff(np.sign(gg)) != 0)[0][0]
        lo, hi = kk[f], kk[f + 1]
        # log-linear interpolation of the single zero crossing
        glo, ghi = gg[f], gg[f + 1]
        pivot = float(np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * glo / (glo - ghi)))
    if n_cross >= 2:
        branch = "non_single_crossing"
    elif n_cross == 1:
        branch = "sharpening" if g[nz][0] > 0 else "non_single_crossing"
    else:  # no crossing
        branch = "expansion" if large_k_gap > tol else "dominated"
    return {"branch": branch, "pivot": pivot,
            "large_k_gap": large_k_gap, "n_crossings": int(n_cross)}


# A standard log-spaced integer k grid out to 1e7.
KGRID = np.unique(np.concatenate([
    np.arange(1, 65),
    np.round(np.geomspace(1, 10_000_000, 500)).astype(int),
])).astype(float)
