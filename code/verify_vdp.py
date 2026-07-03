r"""
Numerical stress test of the single-crossing (variation-diminishing) law for pass@k.

The law: with u = 1 - p the per-sample failure rate and H the difficulty
distribution, miss@k = E_H[u^k] is the moment sequence of H and, in continuous k,
the Laplace transform of difficulty in nats. The kernel u^k is strictly totally
positive, so for g(k) = pass@k_RL - pass@k_base = int u^k d(H_base - H_RL),
Karlin's variation-diminishing property gives S(g) <= S(H_base - H_RL): the pass@k
gap changes sign no more often than the difficulty densities do.

This script tries to break that. Run: `python code/verify_vdp.py`.
"""

import numpy as np

from passk_core import (Difficulty, KGRID, crossover, density_sign_changes,
                        diagnose_passk, pivot_formula, sign_changes)

RNG = np.random.default_rng(20260622)


def banner(text):
    print("=" * 92)
    print(text)
    print("=" * 92)


def summarize(tag, Hb, Hr):
    g = Hr.passk(KGRID) - Hb.passk(KGRID)
    sd = density_sign_changes(Hb, Hr)
    sg = sign_changes(g, tol=1e-10)
    print(f"{tag:44s} S(difficulty)={sd}  S(pass@k gap)={sg}  "
          f"dpass@1={Hr.pass1() - Hb.pass1():+.4f}  "
          f"dcoverage={Hr.coverage() - Hb.coverage():+.4f}")
    return sd, sg


banner("TEST 1  canonical sharpening: pass@1 up, coverage lost via the p=0 atom")
Hb = Difficulty([(0.98, 1.2, 1.6)], atom0=0.02)
Hr = Difficulty([(0.90, 2.8, 0.7)], atom0=0.10)
sd, sg = summarize("sharpening", Hb, Hr)
assert sd == 1 and sg == 1
assert Hr.pass1() > Hb.pass1() and Hr.coverage() < Hb.coverage()
print("  single-crossing difficulty + pass@1 up + coverage lost  =>  exactly one crossover.\n")


banner("TEST 2  30,000 random pairs: Karlin bound and the single-crossing claim")
n_trials = 30000
viol = single_cross = single_multi = exactly_one = 0
for _ in range(n_trials):
    a0, b0, a1, b1 = RNG.uniform(0.4, 4.5, 4)
    at0, at1 = RNG.uniform(0, 0.18, 2)
    Hb = Difficulty([(1 - at0, a0, b0)], atom0=at0)
    Hr = Difficulty([(1 - at1, a1, b1)], atom0=at1)
    sd = density_sign_changes(Hb, Hr)
    sg = sign_changes(Hr.passk(KGRID) - Hb.passk(KGRID), tol=1e-10)
    viol += sg > sd
    if sd == 1:
        single_cross += 1
        single_multi += sg > 1
        exactly_one += sg == 1
print(f"  Karlin-bound violations S(gap) > S(difficulty): {viol}   (must be 0)")
print(f"  single-crossing-difficulty cases: {single_cross}")
print(f"    of which >1 crossover: {single_multi}   (must be 0)")
print(f"    of which exactly 1 crossover: {exactly_one}")
assert viol == 0 and single_multi == 0
print("  the bound never fails; single-crossing difficulty never gives >1 crossover.\n")


banner("TEST 3  tightness: without single-crossing, pass@k can cross more than once")
found = None
for _ in range(200000):
    cb = [(w, *RNG.uniform(0.4, 9, 2)) for w in RNG.dirichlet(np.ones(3))]
    cr = [(w, *RNG.uniform(0.4, 9, 2)) for w in RNG.dirichlet(np.ones(3))]
    Hb, Hr = Difficulty(cb), Difficulty(cr)
    sg = sign_changes(Hr.passk(KGRID) - Hb.passk(KGRID), tol=1e-9)
    if sg >= 2 and sg <= density_sign_changes(Hb, Hr):
        found = (Hb, Hr)
        break
assert found is not None
sd, sg = summarize("multi-crossover", *found)
assert sg >= 2 and sd >= sg
print("  a second crossover requires a second difficulty crossing: the condition binds.\n")


banner("TEST 4  expansion: adding coverage removes the crossover (RL dominates all k)")
Hb = Difficulty([(0.80, 1.4, 1.4)], atom0=0.20)
Hr = Difficulty([(0.95, 2.0, 1.0)], atom0=0.05)
g = Hr.passk(KGRID) - Hb.passk(KGRID)
assert Hr.coverage() > Hb.coverage()
assert sign_changes(g, tol=1e-10) == 0 and np.all(g > -1e-9)
print(f"  dcoverage={Hr.coverage() - Hb.coverage():+.4f}  crossovers=0  RL ahead at every k.")
print("  absence of a crossover certifies coverage was added (expansion).\n")


banner("TEST 5  pivot formula  k* = [(C_b - C_r) / (pi0_R - pi0_B)]^(1/alpha)")
print(f"  {'alpha':>5} {'b_base':>6} {'b_RL':>5} {'pi0_b':>6} {'pi0_r':>6} "
      f"{'k*_true':>8} {'k*_pred':>8} {'ratio':>6}")
ratios = []
for a, bb, br, p0b, p0r in [(0.8, 2.0, 1.0, 0.01, 0.08), (0.8, 2.5, 1.2, 0.02, 0.10),
                            (1.2, 3.0, 1.5, 0.01, 0.06), (0.6, 1.8, 0.9, 0.02, 0.12),
                            (1.0, 2.2, 1.1, 0.005, 0.05)]:
    Hb = Difficulty([(1 - p0b, a, bb)], atom0=p0b)
    Hr = Difficulty([(1 - p0r, a, br)], atom0=p0r)
    kt, _ = crossover(Hb, Hr, KGRID)
    kp = pivot_formula(Hb, Hr)
    ratios.append(kp / kt)
    print(f"  {a:>5} {bb:>6} {br:>5} {p0b:>6} {p0r:>6} {kt:>8.1f} {kp:>8.1f} {kp / kt:>6.2f}")
ratios = np.array(ratios)
assert np.all((ratios > 0.5) & (ratios < 2.0))
print(f"  leading-order pivot tracks the true root within [{ratios.min():.2f}, {ratios.max():.2f}]x.\n")


banner("TEST 6  stability: approximate single-crossing stays single-crossing (Theorem 2)")
# g(k) = int u^k dnu(u) and the kernel u^k <= 1 on [0,1], so a signed difficulty
# perturbation eta with total variation ||eta||_TV = eps moves the pass@k gap by
#   |g(k) - g0(k)| = |int u^k d eta| <= ||eta||_TV = eps      (UNIFORMLY in k).
# An eps-approximate single-crossing difficulty change therefore gives a pass@k gap
# that agrees in sign with the single-crossing surrogate wherever |g0| > eps: any
# extra crossing is confined to the eps-band around the pivot.  (The equivalent
# CDF/sup-norm form uses rho_k(p)=k(1-p)^{k-1}, a probability density, for the same
# constant; the measure form is evaluated here because u^k <= 1 makes it exact at
# every k with no peaked-kernel quadrature.)
from passk_core import U as UGRID

DU = UGRID[1] - UGRID[0]
UK = UGRID[:, None] ** KGRID[None, :]                  # u^k, exact, in [0,1]
UK[~np.isfinite(UK)] = 0.0


def signed_measure(Hb, Hr):
    """nu = H_base - H_RL as point masses on the u-grid: interior density gap plus
    the never-solved atom at u=1 (p=0)."""
    nu = (Hb.density_u(UGRID) - Hr.density_u(UGRID)) * DU
    nu[-1] += Hb.atom0 - Hr.atom0                       # atom at u = 1
    return nu


# single-crossing surrogate from the canonical sharpening of Test 1
Hb0 = Difficulty([(0.98, 1.2, 1.6)], atom0=0.02)
Hr0 = Difficulty([(0.90, 2.8, 0.7)], atom0=0.10)
nu0 = signed_measure(Hb0, Hr0)
g0 = nu0 @ UK
assert sign_changes(g0, tol=1e-10) == 1, "surrogate is not single-crossing"

n_trials, max_dev_ratio, worst_extra = 5000, 0.0, 0
for _ in range(n_trials):
    eps = RNG.uniform(0.005, 0.05)
    # signed perturbation of the difficulty measure with total variation eps and
    # several interior sign changes (deliberately NOT single-crossing)
    w = RNG.standard_normal(UGRID.size)
    w[RNG.random(UGRID.size) > 0.05] = 0.0             # sparse signed spikes
    eta = eps * w / np.sum(np.abs(w))                  # ||eta||_TV = eps exactly
    g = (nu0 + eta) @ UK
    dev = np.max(np.abs(g - g0))
    max_dev_ratio = max(max_dev_ratio, dev / eps)      # must stay <= 1
    band = np.abs(g0) <= eps                            # eps-band around pivot
    worst_extra = max(worst_extra, sign_changes(g[~band], tol=1e-12))
print(f"  trials: {n_trials}")
print(f"  worst ||g - g0||_inf / eps:              {max_dev_ratio:.4f}   (must be <= 1)")
print(f"  most sign changes outside the eps-band:  {worst_extra}        (must be <= 1)")
assert max_dev_ratio <= 1.0 + 1e-9, "stability bound ||g-g0|| <= eps violated"
assert worst_extra <= 1, "an extra crossing escaped the eps-band around the pivot"
print("  perturbing difficulty by total variation eps moves pass@k by at most eps at")
print("  every k; the single crossing survives, only an eps-tall band can wobble.\n")


banner("TEST 7  diagnose_passk reads the branch from the curves alone")
kg = KGRID
checks = [
    ("sharpening",  Difficulty([(0.98, 1.2, 1.6)], atom0=0.02),
                    Difficulty([(0.90, 2.8, 0.7)], atom0=0.10)),
    ("expansion",   Difficulty([(0.80, 1.4, 1.4)], atom0=0.20),
                    Difficulty([(0.95, 2.0, 1.0)], atom0=0.05)),
]
for want, Hb, Hr in checks:
    d = diagnose_passk(kg, Hb.passk(kg), Hr.passk(kg))
    piv = f"{d['pivot']:.0f}" if d["pivot"] else "None"
    print(f"  {want:11s}: branch={d['branch']:11s}  pivot={piv:>6}  "
          f"large_k_gap={d['large_k_gap']:+.4f}")
    assert d["branch"] == want
print("  the one-bit certificate is a 30-second function on any released pass@k pair.\n")

print("ALL TESTS PASSED -- the single-crossing / variation-diminishing law holds.")
