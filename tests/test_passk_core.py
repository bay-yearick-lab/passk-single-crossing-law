"""Tests for code/passk_core.py against independent computations.

The closed forms are checked against direct quadrature, the asymptotic tail
against the actual large-k behaviour, the variation-diminishing law on random
Beta-mixture pairs, and the one-bit certificate on curves with a known branch.
"""

import numpy as np
import pytest
from scipy import integrate, stats

import passk_core as pc


def quad_miss(H, k):
    """miss@k = atom0 + sum_w w * integral (1-p)^k Beta(a,b)(p) dp, by quadrature."""
    total = H.atom0
    for w, a, b in H.comps:
        f = lambda p: (1.0 - p) ** k * stats.beta.pdf(p, a, b)
        total += w * integrate.quad(f, 0.0, 1.0, limit=200)[0]
    return total


CASES = [
    pc.Difficulty([(1.0, 0.7, 1.3)]),
    pc.Difficulty([(0.6, 2.0, 5.0), (0.3, 0.5, 0.8)], atom0=0.1),
    pc.Difficulty([(0.85, 1.5, 0.6)], atom0=0.15),
]


@pytest.mark.parametrize("H", CASES)
@pytest.mark.parametrize("k", [1, 2, 7, 32, 200])
def test_closed_form_miss_matches_quadrature(H, k):
    assert np.isclose(H.miss(k)[0], quad_miss(H, k), rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("H", CASES)
def test_pass_miss_pass1_coverage_are_consistent(H):
    k = pc.KGRID
    assert np.allclose(H.passk(k) + H.miss(k), 1.0)
    assert np.isclose(H.pass1(), H.passk(1)[0])
    # pass@k is nondecreasing in k and tends to coverage = 1 - atom0
    pk = H.passk(k)
    assert np.all(np.diff(pk) >= -1e-15)
    assert pk[-1] <= H.coverage() + 1e-12
    assert H.coverage() - pk[-1] < 1e-2


@pytest.mark.parametrize("w,a,b", [(1.0, 0.5, 1.0), (0.8, 1.2, 2.0), (0.9, 2.0, 0.7)])
def test_tail_constant_gives_power_law(w, a, b):
    H = pc.Difficulty([(w, a, b)], atom0=1.0 - w)
    C, alpha = H.tail_const()
    assert alpha == a
    # (miss@k - atom0) * k^a -> C, with relative error shrinking as k grows
    ks = np.array([1e2, 1e3, 1e4, 1e5])
    ratio = (H.miss(ks) - H.atom0) * ks ** a / C
    err = np.abs(ratio - 1.0)
    assert np.all(np.diff(err) < 0)
    assert err[-1] < 1e-3


def test_sign_changes_counts_and_ignores_zeros():
    assert pc.sign_changes(np.array([1.0, 2.0, 3.0])) == 0
    assert pc.sign_changes(np.array([1.0, -1.0])) == 1
    assert pc.sign_changes(np.array([1.0, 0.0, 0.0, -2.0, 3.0])) == 2
    assert pc.sign_changes(np.array([1e-15, -1e-15, 1.0])) == 0  # below tolerance


def test_variation_diminishing_on_random_pairs():
    # The law the paper proves: sign changes of the pass@k gap never exceed the
    # sign changes of the difficulty-density gap (kernel u^k is totally positive).
    rng = np.random.default_rng(0)
    for _ in range(40):
        def draw():
            n = rng.integers(1, 3)
            w = rng.dirichlet(np.ones(n)) * (1 - (atom := rng.uniform(0, 0.3)))
            return pc.Difficulty([(wi, rng.uniform(0.4, 4), rng.uniform(0.4, 4)) for wi in w], atom0=atom)
        Ha, Hb = draw(), draw()
        g = Ha.passk(pc.KGRID) - Hb.passk(pc.KGRID)
        dens = pc.density_sign_changes(Ha, Hb)
        # the atom at p = 0 adds one possible sign change at u = 1
        assert pc.sign_changes(g, tol=1e-10) <= dens + 1


def sharpened_pair():
    """Base keeps the long tail; RL is better at small k but never solves some problems."""
    base = pc.Difficulty([(1.0, 0.6, 1.2)])
    rl = pc.Difficulty([(0.88, 0.6, 0.25)], atom0=0.12)
    return base, rl


def test_crossover_root_is_where_the_curves_meet():
    base, rl = sharpened_pair()
    kstar, n = pc.crossover(base, rl, pc.KGRID)
    assert n == 1 and kstar is not None
    assert np.isclose(rl.miss(kstar)[0], base.miss(kstar)[0], atol=1e-9)
    assert rl.passk(1)[0] > base.passk(1)[0]          # RL leads at k = 1
    assert rl.passk(1e7)[0] < base.passk(1e7)[0]      # base leads at large k


def test_pivot_formula_approximates_the_crossover():
    base, rl = sharpened_pair()
    kstar, _ = pc.crossover(base, rl, pc.KGRID)
    approx = pc.pivot_formula(base, rl)
    assert approx is not None
    assert abs(np.log(approx) - np.log(kstar)) < np.log(2.0)   # same order of magnitude


@pytest.mark.parametrize("make,branch", [
    (lambda k: (0.5 + 0.0 * k, 0.5 + 0.2 * (1 - 1 / k)), "expansion"),
    (lambda k: (0.6 + 0.0 * k, 0.4 + 0.0 * k), "dominated"),
    (lambda k: (1 - k ** -0.5, 0.9 - 0.4 * k ** -0.5), "sharpening"),
    (lambda k: (0.5 + 0.0 * k, 0.5 + 0.1 * np.sin(np.log(k))), "non_single_crossing"),
])
def test_certificate_reads_the_branch(make, branch):
    k = np.geomspace(1, 1e4, 400)
    base, rl = make(k)
    out = pc.diagnose_passk(k, base, rl)
    assert out["branch"] == branch
    if branch == "sharpening":
        # g = 0.6 k^{-1/2} - 0.1 vanishes at k = 36
        assert abs(out["pivot"] - 36.0) / 36.0 < 0.02
