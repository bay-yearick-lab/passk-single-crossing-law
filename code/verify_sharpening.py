r"""
Where the single-crossing assumption comes from: the RLVR tilt mechanism.

The companion script `verify_vdp.py` *assumes* the difficulty change is
single-crossing (the density gap h_base - h_RL flips sign once on the interior,
the coverage loss living in the p=0 atom) and shows Karlin's variation-diminishing
property then forces exactly one pass@k crossover.  This script asks the prior
question -- *why is the change single-crossing?* -- and answers it from the
mechanism RLVR actually applies, with no single-crossing assumption anywhere.

Three claims, each an attempt to break the story:

  S1 (the puzzle).  The *answer-level* KL-regularized optimum is exponential
      tilting: a correct answer's mass is multiplied by c = e^{1/beta} > 1 and
      renormalized, so p -> c p / (c p + 1 - p).  This map has T(p) > p for every
      p in (0,1): it raises every solve rate, adds coverage, and can NEVER produce
      a crossover.  Idealized tilting predicts the opposite of what is observed.

  S2 (the mechanism).  Real RLVR is mode-seeking / entropy-collapsing: it sharpens
      the *solution* distribution, p -> sigma(gamma * logit p) with gamma > 1
      (multiply the log-odds), and the rare correct paths it removes on
      sub-threshold problems fall to the never-solved floor (collapse to the p=0
      atom).  Applied to an arbitrary unimodal base difficulty this induces a
      single-crossing change of difficulty -- derived, not assumed -- so pass@k
      crosses at most once, and exactly once when pass@1 rises and coverage falls.
      We sweep random bases and tilt strengths and try to find a violation.

  S3 (load-bearing).  The collapse-to-atom is what quantizes the coverage loss and
      kills the would-be second crossing.  Mode-seeking *without* collapse (the low
      tail leaks to small-but-positive p instead of to 0) can make the difficulty
      gap cross twice and pass@k cross twice.  So the mechanism, not the kernel
      alone, is doing the work.

Run: `python code/verify_sharpening.py`.
"""

import numpy as np
from scipy.special import betaln
from scipy.stats import beta as beta_dist

from passk_core import sign_changes

RNG = np.random.default_rng(20260623)

# Fixed grid on the open interval (0,1) of solve probabilities p.
NP = 4001
P = np.linspace(0.0, 1.0, NP + 2)[1:-1]
DP = P[1] - P[0]

# Compact log-spaced integer-ish k grid out to 1e7 for sign-change counting.
KK = np.unique(np.concatenate([
    np.arange(1, 65),
    np.round(np.geomspace(1, 10_000_000, 160)).astype(int),
])).astype(float)

# The mass locations P are fixed across all trials, so the moment kernel
# (1-p)^k can be built ONCE and every miss@k curve is a single matvec.
KERNEL = (1.0 - P)[:, None] ** KK[None, :]          # (NP, nk)
KERNEL[~np.isfinite(KERNEL)] = 0.0


def banner(text):
    print("=" * 92)
    print(text)
    print("=" * 92)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p) - np.log1p(-p)


def miss_curve(mass, atom):
    """miss@k on grid KK for a discrete difficulty (mass on P, plus p=0 atom)."""
    return atom + mass @ KERNEL


def beta_density_mass(a, b):
    """Base difficulty Beta(a,b) on p, returned as per-cell probability mass."""
    d = beta_dist.pdf(P, a, b)
    d[~np.isfinite(d)] = 0.0
    m = d * DP
    s = m.sum()
    return m / s if s > 0 else m


def pushforward(mass0, Tmap, floor):
    """Push base mass through map Tmap(P); image below `floor` collapses to the
    p=0 atom.  Returns (mass, atom) with total mass conserved."""
    y = Tmap(P)
    collapsed = (y < floor) | ~np.isfinite(y)
    atom = float(mass0[collapsed].sum())
    idx = np.clip(np.round((y[~collapsed] - P[0]) / DP).astype(int), 0, NP - 1)
    mass = np.zeros(NP)
    np.add.at(mass, idx, mass0[~collapsed])
    return mass, atom


def cdf_crossings(mass_b, mass_r, atom_r, lo=2e-3, hi=1 - 2e-3):
    """Sign changes of the CDF gap psi = F_base - F_RL on the interior.

    This is the robust single-crossing primitive.  By integration by parts,
        g(k) = pass@k_RL - pass@k_base = k * int_0^1 (1-p)^{k-1} psi(p) dp,
    an STP (moment) transform of psi, so S(g) <= S(psi).  'Sharpening' is exactly
    psi changing sign once: RL holds more low-p mass (the collapse atom makes
    F_RL > F_base near 0, psi<0) and more high-p mass (F_RL < F_base near 1,
    psi>0).  CDFs are monotone, so this count has no rebinning grain."""
    Fb = np.cumsum(mass_b)
    Fr = atom_r + np.cumsum(mass_r)         # atom at p=0 lifts F_RL everywhere
    psi = Fb - Fr
    m = (P > lo) & (P < hi)
    scale = max(psi[m].max(), -psi[m].min(), 1e-12)
    return sign_changes(psi[m], tol=1e-7 * scale)


# ---------------------------------------------------------------------------
banner("S1  the puzzle: answer-level tilting raises every solve rate (no crossover)")
for c in [1.5, 3.0, 8.0, 50.0]:
    T = c * P / (c * P + (1 - P))
    gap = T - P
    assert np.all(gap > -1e-12), "answer-level tilt should never lower p"
    print(f"  c=e^(1/beta)={c:5.1f}:  min(T(p)-p)={gap.min():+.2e}  "
          f"max={gap.max():+.3f}  =>  T(p) >= p everywhere, coverage cannot fall.")
print("  Idealized exponential tilting of the answer adds coverage; it forbids the")
print("  very crossover that is universally observed.  Something else is going on.\n")


# ---------------------------------------------------------------------------
banner("S2  the mechanism: mode-seeking sharpening induces single-crossing")
print("  map: p -> sigma(gamma * logit p), gamma>1, sub-floor image -> p=0 atom.")
print("  base: random Beta(a,b), unimodal AND U-shaped.  No single-crossing assumed.\n")

n_trials = 8000
floor = 1.0 / np.sqrt(KK.max())             # ~3e-4: below this, treated never-solved
viol_vdp = viol_multi = cdf_single = 0
sharp_cases = exactly_one = cross_in_grid = 0
for _ in range(n_trials):
    a, b = RNG.uniform(0.6, 5.0), RNG.uniform(0.6, 5.0)   # a,b<1 => U-shaped base
    gamma = RNG.uniform(1.3, 4.0)
    mass_b = beta_density_mass(a, b)
    mass_r, atom_r = pushforward(mass_b, lambda p: sigmoid(gamma * logit(p)), floor)
    pass1_b, pass1_r = float(mass_b @ P), float(mass_r @ P)
    cov_b, cov_r = 1.0, 1.0 - atom_r
    g = miss_curve(mass_b, 0.0) - miss_curve(mass_r, atom_r)     # pass@k_r - pass@k_b
    sg = sign_changes(g, tol=1e-10)
    sc = cdf_crossings(mass_b, mass_r, atom_r)
    viol_vdp += sg > sc
    viol_multi += sg > 1
    cdf_single += sc == 1
    if pass1_r > pass1_b and cov_r < cov_b:
        sharp_cases += 1
        if g[0] > 0 and g[-1] < 0:           # pivot lies inside the k-window
            cross_in_grid += 1
            exactly_one += sg == 1
print(f"  trials: {n_trials}")
print(f"  CDF gap (F_base - F_RL) single-crossing:        {cdf_single:5d} / {n_trials}")
print(f"  pass@k gap crosses MORE than once:              {viol_multi:5d}   (must be 0)")
print(f"  pass@k crossings exceed CDF-gap crossings:      {viol_vdp:5d}   (must be 0)")
print(f"  'sharpening' cases (pass@1 up & coverage down): {sharp_cases}")
print(f"    with pivot inside the k-window:               {cross_in_grid}")
print(f"    of those, pass@k crosses EXACTLY once:        {exactly_one}   "
      f"({100.0 * exactly_one / max(cross_in_grid, 1):.1f}%)")
assert viol_multi == 0, "mode-seeking sharpening produced >1 pass@k crossover"
assert viol_vdp == 0, "pass@k crossed more often than the CDF gap"
assert exactly_one == cross_in_grid, "a sharpening case failed to cross exactly once"
print("  mode-seeking sharpening with collapse => single-crossing, derived not assumed.\n")


# ---------------------------------------------------------------------------
banner("S3  load-bearing: remove the collapse and a second crossing can reappear")
# Same mode-seeking dilation, but sub-threshold mass leaks to a small-but-positive
# solve rate eps instead of collapsing to 0.  Coverage is preserved, the low tail
# re-enters the interior, and the gap can cross twice.
found = None
for _ in range(40000):
    a, b = RNG.uniform(1.0, 4.0), RNG.uniform(1.0, 4.0)
    gamma, eps = RNG.uniform(2.0, 6.0), RNG.uniform(2e-3, 3e-2)
    mass_b = beta_density_mass(a, b)
    Tmap = lambda p, g=gamma, e=eps: np.maximum(sigmoid(g * logit(p)), e)
    mass_r, atom_r = pushforward(mass_b, Tmap, floor=0.0)
    g = miss_curve(mass_b, 0.0) - miss_curve(mass_r, atom_r)
    sg = sign_changes(g, tol=1e-9)
    sc = cdf_crossings(mass_b, mass_r, atom_r)
    if sg >= 2 and sc >= 2:
        found = (a, b, gamma, eps, sc, sg)
        break
assert found is not None, "expected a 2-crossing leaky-sharpening example"
a, b, gamma, eps, sc, sg = found
print(f"  leaky sharpening Beta({a:.2f},{b:.2f}), gamma={gamma:.2f}, eps={eps:.4f}:")
print(f"    CDF-gap crossings = {sc},  pass@k crossings = {sg}")
print("  without the collapse-to-atom the coverage loss is not quantized, the low")
print("  tail re-enters the interior, and a second crossover becomes possible.")
print("  The single crossover is a property of the MECHANISM, not the kernel alone.\n")


# ---------------------------------------------------------------------------
banner("S4  robustness: within-problem correlation preserves the single crossing")
# Real pass@k is measured with positively-correlated same-problem samples, not the
# independent estimand.  Model k correlated trials by a beta-binomial with mean p
# and intra-class correlation rho: P(all k fail) = B(a, b+k)/B(a, b) with
# a = p(1-rho)/rho, b = (1-p)(1-rho)/rho.  rho=0 recovers (1-p)^k.  Correlation
# deflates the effective budget and moves the pivot, but the claim is that the
# SIGN structure -- hence the single crossing -- is unchanged.
def corr_kernel(rho):
    if rho <= 0:
        return KERNEL
    w = (1.0 - rho) / rho
    a = np.clip(P * w, 1e-6, None)[:, None]
    b = np.clip((1.0 - P) * w, 1e-6, None)[:, None]
    M = np.exp(betaln(a, b + KK[None, :]) - betaln(a, b))
    M[~np.isfinite(M)] = 0.0
    return M

n_trials = 3000
rhos = [0.0, 0.1, 0.3]
kernels = {r: corr_kernel(r) for r in rhos}
viol_corr = mismatch = sharp = 0
shift_seen = False
for _ in range(n_trials):
    a, b = RNG.uniform(1.0, 5.0), RNG.uniform(1.0, 5.0)
    gamma = RNG.uniform(1.3, 4.0)
    mass_b = beta_density_mass(a, b)
    mass_r, atom_r = pushforward(mass_b, lambda p: sigmoid(gamma * logit(p)), floor)
    if not (float(mass_r @ P) > float(mass_b @ P) and atom_r > 0):
        continue
    sharp += 1
    counts = {}
    for r in rhos:
        K = kernels[r]
        g = (mass_b @ K) - (mass_r @ K + atom_r)      # pass@k_r - pass@k_b
        counts[r] = sign_changes(g, tol=1e-10)
    viol_corr += any(counts[r] > 1 for r in rhos)
    mismatch += any(counts[r] != counts[0.0] for r in rhos)
print(f"  sharpening cases tested: {sharp}   (correlations rho in {rhos})")
print(f"  any rho giving >1 crossover:                 {viol_corr}   (must be 0)")
print(f"  crossing count differs from independent:     {mismatch}   (must be 0)")
assert viol_corr == 0 and mismatch == 0
print("  positive correlation preserves the crossing count exactly (only the pivot")
print("  moves): the single-crossing law survives the metric actually measured.\n")

# ---------------------------------------------------------------------------
banner("S5  heterogeneity: per-problem tilt strengths and scattered thresholds")
# Real RLVR does not apply one tilt to every problem.  Two heterogeneity axes:
#   (a) STRENGTHS.  Each problem gets its own gamma_q > 1, all sharing the
#       mode-seeking threshold 1/2.  Claim (Lemma 1, heterogeneous form): the
#       CDF gap is STILL single-crossing for any assignment of strengths,
#       because below the common threshold no mass moves up and above it none
#       moves down.  Derived, and attacked here numerically.
#   (b) THRESHOLDS.  Each problem sharpens around its own distractor point
#       t_q in a band [1/2-w, 1/2+w] (map: stretch log-odds about logit t_q).
#       Movement direction now disagrees inside the band, so psi may wiggle
#       there -- but ONLY there: psi <= 0 below the band and >= 0 above it.
#       The wiggle is a sup-norm-eps departure from a single-crossing
#       surrogate, so Theorem 2 confines any extra pass@k sign change to the
#       eps-band around the pivot.  Both halves are asserted.


def pushforward_points(mass0, y, floor):
    """Pushforward when each grid point has its own image y_i."""
    collapsed = (y < floor) | ~np.isfinite(y)
    atom = float(mass0[collapsed].sum())
    idx = np.clip(np.round((y[~collapsed] - P[0]) / DP).astype(int), 0, NP - 1)
    mass = np.zeros(NP)
    np.add.at(mass, idx, mass0[~collapsed])
    return mass, atom


# --- (a) heterogeneous strengths, common threshold --------------------------
n_het = 4000
het_single = het_multi = het_vdp = het_sharp = het_exact = het_window = 0
for _ in range(n_het):
    a, b = RNG.uniform(0.6, 5.0), RNG.uniform(0.6, 5.0)
    gam = RNG.uniform(1.2, 6.0, size=NP)          # every problem its own strength
    mass_b = beta_density_mass(a, b)
    mass_r, atom_r = pushforward_points(mass_b, sigmoid(gam * logit(P)), floor)
    g = miss_curve(mass_b, 0.0) - miss_curve(mass_r, atom_r)
    sg = sign_changes(g, tol=1e-10)
    sc = cdf_crossings(mass_b, mass_r, atom_r)
    het_single += sc == 1
    het_multi += sg > 1
    het_vdp += sg > sc
    if float(mass_r @ P) > float(mass_b @ P) and atom_r > 0:
        het_sharp += 1
        if g[0] > 0 and g[-1] < 0:
            het_window += 1
            het_exact += sg == 1
print(f"  (a) strengths gamma_q ~ U(1.2,6) iid per problem, threshold 1/2 common:")
print(f"      trials: {n_het};  CDF gap single-crossing: {het_single} / {n_het}")
print(f"      pass@k gap crosses more than once:         {het_multi}   (must be 0)")
print(f"      Karlin bound S(g) <= S(psi) violated:      {het_vdp}   (must be 0)")
print(f"      sharpening cases with pivot in-window:     {het_window}; "
      f"exactly one crossing: {het_exact}")
assert het_multi == 0 and het_vdp == 0 and het_exact == het_window
assert het_single == n_het, "a heterogeneous-strength trial broke single-crossing"

# --- (b) heterogeneous thresholds in a band ---------------------------------
n_jit = 2000
jit_escape = jit_stab = jit_band = jit_multi_g = 0
for _ in range(n_jit):
    a, b = RNG.uniform(0.8, 5.0), RNG.uniform(0.8, 5.0)
    w = RNG.uniform(0.03, 0.15)                   # threshold band half-width
    tq = RNG.uniform(0.5 - w, 0.5 + w, size=NP)   # per-problem distractor point
    gam = RNG.uniform(1.5, 5.0, size=NP)
    L = logit(tq)
    mass_b = beta_density_mass(a, b)
    mass_r, atom_r = pushforward_points(mass_b, sigmoid(gam * (logit(P) - L) + L),
                                        floor)
    Fb = np.cumsum(mass_b)
    Fr = atom_r + np.cumsum(mass_r)
    psi = Fb - Fr
    lo_m = (P > 2e-3) & (P < 0.5 - w - 2 * DP)
    hi_m = (P > 0.5 + w + 2 * DP) & (P < 1 - 2e-3)
    tol = 1e-7 * max(np.abs(psi).max(), 1e-12)
    jit_band += (psi[lo_m].max(initial=-np.inf) <= tol
                 and psi[hi_m].min(initial=np.inf) >= -tol)
    # single-crossing surrogate: psi outside the band, 0 inside; eps = band sup
    band = ~(lo_m | hi_m)
    psi0 = psi.copy()
    psi0[band] = 0.0
    eps = float(np.abs(psi[band]).max())
    # CDF-form transform of psi and psi0: g(k) = k * sum (1-p)^(k-1) psi dp
    W = (KK[None, :] * (1.0 - P)[:, None] ** (KK[None, :] - 1.0)) * DP
    g = psi @ W
    g0 = psi0 @ W
    jit_stab += float(np.abs(g - g0).max()) <= eps + 1e-9
    sg = sign_changes(g, tol=1e-10)
    jit_multi_g += sg > 1
    if sg > 1:                                    # extra crossings must sit in the
        s = np.sign(g)                            # eps-band around the pivot
        flips = np.nonzero(s[:-1] * s[1:] < 0)[0]
        jit_escape += bool((np.abs(g0[flips[1:]]) > eps + 1e-9).any())
print(f"  (b) thresholds t_q ~ U(1/2-w, 1/2+w), w in [0.03, 0.15], gamma_q iid:")
print(f"      trials: {n_jit};  psi confined (<=0 below band, >=0 above): "
      f"{jit_band} / {n_jit}   (must be all)")
print(f"      stability ||g-g0||_inf <= eps(band):       {jit_stab} / {n_jit}   "
      f"(must be all)")
print(f"      pass@k gap crosses more than once:         {jit_multi_g}")
print(f"      extra crossings escaping the eps-band:     {jit_escape}   (must be 0)")
assert jit_band == n_jit and jit_stab == n_jit and jit_escape == 0
print("  heterogeneous strengths leave the law exact; scattered thresholds dent it")
print("  only inside the band, exactly as the stability theorem prices.\n")



print("ALL TESTS PASSED -- single-crossing is what mode-seeking sharpening does.")
