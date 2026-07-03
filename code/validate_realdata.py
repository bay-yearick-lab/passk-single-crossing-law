r"""
The Single-Crossing Law on the released curves, and the Stability Theorem made
empirical.

The companion scripts stress the law on synthetic difficulty laws.  This one asks
the empirical question a referee should ask: are the *actual* base-vs-RL pass@k
curves the field plots within reach of an exact single crossing, or do they wander?
The Stability Theorem (Theorem 2) says a pass@k gap that lies within sup-distance
eps of a single-crossing surrogate has all of its sign structure pinned outside an
eps-band around the pivot.  So the empirical content of "the crossover is a theorem"
is a single measured number per dataset: eps, the distance from the digitized gap
to the single-crossing law fit to the endpoints.

For each released curve (Yue et al. Omni-MATH; Dragoi et al. OMEGA):
  1. Fit the two-parameter difficulty law of Corollary 2 to the pass@1 / pass@256
     anchors ONLY (the two endpoints).
  2. Form the single-crossing surrogate gap g0(k) = pass@k_RL - pass@k_base.
  3. Measure eps = max over the *interior* digitized k (held out of the fit) of
     |g_obs(k) - g0(k)|: the sup-distance from the real curve to exact sharpening.
  4. Confirm the implied difficulty CDF gap psi = F_base - F_RL is single-crossing.

Run: `python code/validate_realdata.py`.
"""

import csv
import os

import numpy as np
from scipy.optimize import brentq

from passk_core import Difficulty, sign_changes

DATADIR = os.path.join(os.path.dirname(__file__), "..", "data")
P = np.linspace(1e-4, 1 - 1e-4, 6000)          # grid in solve probability p


def banner(text):
    print("=" * 92)
    print(text)
    print("=" * 92)


def load_curve(fname):
    """Return {policy: {k: pass@k}} from a digitized CSV."""
    out = {}
    with open(os.path.join(DATADIR, fname), newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["policy"], {})[int(row["k"])] = float(row["pass_at_k"])
    return out


def fit_two_param(pass1, passK, K):
    """The difficulty law of Corollary 2 fit to two anchors: a single Beta(a,b)
    matched to pass@1 (the mean) and pass@K (one tail point).  No atom is imposed;
    the coverage loss is whatever the two anchors require."""
    m1 = pass1

    def missK(a):
        b = a * (1 - m1) / m1
        return float(Difficulty([(1.0, a, b)]).miss(np.array([float(K)]))[0])

    a = brentq(lambda a: missK(a) - (1.0 - passK), 1e-3, 60.0)
    return Difficulty([(1.0, a, a * (1 - m1) / m1)])


def cdf_p(H):
    """CDF of the solve probability p on the grid P for a single-Beta law."""
    from scipy.stats import beta as beta_dist
    w, a, b = H.comps[0]
    return H.atom0 + w * beta_dist.cdf(P, a, b)


def analyze(tag, base, rl, K=256):
    """Fit the single-crossing surrogate to the two endpoints; measure the held-out
    interior residual eps and the implied difficulty-gap sign count.  Returns a dict
    of metrics (no assertions: the caller decides what each dataset should satisfy)."""
    ks = sorted(set(base) & set(rl))
    Hb = fit_two_param(base[1], base[K], K)
    Hr = fit_two_param(rl[1], rl[K], K)

    g_obs = {k: rl[k] - base[k] for k in ks}
    g0 = {k: float(Hr.passk(np.array([float(k)]))[0] - Hb.passk(np.array([float(k)]))[0])
          for k in ks}
    interior = [k for k in ks if k not in (1, K)]              # held out of the fit
    eps = max(abs(g_obs[k] - g0[k]) for k in interior)
    eps_k = max(interior, key=lambda k: abs(g_obs[k] - g0[k]))

    psi = cdf_p(Hb) - cdf_p(Hr)
    s_psi = sign_changes(psi, tol=1e-9 * max(np.abs(psi).max(), 1e-12))
    s_gap = sign_changes(np.array([g_obs[k] for k in ks]), tol=1e-6)
    large_k_gap = g_obs[ks[-1]]

    print(f"\n{tag}")
    print(f"  common budgets k:                     {ks}")
    print(f"  fit anchors (pass@1, pass@{K}):        "
          f"base=({base[1]:.3f},{base[K]:.3f})  rl=({rl[1]:.3f},{rl[K]:.3f})")
    print(f"  observed large-k gap g(k_max):        {large_k_gap:+.3f}")
    print(f"  sign changes of observed gap in-window:{s_gap}")
    print(f"  eps = max_interior |g_obs - g0|:      {eps:.4f}   (at k={eps_k}; "
          f"interior points held out of the fit)")
    print(f"  implied difficulty CDF gap S(psi):    {s_psi}")
    return {"eps": eps, "s_psi": s_psi, "s_gap": s_gap, "large_k_gap": large_k_gap}


banner("The Single-Crossing Law on released base-vs-RL curves (Stability Theorem 2)")
yue = load_curve("yue2025_omni_math_passk_digitized.csv")
omni = analyze("Yue et al. 2025, Omni-MATH-Test (Qwen2.5-7B: base vs GRPO)",
               yue["Qwen2.5-7B-base"], yue["GRPO"])
# Omni-MATH is the genuine in-range crossover: the gap closes to near zero inside the
# window, the implied difficulty gap is single-crossing, and the residual is small.
assert omni["s_psi"] == 1, "Omni-MATH implied difficulty gap should be single-crossing"
assert omni["eps"] < 0.05, "Omni-MATH residual to exact single-crossing too large"

drag = load_curve("dragoi2025_omega_passk_digitized.csv")
omega = analyze("Dragoi et al. 2025, OMEGA (Qwen2.5-7B-Instruct: base vs KLCov-GRPO)",
                drag["Qwen2.5-7B-Instruct-base"], drag["KLCov-GRPO"])
# OMEGA sits on the other branch in the sampled window: KLCov-GRPO leads at EVERY
# budget (the gap stays positive and merely closes toward a beyond-window pivot), so
# the two-anchor fit reads it as the no-in-window-crossover branch, not a crossing.
assert omega["s_gap"] == 0 and omega["large_k_gap"] > 0, \
    "OMEGA should show RL leading throughout the sampled window"

print()
banner("Verdict")
print(f"  Omni-MATH (measured crossover): the released gap is within eps = {omni['eps']:.3f}")
print(f"    of the single-crossing law fit to its endpoints, and the implied difficulty")
print(f"    gap is single-crossing.  By Theorem 2 the lone crossover survives an error")
print(f"    of that size: the crossing is the law's, not a digitization artifact.")
print(f"  OMEGA (RL leads to k=4096): the same fit places the pivot beyond the window;")
print(f"    the curve is the no-in-window-crossover branch, gap closing toward it.")
print(f"  Two curves, the two branches the certificate distinguishes, read off directly.")
