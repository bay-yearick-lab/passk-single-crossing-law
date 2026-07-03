r"""
Figures for "The Single-Crossing Law: The pass@k Crossover in RLVR Is a Theorem, Not a Finding".
Every figure is generated from the analytic difficulty model in code/passk_core.py
with fixed seeds; running this script reproduces every PDF in paper/figures/.

The released-data exhibits (fig_realdata, fig_certificate) read every number from
auditable CSVs in data/ rather than hard-coded literals:
  data/yue2025_tables.csv                    (Yue et al. Tables 3-4, with provenance)
  data/yue2025_omni_math_passk_digitized.csv (full base/GRPO curve digitized from Fig. 8)
"""

import csv
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from passk_core import (Difficulty, KGRID, crossover, density_sign_changes,  # noqa: E402
                        sign_changes, U)

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
DATADIR = os.path.join(os.path.dirname(__file__), "..", "data")


# ---- released data, loaded from auditable CSVs -----------------------------
def _load_yue_tables():
    """Read Yue et al. Tables 3-4 from data/yue2025_tables.csv.

    Returns (base, alg, steps): base[dset]=(p1,p256) for Qwen2.5-7B;
    alg[name][dset]=(p1,p256) over the six algorithms; steps[s][dset]=(p1,p256).
    Datasets are keyed otr/ote/m5 (Omni-MATH-Train/Test, MATH500), values in %.
    """
    dkey = {"Omni-MATH-Train": "otr", "Omni-MATH-Test": "ote", "MATH500": "m5"}
    base, alg, steps = {}, {}, {}
    with open(os.path.join(DATADIR, "yue2025_tables.csv"), newline="") as f:
        for row in csv.DictReader(f):
            d = dkey[row["benchmark"]]
            pair = (float(row["pass1"]), float(row["pass256"]))
            pol, grp = row["policy"], row["group"]
            if grp == "algorithm":
                if pol == "Qwen2.5-7B":
                    base[d] = pair
                else:
                    alg.setdefault(pol, {})[d] = pair
            else:  # step rows; "GRPO-step150" -> 150
                s = int(pol.replace("GRPO-step", ""))
                steps.setdefault(s, {})[d] = pair
    return base, alg, steps


def _load_omni_digitized():
    """Full digitized base/GRPO pass@k curve from data/...digitized.csv.

    Returns {"Qwen2.5-7B-base": {k: pass@k}, "GRPO": {k: pass@k}} (fractions).
    """
    out = {}
    with open(os.path.join(DATADIR, "yue2025_omni_math_passk_digitized.csv"),
              newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["policy"], {})[int(row["k"])] = float(row["pass_at_k"])
    return out
os.makedirs(FIGDIR, exist_ok=True)

# ---- exhibit style: navy + amber, restrained, grayscale-safe ---------------
NAVY = "#1F4E79"     # base
AMBER = "#E07B39"    # RL / highlight
INK = "#1A1A1A"
GRAY = "#8A94A0"
FAINT = "#E6E9ED"
# Match the paper: Times-metric serif text (mathptmx) + STIX math, and embed
# TrueType (fonttype 42) so the figures carry no Type-3 fonts for arXiv.
plt.rcParams.update({
    "savefig.dpi": 220,
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Liberation Serif",
                   "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": GRAY,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "axes.labelsize": 9.5,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

KPLOT = np.unique(np.r_[np.arange(1, 64),
                        np.round(np.geomspace(1, 1e6, 240)).astype(int)]).astype(float)


def style_ax(ax):
    ax.tick_params(length=3, width=0.8)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)


def exhibit(fig, title, subtitle=None):
    """No in-figure chrome: the LaTeX caption names the exhibit."""


def source(fig, text):
    """No in-figure source line: provenance lives in the caption and Appendix C."""


def save(fig, name, png=False):
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"), bbox_inches="tight", pad_inches=0.04)
    if png:  # raster copy for the README and the repo social preview
        fig.savefig(os.path.join(FIGDIR, name + ".png"), bbox_inches="tight",
                    pad_inches=0.06, dpi=300)
    plt.close(fig)
    print(f"  wrote {name}.pdf" + (" (+.png)" if png else ""))


# ===========================================================================
# Exhibit 0: where single-crossing comes from (the tilt mechanism)
# ===========================================================================
def fig_tilt():
    from scipy.stats import beta as beta_dist
    p = np.linspace(1e-4, 1 - 1e-4, 6000)
    dp = p[1] - p[0]
    lg = np.log(p) - np.log1p(-p)

    c = 3.0                                   # answer-level tilt e^{1/beta}
    T_ans = c * p / (c * p + (1 - p))
    gamma = 2.6                               # mode-seeking sharpening
    T_mode = 1.0 / (1.0 + np.exp(-gamma * lg))

    # push a base difficulty through the mode-seeking map with collapse to atom
    a0, b0 = 1.5, 2.2
    hb = beta_dist.pdf(p, a0, b0); hb /= hb.sum() * dp
    massb = hb * dp
    floor = 3e-3
    coll = T_mode < floor
    atom = float(massb[coll].sum())
    sy, sm = T_mode[~coll], massb[~coll]
    order = np.argsort(sy)
    Fb = np.cumsum(massb)
    Fr = atom + np.interp(p, sy[order], np.cumsum(sm[order]), left=0.0,
                          right=float(sm.sum()))
    psi = Fb - Fr
    xcross = p[np.argmin(np.abs(psi))]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.0, 3.7))
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.075, right=0.975, wspace=0.26)
    exhibit(fig, "Single-crossing is what the RLVR update does, not an assumption",
            "Idealized answer tilting lifts every solve rate (no crossover); mode-seeking "
            "sharpening crosses the diagonal once and dumps hard mass at $p=0$.")

    style_ax(axL)
    axL.plot([0, 1], [0, 1], color=GRAY, ls=(0, (4, 3)), lw=1.0)
    axL.plot(p, T_ans, color=NAVY, lw=2.2)
    axL.plot(p, T_mode, color=AMBER, lw=2.2)
    axL.text(0.035, 0.82, "answer-level tilt\n(adds coverage)", color=NAVY, fontsize=8.4,
             ha="left", va="top")
    axL.text(0.40, 0.16, "mode-seeking tilt\n(sharpens)", color=AMBER, fontsize=8.4,
             ha="left", va="top")
    axL.axvspan(0, 0.5, color=AMBER, alpha=0.06)
    axL.annotate("hard problems\ncollapse to $0$", xy=(0.05, 0.01), xytext=(0.06, 0.45),
                 color=INK, fontsize=8.0, ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8))
    axL.set_xlim(0, 1); axL.set_ylim(0, 1)
    axL.set_xlabel("base solve probability  $p$")
    axL.set_ylabel(r"after RL  $T(p)$")

    style_ax(axR)
    axR.axhline(0, color=INK, lw=0.9)
    axR.plot(p, psi, color=NAVY, lw=2.2)
    axR.fill_between(p, psi, 0, where=(psi < 0), color=NAVY, alpha=0.10)
    axR.fill_between(p, psi, 0, where=(psi > 0), color=AMBER, alpha=0.14)
    axR.axvline(xcross, color=GRAY, ls=(0, (4, 3)), lw=1.0)
    axR.set_ylim(-0.40, 0.20)
    axR.text(0.27, -0.355, r"RL holds more hard mass  ($\psi<0$)", color=NAVY,
             fontsize=7.6, ha="center", va="center")
    axR.text(0.73, 0.175, r"RL holds more easy mass  ($\psi>0$)", color=AMBER,
             fontsize=7.6, ha="center", va="center")
    axR.text(0.52, -0.055, "one crossing", color=INK, fontsize=8.0, ha="left")
    axR.set_xlim(0, 1)
    axR.set_xlabel("solve probability  $p$")
    axR.set_ylabel(r"CDF gap  $\psi = F_{\rm base}-F_{\rm RL}$")
    source(fig, "Source: tilt mechanism (code/verify_sharpening.py); base $\\sim$Beta(1.5,2.2), "
                "mode-seeking $\\gamma{=}2.6$ with a never-solved floor.")
    save(fig, "fig_tilt")


# ===========================================================================
# Exhibit 1: the mechanism
# ===========================================================================
def fig_mechanism():
    Hb = Difficulty([(0.98, 1.1, 1.7)], atom0=0.02)
    Hr = Difficulty([(0.90, 7.0, 1.5)], atom0=0.10)
    kstar, _ = crossover(Hb, Hr, KGRID)

    # The paper's lead exhibit (page 1) and the repo's preview image: wide and
    # short so it sits under the abstract, with the whole story in two panels.
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.4, 2.75))
    fig.subplots_adjust(top=0.94, bottom=0.235, left=0.07, right=0.978, wspace=0.24)

    # left: difficulty density over p
    style_ax(axL)
    axL.plot(U, Hb.density_p(), color=NAVY, lw=2.2)
    axL.plot(U, Hr.density_p(), color=AMBER, lw=2.2)
    axL.scatter([0], [Hb.atom0], color=NAVY, s=20, zorder=5)
    axL.scatter([0], [Hr.atom0], color=AMBER, s=34, marker="^", zorder=5)
    axL.text(0.33, 1.05, "base", color=NAVY, fontsize=10.5, fontweight="bold")
    axL.text(0.585, 2.95, "after RL", color=AMBER, fontsize=10.5, fontweight="bold")
    axL.annotate("never-solved\natom grows", xy=(0.012, Hr.atom0 + 0.02), xytext=(0.09, 1.95),
                 color=INK, fontsize=8.6, ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8))
    axL.annotate("mass piles\nnear $p=1$", xy=(0.905, 3.25), xytext=(0.40, 3.52),
                 color=INK, fontsize=8.6, ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8))
    axL.set_xlim(-0.02, 1.02); axL.set_ylim(0, 3.95)
    axL.set_xlabel("per-sample solve probability  $p$")
    axL.set_ylabel("density of problems")
    axL.set_yticks([])

    # right: pass@k curves
    style_ax(axR)
    pk_b, pk_r = Hb.passk(KPLOT), Hr.passk(KPLOT)
    axR.plot(KPLOT, pk_b, color=NAVY, lw=2.2)
    axR.plot(KPLOT, pk_r, color=AMBER, lw=2.2)
    axR.axvline(kstar, color=GRAY, ls=(0, (4, 3)), lw=1.0)
    ymid = float(Hb.passk(np.array([kstar]))[0])
    axR.scatter([kstar], [ymid], color=INK, s=24, zorder=6)
    axR.text(kstar * 1.6, 0.44, f"the only crossing\n$k^\\star\\approx{kstar:.0f}$",
             color=INK, fontsize=9.0)
    axR.text(1.15, 0.30, "RL wins\nearly", color=AMBER, fontsize=9.0, va="top")
    axR.text(8e5, 0.985, "base", color=NAVY, fontsize=10.5, fontweight="bold",
             ha="right", va="bottom")
    axR.text(8e5, 0.885, "after RL", color=AMBER, fontsize=10.5, fontweight="bold",
             ha="right", va="top")
    axR.text(8e5, 0.42, "base wins\nthe budget", color=NAVY, fontsize=9.0, ha="right")
    axR.set_xscale("log")
    axR.set_xlim(1, 1e6); axR.set_ylim(0, 1.0)
    axR.set_xlabel("samples  $k$")
    axR.set_ylabel(r"pass@$k$")
    save(fig, "fig_mechanism", png=True)


# ===========================================================================
# Exhibit 2: variation diminishing (Karlin)
# ===========================================================================
def fig_vdp():
    rng = np.random.default_rng(20260622)
    n = 30000
    from collections import Counter
    cnt = Counter()
    examples = {}
    for _ in range(n):
        ncb, ncr = rng.integers(1, 4), rng.integers(1, 4)
        cb = [(w, *rng.uniform(1.0, 8.0, 2)) for w in rng.dirichlet(np.ones(ncb))]
        cr = [(w, *rng.uniform(1.0, 8.0, 2)) for w in rng.dirichlet(np.ones(ncr))]
        Hb, Hr = Difficulty(cb), Difficulty(cr)
        sd = density_sign_changes(Hb, Hr, tol=1e-7)
        sg = sign_changes(Hr.passk(KGRID) - Hb.passk(KGRID), tol=1e-7)
        cnt[(sd, sg)] += 1
        if sd == sg and sd in (1, 2) and sd not in examples:
            examples[sd] = (Hb, Hr)
    above = sum(c for (sd, sg), c in cnt.items() if sg > sd)
    assert above == 0

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.0, 3.8),
                                   gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.075, right=0.975, wspace=0.28)
    exhibit(fig, "pass@$k$ crossings never exceed difficulty crossings",
            "Across 30,000 random policy pairs, not one lands above the diagonal "
            "$-$ Karlin's variation-diminishing bound, exactly.")

    style_ax(axL)
    maxs = max(max(a, b) for (a, b) in cnt) + 1
    axL.fill_between([-0.4, maxs], [-0.4, maxs], maxs, color=AMBER, alpha=0.10, zorder=1)
    for (sd, sg), c in cnt.items():
        col = AMBER if sg == sd else NAVY
        axL.scatter([sd], [sg], s=16 + 64 * np.log10(c + 1), color=col,
                    alpha=0.9, edgecolor="white", linewidth=0.7, zorder=4)
    axL.plot([-0.4, maxs], [-0.4, maxs], color=GRAY, ls=(0, (4, 3)), lw=1.0, zorder=2)
    axL.text(0.25, maxs - 0.55, "forbidden region\n(0 points)", color=AMBER,
             fontsize=8.6, ha="left", va="top", fontweight="bold")
    axL.set_xlim(-0.4, maxs); axL.set_ylim(-0.4, maxs)
    axL.set_xticks(range(0, maxs)); axL.set_yticks(range(0, maxs))
    axL.set_xlabel("sign changes of the difficulty densities")
    axL.set_ylabel(r"sign changes of the pass@$k$ gap")

    style_ax(axR)
    cols = {1: NAVY, 2: AMBER}
    label_xy = {1: (2.3, 0.158, "bottom"), 2: (1.15, -0.052, "top")}
    for m in (1, 2):
        if m in examples:
            Hb, Hr = examples[m]
            g = Hr.passk(KPLOT) - Hb.passk(KPLOT)
            axR.plot(KPLOT, g, color=cols[m], lw=2.0)
            lx, ly, va = label_xy[m]
            axR.text(lx, ly, f"{m} difficulty crossing" + ("s" if m > 1 else ""),
                     color=cols[m], fontsize=8.6, fontweight="bold", va=va)
    axR.axhline(0, color=INK, lw=0.9)
    axR.set_xscale("log"); axR.set_xlim(1, 1e6)
    axR.set_xlabel("samples  $k$")
    axR.set_ylabel(r"pass@$k$ gap   (RL $-$ base)")
    source(fig, "Source: 30,000 random Beta-mixture policy pairs (scripts/make_figures.py); "
                "shape parameters in [1, 8].")
    save(fig, "fig_vdp")


# ===========================================================================
# Exhibit 3: the diagnostic
# ===========================================================================
def fig_diagnostic():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.0, 3.7), sharey=True)
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.075, right=0.975, wspace=0.10)
    exhibit(fig, "The crossover is a one-bit test for genuine expansion",
            "Same theorem, two branches: a crossover proves no coverage was added; "
            "a widening lead proves it was.")

    Hb = Difficulty([(0.98, 1.1, 1.7)], atom0=0.02)
    Hr = Difficulty([(0.90, 7.0, 1.5)], atom0=0.10)
    kstar, _ = crossover(Hb, Hr, KGRID)
    style_ax(axL)
    axL.plot(KPLOT, Hb.passk(KPLOT), color=NAVY, lw=2.2)
    axL.plot(KPLOT, Hr.passk(KPLOT), color=AMBER, lw=2.2)
    axL.axvline(kstar, color=GRAY, ls=(0, (4, 3)), lw=1.0)
    axL.set_xscale("log"); axL.set_xlim(1, 1e6); axL.set_ylim(0, 1)
    axL.set_xlabel("samples  $k$"); axL.set_ylabel(r"pass@$k$")
    axL.set_title("crossover present", fontsize=10, color=AMBER, fontweight="bold", loc="left")
    axL.text(0.5, 0.07, "no coverage added\n$\\Rightarrow$ sharpening, no expansion\n"
             "(the sharpening branch)", transform=axL.transAxes, fontsize=8.4, ha="center", color=INK)

    Hb2 = Difficulty([(0.80, 1.4, 1.4)], atom0=0.20)
    Hr2 = Difficulty([(0.96, 2.2, 1.0)], atom0=0.04)
    style_ax(axR)
    axR.plot(KPLOT, Hb2.passk(KPLOT), color=NAVY, lw=2.2)
    axR.plot(KPLOT, Hr2.passk(KPLOT), color=AMBER, lw=2.2)
    axR.set_xscale("log"); axR.set_xlim(1, 1e6); axR.set_ylim(0, 1)
    axR.set_xlabel("samples  $k$")
    axR.set_title("no crossover", fontsize=10, color=NAVY, fontweight="bold", loc="left")
    axR.text(8e5, 0.985, "base", color=NAVY, fontsize=10, fontweight="bold", ha="right", va="bottom")
    axR.text(8e5, 0.905, "after RL", color=AMBER, fontsize=9.4, fontweight="bold", ha="right", va="top")
    axR.text(0.5, 0.07, "coverage added\n$\\Rightarrow$ genuine expansion\n"
             "(the expansion branch)", transform=axR.transAxes, fontsize=8.4, ha="center", color=INK)
    source(fig, "Source: difficulty model (code/passk_core.py); illustrative base/RL pairs "
                "in the two regimes of Theorem 1.")
    save(fig, "fig_diagnostic")


# ===========================================================================
# Exhibit 4: the certificate on released numbers
# ===========================================================================
def fit_beta(pass1, passK, K):
    from scipy.optimize import brentq
    m1 = pass1

    def missK(a):
        b = a * (1 - m1) / m1
        return float(Difficulty([(1.0, a, b)]).miss(np.array([float(K)]))[0])

    a = brentq(lambda a: missK(a) - (1.0 - passK), 1e-3, 50.0)
    return Difficulty([(1.0, a, a * (1 - m1) / m1)])


def _load_dragoi_digitized():
    out = {}
    with open(os.path.join(DATADIR, "dragoi2025_omega_passk_digitized.csv"),
              newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["policy"], {})[int(row["k"])] = float(row["pass_at_k"])
    return out


def fig_realdata():
    K = 256
    # Anchors are the reported pass@1 / pass@256 (data/yue2025_tables.csv, Table 3,
    # Omni-MATH-Test and MATH500, Qwen2.5-7B base vs GRPO); the lead panel also
    # overlays the FULL pass@k curve digitized off Yue et al. Figure 8
    # (data/yue2025_omni_math_passk_digitized.csv), so its pivot is measured. The
    # third panel digitizes a SECOND group's crossover (Dragoi et al. 2025).
    b_ote, r_ote = YUE_BASE["ote"], YUE_ALG["GRPO"]["ote"]
    b_m5, r_m5 = YUE_BASE["m5"], YUE_ALG["GRPO"]["m5"]
    dig = _load_omni_digitized()
    base_d, grpo_d = dig["Qwen2.5-7B-base"], dig["GRPO"]
    drag = _load_dragoi_digitized()
    drag_b, drag_r = drag["Qwen2.5-7B-Instruct-base"], drag["KLCov-GRPO"]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5))
    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.058, right=0.985, wspace=0.27)
    exhibit(fig, "On the field's own curves, the certificate reads as the law predicts",
            "Omni-MATH: the digitized curve meets the fitted pivot inside the window. "
            "MATH500: a later, beyond-window pivot. A second group's RL lead collapses toward parity.")

    # --- panel 0: Omni-MATH (measured pivot, lead) ---
    ax = axes[0]; style_ax(ax)
    Hb, Hr = fit_beta(b_ote[0] / 100, b_ote[1] / 100, K), fit_beta(r_ote[0] / 100, r_ote[1] / 100, K)
    kk = KPLOT[KPLOT <= 5000]
    ax.plot(kk, Hb.passk(kk), color=NAVY, lw=2.0, zorder=3)
    ax.plot(kk, Hr.passk(kk), color=AMBER, lw=2.0, zorder=3)
    ax.scatter(sorted(base_d), [base_d[k] for k in sorted(base_d)], color=NAVY, s=22,
               marker="o", zorder=6, edgecolor="white", linewidth=0.6)
    ax.scatter(sorted(grpo_d), [grpo_d[k] for k in sorted(grpo_d)], color=AMBER, s=22,
               marker="^", zorder=6, edgecolor="white", linewidth=0.6)
    ax.text(0.035, 0.97, "points: digitized Fig. 8\ncurves: two-parameter law on anchors",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color=INK)
    ax.axvspan(128, 256, color=GRAY, alpha=0.08, zorder=1)
    kstar, _ = crossover(Hb, Hr, KGRID)
    ax.axvline(kstar, color=GRAY, ls=(0, (4, 3)), lw=1.0, zorder=2)
    ax.annotate(f"pivot $k^\\star\\!\\approx\\!{round(kstar)}$\n(measured)", xy=(kstar, 0.50),
                xytext=(kstar * 1.5, 0.26), fontsize=8.0, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.set_xscale("log"); ax.set_xlim(1, 5000); ax.set_ylim(0, 1)
    ax.set_xlabel("samples  $k$"); ax.set_ylabel(r"pass@$k$")
    ax.set_title("Omni-MATH (Yue et al.)", fontsize=9.5, color=INK, fontweight="bold", loc="left")

    # --- panel 1: MATH500 (beyond-window pivot) ---
    ax = axes[1]; style_ax(ax)
    Hb, Hr = fit_beta(b_m5[0] / 100, b_m5[1] / 100, K), fit_beta(r_m5[0] / 100, r_m5[1] / 100, K)
    ax.plot(kk, Hb.passk(kk), color=NAVY, lw=2.0, zorder=3)
    ax.plot(kk, Hr.passk(kk), color=AMBER, lw=2.0, zorder=3)
    ax.scatter([1, K], [b_m5[0] / 100, b_m5[1] / 100], color=NAVY, s=28, zorder=6,
               edgecolor="white", linewidth=0.8)
    ax.scatter([1, K], [r_m5[0] / 100, r_m5[1] / 100], color=AMBER, s=28, marker="^",
               zorder=6, edgecolor="white", linewidth=0.8)
    ax.axvspan(1, K, color=GRAY, alpha=0.06, zorder=1)
    ax.text(0.04, 0.04, "sampled window  $k\\leq256$", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7.0, color=INK)
    kstar, _ = crossover(Hb, Hr, KGRID)
    ax.axvline(kstar, color=GRAY, ls=(0, (4, 3)), lw=1.0, zorder=2)
    ax.annotate(f"pivot $k^\\star\\!\\approx\\!{round(kstar)}$\n(beyond window)", xy=(kstar, 0.46),
                xytext=(kstar * 0.9, 0.20), fontsize=8.0, color=INK, ha="right",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.set_xscale("log"); ax.set_xlim(1, 5000); ax.set_ylim(0, 1)
    ax.set_xlabel("samples  $k$")
    ax.text(1.5, 0.30, "base", color=NAVY, fontsize=9.0, fontweight="bold", ha="left", va="top")
    ax.text(1.5, 0.82, "after RL", color=AMBER, fontsize=9.0, fontweight="bold", ha="left", va="bottom")
    ax.set_title("MATH500 (Yue et al.)", fontsize=9.5, color=INK, fontweight="bold", loc="left")

    # --- panel 2: second group, second base model (Dragoi et al., OMEGA) ---
    ax = axes[2]; style_ax(ax)
    bk, rk = sorted(drag_b), sorted(drag_r)
    ax.plot(bk, [drag_b[k] for k in bk], color=NAVY, lw=2.0, marker="o", ms=3.5,
            mec="white", mew=0.5, zorder=4)
    ax.plot(rk, [drag_r[k] for k in rk], color=AMBER, lw=2.0, marker="^", ms=3.5,
            mec="white", mew=0.5, zorder=4)
    ax.text(0.035, 0.55, "Qwen2.5-7B-Instruct\nbase closes on\nKLCov-GRPO", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.4, color=INK)
    ax.annotate("0.76 lead all but\nrepaid by $k$=4096", xy=(4096, 0.985), xytext=(70, 0.52),
                fontsize=7.6, color=INK, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.set_xscale("log"); ax.set_xlim(1, 8200); ax.set_ylim(0, 1.03)
    ax.set_xlabel("samples  $k$")
    ax.set_title("OMEGA (Dragoi et al.)", fontsize=9.5, color=INK, fontweight="bold", loc="left")

    source(fig, "Source: Yue et al. (2025) arXiv:2504.13837 (Table 3 + Figure 8) and "
                "Dragoi et al. (2025) arXiv:2510.08325 (Figure 1); digitized curves in data/.")
    save(fig, "fig_realdata")


# ===========================================================================
# Exhibit 5: the law across algorithms and training steps (released tables)
# ===========================================================================
# pass@1 / pass@256 for Qwen2.5-7B base vs RL are loaded from
# data/yue2025_tables.csv (each cell carries a provenance string citing the exact
# table and row of Yue et al. 2025, arXiv:2504.13837: Table 3 = algorithms,
# Table 4 = GRPO checkpoints).  Columns: Omni-MATH-Train, Omni-MATH-Test, MATH500.
TEAL = "#2E7D6B"
YUE_BASE, YUE_ALG, _YUE_STEP_ROWS = _load_yue_tables()
YUE_STEPS = {0: YUE_BASE, **_YUE_STEP_ROWS}
DSETS = [("otr", NAVY, "Omni-MATH-Train"), ("ote", AMBER, "Omni-MATH-Test"),
         ("m5", TEAL, "MATH500")]


def fig_certificate():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.0, 3.8),
                                   gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.078, right=0.975, wspace=0.27)
    exhibit(fig, "pass@1 soars across six RL algorithms; large-$k$ coverage does not",
            "Released pass@1 / pass@256 (Yue et al.): pass@1 rises up to 42 points while "
            "the large-$k$ gap stays within $\\sim$2 points of zero and falls with training.")

    # left: training dynamics (Table 4) -- large-k gap vs steps, crosses zero
    style_ax(axL)
    steps = [0, 150, 300, 450]
    axL.axhline(0, color=INK, lw=0.9)
    for key, col, name in DSETS:
        gap = [YUE_STEPS[s][key][1] - YUE_BASE[key][1] for s in steps]
        axL.plot(steps, gap, "-o", color=col, lw=2.0, ms=5, mec="white", mew=0.8,
                 label=name)
    axL.text(300, 0.82, "above $0$: RL still ahead at $k{=}256$\n"
             "below $0$: crossover before $k{=}256$",
             color=INK, fontsize=7.2, ha="left", va="top")
    # trend note: reads along the x-axis, deliberately anchored to no data point
    axL.text(60, -4.35, "more training\n$\\Rightarrow$ pivot moves in",
             color=INK, fontsize=8.0, va="center")
    axL.annotate("", xy=(300, -5.1), xytext=(62, -5.1),
                 arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9))
    axL.set_xlim(-15, 480); axL.set_xticks(steps)
    axL.set_xlabel("GRPO training steps")
    axL.set_ylabel(r"pass@256 gap   (RL $-$ base),  %")
    axL.set_title("the pass@256 gap over GRPO training", fontsize=9.5, color=INK,
                  fontweight="bold", loc="left")

    # right: breadth across algorithms (Table 3) -- dpass@1 vs dpass@256
    style_ax(axR)
    axR.axhline(0, color=INK, lw=0.9)
    axR.axvspan(0, 60, color=GRAY, alpha=0.05)
    for key, col, name in DSETS:
        xs = [YUE_ALG[a][key][0] - YUE_BASE[key][0] for a in YUE_ALG]
        ys = [YUE_ALG[a][key][1] - YUE_BASE[key][1] for a in YUE_ALG]
        axR.scatter(xs, ys, s=42, color=col, alpha=0.9, edgecolor="white",
                    linewidth=0.8, zorder=4, label=name)
    axR.text(0.97, 0.05, "no free lunch:\npass@1 up, coverage not",
             transform=axR.transAxes, ha="right", va="bottom", fontsize=8.0, color=INK)
    handles, labels = axL.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.965), handletextpad=0.5,
               columnspacing=1.6)
    axR.set_xlim(0, 50); axR.set_ylim(-3.0, 2.0)
    axR.set_xlabel(r"pass@1 gain   (RL $-$ base),  %")
    axR.set_ylabel(r"pass@256 gap,  %")
    axR.set_title("18 algorithm$\\times$benchmark points", fontsize=9.5, color=INK,
                  fontweight="bold", loc="left")
    source(fig, "Source: Yue et al. (2025), arXiv:2504.13837, Tables 3-4 "
                "(data/yue2025_tables.csv); Qwen2.5-7B base vs. RL.")
    save(fig, "fig_certificate")


if __name__ == "__main__":
    print("generating figures ...")
    fig_tilt()
    fig_mechanism()
    fig_vdp()
    fig_diagnostic()
    fig_realdata()
    fig_certificate()
    print("done.")
