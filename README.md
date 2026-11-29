# The Single-Crossing Law

*The pass@k Crossover in RLVR Is a Theorem, Not a Finding*

Yong Yi Bay · Kathleen A. Yearick

[![tests](https://github.com/bay-yearick-lab/passk-single-crossing-law/actions/workflows/tests.yml/badge.svg)](https://github.com/bay-yearick-lab/passk-single-crossing-law/actions/workflows/tests.yml)

![Sharpening moves difficulty mass outward with a growing never-solved atom, and the induced base and RL pass@k curves cross exactly once, at the pivot k*.](paper/figures/fig_mechanism.png)

*The law in one exhibit. Left: RL piles solvable mass at p ≈ 1 and drops the rest
onto the never-solved atom, so the difficulty change crosses once. Right: the
induced pass@k curves then cross exactly once, at a closed-form pivot `k*`: RL
wins early, the base wins the budget.*

A short, self-contained note. RLVR raises a model's single-sample accuracy
`pass@1`, but the base model overtakes it at large sampling budgets: the `pass@k`
curves cross. The field argues over whether this proves RL only *sharpens* the
output distribution or whether RL can *expand* what the model can do. We show the
crossover is not a finding but a **theorem**.

**`pass@k` is the Laplace transform of difficulty.** Write a policy's difficulty
distribution as the law over problems of the per-sample solve probability `p`.
Then

```
miss@k = 1 - pass@k = E[(1-p)^k]
```

is exactly the *moment sequence* of the failure rate `1-p`, and in continuous `k`
the *Laplace transform* of difficulty in nats. Sharpening (moving solve-rate
mass toward 0 and 1) is a **single-crossing** change of this distribution. The
kernel `u^k` is strictly totally positive, so by **Karlin's variation-diminishing
property** the difference of two `pass@k` curves has no more sign changes than the
difference of their difficulty densities. Hence:

1. **Single-crossing law.** A sharpening that raises `pass@1` without adding
   coverage crosses the base curve **exactly once**, at a pivot
   `k* = [ (C_b - C_r) / (π0_R - π0_B) ]^(1/α)`.
2. **No free lunch.** No sharpening can dominate the base `pass@k` curve: buying
   `pass@1` by concentrating mass costs `pass@k`, and costs it exactly once.
3. **A certificate.** A crossover *proves* coverage was lost (mere sharpening);
   its absence *proves* coverage was added (genuine expansion). The two sides of
   the "does RL expand reasoning?" debate are the two branches of one theorem.

**Stable, not brittle.** The law does not need an exactly single-crossing input.
If the difficulty change is single-crossing only to within an error `ε` (the
sup-distance from the measured CDF gap to exact sharpening), the `pass@k` gap
stays single-crossing outside an `ε`-band around the pivot, with the same `ε` and no blow-up
in `k`. On the released Omni-MATH curves that distance is `ε ≈ 0.027`, so the lone
crossover is the law's, not a digitization artifact.

**Where single-crossing comes from.** It is not assumed; it is what the RLVR
update does. The idealized KL-optimal tilt of the *answer*, `p → cp/(cp+1−p)`,
would raise *every* solve rate and forbid a crossover; but mode-seeking sharpening
of *solutions*, `p → σ(γ·logit p)`, sends the rare correct paths it discards to a
never-solved atom, and that quantized coverage loss forces one crossing rather
than none or two. The law needs no uniform tilt: per-problem tilt strengths leave
it exact, and distractor thresholds scattered over a band dent it only inside the
band, priced by the same `ε`. The crossing also survives the metric actually
measured: within-problem correlation moves the pivot but never changes the
crossing count.

On the released numbers behind that debate (Yue et al. 2025, Qwen2.5-7B), the
math benchmarks that show a crossover and the tool-use settings that do not fall
on the predicted sides.

## Reproduce

Everything runs on a CPU in under a minute. No GPU.

```bash
make verify    # attack the theorem AND the mechanism numerically (0 violations)
make figures   # regenerate every figure (fixed seeds)
make all       # figures + compile paper/main.pdf
make arxiv     # assemble arXiv source under build/arxiv-source
```

The Python environment is pinned in `pyproject.toml` and installed with
`uv sync`. Seeds are fixed, so checks and figures are reproducible.

## Layout

```
code/passk_core.py          difficulty model + diagnose_passk: pass@k as a moment/Laplace transform
code/verify_vdp.py          seven tests that try to break the law (incl. the stability theorem)
code/verify_sharpening.py   the tilt mechanism: single-crossing is derived, not assumed
code/validate_realdata.py   the law on released curves: the stability residual eps on real data
scripts/make_figures.py     the six figures (tilt, mechanism, VDP, diagnostic, real data, certificate)
scripts/digitize_yue_fig8.py    digitizes the full Omni-MATH base-vs-GRPO curve from Yue et al. Fig. 8
scripts/digitize_dragoi_fig1.py digitizes a second group's base-vs-RL curve from Dragoi et al. Fig. 1
data/yue2025_tables.csv     Yue et al. Tables 3-4 (18 algorithm + 12 step cells) with per-row provenance
data/*_passk_digitized.csv  the digitized full pass@k curves (regenerated by the digitize_*.py scripts)
data/raw/                   the source PDFs the curves are read from (PNG renders are .gitignored)
paper/main.tex              the note
paper/references.bib        bibliography
paper/figures/              generated PDF figures
```

## Reusing the result

> Following Bay and Yearick, we report `pass@k` for both base and policy to large
> `k` and state the sign of the large-`k` gap: a crossover certifies a coverage
> loss (sharpening), its absence a coverage gain (expansion).

Part of an ongoing series of short notes on signal-efficiency laws for
reasoning models.

---

## Part of a series

This repository is one of **Closed-Form Laws for Reasoning and Agentic Models**, a coordinated
series by Yong Yi Bay and Kathleen A. Yearick. Each note turns a freshly-observed phenomenon in
LLM/RL systems into a law with a named order parameter, using one classical mathematical instrument.

- `passk-crossover`: why pass@k curves cross exactly once (single-crossing law)
- `agent-horizon`: long-horizon agent reliability as a criticality law
- `sampling-ceilings`: when more sampling hurts (the modal and correlation ceilings)
- `grpo-explained`: GRPO as a variance-stabilized REINFORCE
- `outcome-concentration`: why large networks train and generalize reliably
- `reasoning-half-life`: a discovery–corruption law for overthinking
- `effective-group-size-rlvr`: a GRPO group is a cluster sample
- `reward-normalization-fairness`: reward normalization as inequality aversion
- `gspo-trust-region`: GSPO as GRPO with a mean trust region
- `verifier-density`: verifier density as the order parameter of agentic RLVR
- `latent-collapse-power-iteration`: latent collapse is power iteration
- `rope-condition-number`: RoPE extrapolation as ill-posed super-resolution
- `moe-routing-collapse`: routing collapse as a Pólya-urn monopoly

Foundational notes: *Solve for the Hyperparameter, Skip the Search* (arXiv:2606.23575) and
*Machine Learning vs Deep Learning: The Generalization Problem* (arXiv:2403.01621).
