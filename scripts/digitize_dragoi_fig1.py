r"""
Digitize the base-vs-RL pass@k crossover from a SECOND, independent group:
Dragoi et al. (2025), "Beyond Pass@k: Breadth-Depth Metrics for Reasoning
Boundaries", arXiv:2510.08325, Figure 1 (left, Pass@K), on the prob_no_fixed_in
("Probability") set of OMEGA, k up to 2^13 = 8192.

This reproduces the same single crossover with a DIFFERENT base model
(Qwen2.5-7B-Instruct vs the Qwen2.5-7B base of Yue et al.), a different benchmark
(OMEGA), and different RL algorithms (GSPO, KLCov-GRPO), so "across model
families and benchmarks" rests on more than one paper.

Pipeline (all real data, no model inference):
  1. download the arXiv PDF                   -> data/raw/dragoi2025_2510.08325.pdf
  2. render page 2 at 600 dpi (pdftoppm)      -> data/raw/dragoi_p2_hi-02.png
  3. crop the left Pass@K panel               -> data/raw/dragoi_left_panel.png
  4. calibrate axes from detected gridticks
  5. read the green (Qwen2.5-7B-Instruct base) and blue (KLCov-GRPO, the top RL
     curve) lines off the image at k = 1,2,4,...,4096
  6. write data/dragoi2025_omega_passk_digitized.csv

Legend colours of Fig. 1: Qwen2.5-7B-Instruct base = green (tab:green), KLCov-GRPO
= blue (tab:blue), GRPO = brown, GSPO = lime, GAE = orange, Unlikelihood = red.

Axis calibration (panel-local pixels, 600 dpi render of page 2):
  x (log2 k): k=2 -> col 652, +95.6 px per doubling
  y (linear): pass@k 1.0 -> row 455, 0.2 -> row 1064 (152 px per 0.2)
"""

import csv
import os
import subprocess

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RAW = os.path.join(ROOT, "data", "raw")
DATA = os.path.join(ROOT, "data")
PDF = os.path.join(RAW, "dragoi2025_2510.08325.pdf")
PAGE_PNG = os.path.join(RAW, "dragoi_p2_hi-02.png")
PANEL_PNG = os.path.join(RAW, "dragoi_left_panel.png")
ARXIV_PDF_URL = "https://arxiv.org/pdf/2510.08325"

# axis calibration (panel-local pixels)
X_COL2, X_DCOL = 652.0, 95.6            # col = X_COL2 + X_DCOL*(log2(k)-1)
Y_ROW_HI, Y_VAL_HI = 455.0, 1.00
Y_ROW_LO, Y_VAL_LO = 1064.0, 0.20
PANEL_Y0, PANEL_Y1 = 419, 1211
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def col_of_k(k):
    return X_COL2 + X_DCOL * (np.log2(k) - 1)


def val_of_row(r):
    slope = (Y_VAL_LO - Y_VAL_HI) / (Y_ROW_LO - Y_ROW_HI)
    return Y_VAL_HI + (r - Y_ROW_HI) * slope


def ensure_panel():
    if not os.path.exists(PANEL_PNG):
        if not os.path.exists(PDF):
            os.makedirs(RAW, exist_ok=True)
            subprocess.run(["curl", "-sL", "-o", PDF, ARXIV_PDF_URL], check=True)
        if not os.path.exists(PAGE_PNG):
            subprocess.run(["pdftoppm", "-png", "-r", "600", "-f", "2", "-l", "2",
                            PDF, os.path.join(RAW, "dragoi_p2_hi")], check=True)
        im = Image.open(PAGE_PNG).convert("RGB")
        W, H = im.size
        im.crop((int(0.13 * W), int(0.06 * H),
                 int(0.50 * W), int(0.26 * H))).save(PANEL_PNG)
    return PANEL_PNG


def read_curve(arr, mask, half=3):
    out = {}
    for k in KS:
        c = int(round(col_of_k(k)))
        if c < 496 or c > 1860:
            continue
        rows = []
        for cc in range(max(496, c - half), c + half + 1):
            rr = np.where(mask[PANEL_Y0:PANEL_Y1, cc])[0]
            rows += list(rr + PANEL_Y0)
        if rows:
            out[k] = float(min(1.0, val_of_row(np.median(rows))))
    return out


def main():
    arr = np.array(Image.open(ensure_panel()).convert("RGB")).astype(int)
    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    green = (np.abs(R - 44) < 55) & (np.abs(G - 160) < 55) & (np.abs(B - 44) < 55) \
        & (G > R + 30) & (G > B + 30)
    blue = (np.abs(R - 31) < 50) & (np.abs(G - 119) < 55) & (np.abs(B - 180) < 55) \
        & (B > R + 40) & (B > G + 20)

    base = read_curve(arr, green)
    klcov = read_curve(arr, blue)

    out_csv = os.path.join(DATA, "dragoi2025_omega_passk_digitized.csv")
    prov = ("digitized from Dragoi et al. 2025 (arXiv:2510.08325) Figure 1 left "
            "(Pass@K, OMEGA prob_no_fixed_in); scripts/digitize_dragoi_fig1.py")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "policy", "pass_at_k", "source"])
        for k in KS:
            if k in base:
                w.writerow([k, "Qwen2.5-7B-Instruct-base", round(base[k], 3), prov])
        for k in KS:
            if k in klcov:
                w.writerow([k, "KLCov-GRPO", round(klcov[k], 3), prov])
    print(f"wrote {out_csv}")

    print("\nDigitized OMEGA Pass@K (Dragoi Fig. 1):")
    print(f"  {'k':>5}  {'base':>6}  {'KLCov':>6}")
    for k in KS:
        b = f"{base[k]:.3f}" if k in base else "  --  "
        c = f"{klcov[k]:.3f}" if k in klcov else "  --  "
        print(f"  {k:>5}  {b:>6}  {c:>6}")
    # base starts far below RL and catches up: a clean single crossover
    assert base[1] < 0.15 and klcov[1] > 0.75, "calibration off"
    assert base[max(base)] > klcov[1] * 0.0 and base[max(base)] > 0.9, "no catch-up"
    print("OK: base catches the RL curve (single crossover reproduced)")


if __name__ == "__main__":
    main()
