r"""
Digitize the full base-vs-RL pass@k curve from Yue et al. (2025), arXiv:2504.13837,
Figure 8 (top row), Omni-MATH-Test (In Domain) panel, Qwen2.5-7B base vs GRPO.

Pipeline (all real data, no model inference):
  1. download the arXiv PDF                -> data/raw/yue2025_2504.13837.pdf
  2. render page 10 at 600 dpi (pdftoppm)  -> data/raw/yue_p10_hi-10.png
  3. crop the Omni-MATH-Test panel         -> data/raw/omni_test_panel.png
  4. calibrate axes from detected ticks
  5. read each curve off the image by colour at each k = 1,2,4,...,256
  6. write data/yue2025_omni_math_passk_digitized.csv

The legend colours of Figure 8 (top): Qwen2.5-7B base = teal, GRPO = salmon,
PPO = crimson, ReMax = orange, RLOO = grey, Reinforce++ = purple, DAPO = black.
Only the base (teal) and GRPO (salmon) curves are digitized here; both are the
pair plotted in fig_realdata.  Points where GRPO is fully occluded by the dense
RL bunch (k = 16, 32) are left blank in the CSV and interpolated only for display.

Axis calibration (panel-local pixels, 600 dpi render of page 10):
  x (log2 k): k=1 -> col 181, +102.25 px per doubling (k=256 -> col 999)
  y (linear): pass@k 0.7 -> row 314, 0.1 -> row 1066  (125.3 px per 0.1)
These were read off the tick marks (see scripts/_calibrate note in the report).
"""

import csv
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RAW = os.path.join(ROOT, "data", "raw")
DATA = os.path.join(ROOT, "data")
PDF = os.path.join(RAW, "yue2025_2504.13837.pdf")
PAGE_PNG = os.path.join(RAW, "yue_p10_hi-10.png")
PANEL_PNG = os.path.join(RAW, "omni_test_panel.png")
ARXIV_PDF_URL = "https://arxiv.org/pdf/2504.13837"

# --- axis calibration (panel-local pixels) ---------------------------------
K_COL0, K_DCOL = 181.0, 102.25          # col = K_COL0 + K_DCOL*log2(k)
Y_ROW_HI, Y_VAL_HI = 314.0, 0.70        # pass@k 0.70 at row 314
Y_ROW_LO, Y_VAL_LO = 1066.0, 0.10       # pass@k 0.10 at row 1066
PANEL_Y0, PANEL_Y1 = 60, 1088           # interior row range
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def col_of_k(k):
    return K_COL0 + K_DCOL * np.log2(k)


def val_of_row(r):
    slope = (Y_VAL_LO - Y_VAL_HI) / (Y_ROW_LO - Y_ROW_HI)
    return Y_VAL_HI + (r - Y_ROW_HI) * slope


def ensure_pdf():
    if not os.path.exists(PDF):
        os.makedirs(RAW, exist_ok=True)
        print(f"downloading {ARXIV_PDF_URL} ...")
        subprocess.run(["curl", "-sL", "-o", PDF, ARXIV_PDF_URL], check=True)
    return PDF


def ensure_page_png():
    if not os.path.exists(PAGE_PNG):
        ensure_pdf()
        print("rendering page 10 at 600 dpi ...")
        subprocess.run(["pdftoppm", "-png", "-r", "600", "-f", "10", "-l", "10",
                        PDF, os.path.join(RAW, "yue_p10_hi")], check=True)
    return PAGE_PNG


def ensure_panel():
    """Crop the top-middle (Omni-MATH-Test) panel of Figure 8."""
    if not os.path.exists(PANEL_PNG):
        im = Image.open(ensure_page_png()).convert("RGB")
        W, H = im.size
        crop = im.crop((int(0.33 * W), int(0.05 * H), int(0.64 * W), int(0.31 * H)))
        crop.save(PANEL_PNG)
    return PANEL_PNG


def read_curve(arr, mask, half=7, clip=22):
    """Median pass@k of the masked colour at each k (None if occluded)."""
    out = {}
    R = arr.shape[1]
    for k in KS:
        c = int(round(col_of_k(k)))
        rows = []
        for cc in range(max(142, c - half), min(R - 2, c + half + 1)):
            rr = np.where(mask[PANEL_Y0:PANEL_Y1, cc])[0]
            rows += list(rr + PANEL_Y0)
        if not rows:
            out[k] = None
            continue
        rows = np.array(rows)
        med = np.median(rows)
        keep = rows[np.abs(rows - med) < clip]      # one marker
        out[k] = float(val_of_row(np.mean(keep)))
    return out


def main():
    arr = np.array(Image.open(ensure_panel()).convert("RGB")).astype(int)
    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # teal base (Qwen2.5-7B): low R, mid G==B
    teal = (R < 95) & (G > 75) & (G < 165) & (B > 75) & (B < 165) & (np.abs(G - B) < 40)
    # GRPO salmon: high R, mid G==B (excludes crimson PPO with low G,B)
    salmon = (R > 195) & (G > 60) & (G < 175) & (B > 60) & (B < 175) & (np.abs(G - B) < 50)

    base = read_curve(arr, teal)
    grpo = read_curve(arr, salmon)

    out_csv = os.path.join(DATA, "yue2025_omni_math_passk_digitized.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "policy", "pass_at_k", "source"])
        prov = ("digitized from Yue et al. 2025 (arXiv:2504.13837) Figure 8 "
                "top-row Omni-MATH-Test panel; scripts/digitize_yue_fig8.py")
        for k in KS:
            if base[k] is not None:
                w.writerow([k, "Qwen2.5-7B-base", round(base[k], 3), prov])
        for k in KS:
            if grpo[k] is not None:
                w.writerow([k, "GRPO", round(grpo[k], 3), prov])
    print(f"wrote {out_csv}")

    print("\nDigitized Omni-MATH-Test pass@k (Yue Fig. 8):")
    print(f"  {'k':>4}  {'base':>6}  {'GRPO':>6}")
    for k in KS:
        b = "  --  " if base[k] is None else f"{base[k]:.3f}"
        g = "  --  " if grpo[k] is None else f"{grpo[k]:.3f}"
        print(f"  {k:>4}  {b:>6}  {g:>6}")

    # sanity check against the reported anchors (Table 3, Omni-MATH-Test)
    print("\nsanity vs Table 3 (Omni-MATH-Test):")
    print(f"  base  pass@1  digitized {base[1]:.3f}  reported 0.102")
    print(f"  base  pass@256 digitized {base[256]:.3f}  reported 0.691")
    print(f"  GRPO  pass@1  digitized {grpo[1]:.3f}  reported 0.251")
    print(f"  GRPO  pass@256 digitized {grpo[256]:.3f}  reported 0.683")
    assert abs(base[1] - 0.102) < 0.02 and abs(grpo[1] - 0.251) < 0.02, "calibration off"
    print("OK")


if __name__ == "__main__":
    sys.exit(main())
