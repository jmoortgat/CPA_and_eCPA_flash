"""SI figure: k13(T), beta13(T) and k12(T) of the fit to all data for ms-eCPA+ (SRK)
and ms-eCPA+(PR), with the band of +-2 standard errors from the local analysis (analyze_jac.py,
identifiability_<model>.json) and the ten laboratory-held-out fits (fold_spread.json).
Inputs in ../results_cache: fold_spread.json (fold_spread.py) and identifiability_<model>.json.
The identifiability files are STORED results: they come from the Jacobian of the residuals of
the all-data fit, evaluated with the refit driver of the gas-brine EoS benchmark (its scripts
jac.py and analyze_jac.py are not part of this folder); only their "functions" entries
(standard errors of k13, beta13, k12 on a temperature grid) are read here.
Output: FIGDIR/fig_kij_se.pdf / .png (default ../figures).   python3 make_fig_kij_se.py [FIGDIR]
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.size": 14, "axes.labelsize": 16,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
    "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.linewidth": 1.6, "axes.edgecolor": "black",
    "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.color": "black", "ytick.color": "black",
    "xtick.direction": "in", "ytick.direction": "in",
    "lines.linewidth": 2.2, "lines.markersize": 7,
    "legend.frameon": True, "legend.edgecolor": "black",
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "results_cache"
FIGDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
FS = json.loads((HERE / "fold_spread.json").read_text())
STY = {"srk": dict(color=WONG[0], ls="-", hatch="//", label="SRK"),
       "pr": dict(color=WONG[1], ls="--", hatch="\\\\", label="PR")}
YL = {"k13": r"$\mathbf{k_{13}}$", "beta13": r"$\mathbf{\beta_{13}}$", "k12": r"$\mathbf{k_{12}}$"}

fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, key, tag in zip(axs, ("k13", "beta13", "k12"), "abc"):
    for m, s in STY.items():
        I = json.loads((HERE / f"identifiability_{m}.json").read_text())["functions"][key]
        F = FS[m]["functions"][key]
        T = np.array(I["T"])
        f, se = np.array(F["all"]), np.array(I["se"])
        ax.fill_between(T, f - 2 * se, f + 2 * se, facecolor="none", edgecolor=s["color"],
                        hatch=s["hatch"], linewidth=0.0, alpha=0.6)
        ax.plot(T, f, color=s["color"], ls=s["ls"], label=s["label"])
    ax.set_xlabel("T [K]")
    ax.set_ylabel(YL[key])
    ax.set_xticks([300, 350, 400, 450])
    ax.text(0.04, 0.92, f"({tag})", transform=ax.transAxes, fontweight="bold")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
h = [Line2D([], [], color=STY[m]["color"], ls=STY[m]["ls"], label=STY[m]["label"]) for m in STY]
h += [Patch(facecolor="none", edgecolor="black", hatch="//", label=r"$\pm$2 SE")]
axs[0].legend(handles=h, loc="lower right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIGDIR / f"fig_kij_se.{ext}")
print("wrote", FIGDIR / "fig_kij_se.pdf")
