"""k_ij(T) of CO2-water and CH4-water: ms-eCPA+ (SRK) and ms-eCPA+(PR), the final fits
(../fits/srk.json, ../fits/pr.json), against Li & Firoozabadi (2009, AIChE J 55:1803, Fig. 8a;
PR-CPA with cross-association for both gases; points read off the figure, about +-0.01).
    python3 kij_compare.py  -> ../figures/kij_compare.{pdf,png}
The published SI figure drew the SRK curves from an earlier SRK fit whose six k_ij
coefficients differ from the final ones by at most 2e-4; the PR curves are the final ones.
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fits  # noqa: E402
import model_bind as MB  # noqa: E402  (puts the model code on the path; nothing is bound)
import ms_ecpa.parameters as SP  # noqa: E402

mpl.rcParams.update({
    "font.size": 14, "axes.labelsize": 16,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 11,
    "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.linewidth": 1.6, "axes.edgecolor": "black",
    "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.color": "black", "ytick.color": "black",
    "xtick.direction": "in", "ytick.direction": "in",
    "lines.linewidth": 2.2, "lines.markersize": 8,
    "legend.frameon": True, "legend.edgecolor": "black",
    "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.default": "bf",
})
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
D = {"sets": {"SRK+Born refit": fits.record("srk")["x_best"],
              "PR+Born refit": fits.record("pr")["x_best"]}}
Tc1, Tc3 = SP.Tc1, SP.Tc3            # tau = T / Tc of water (CH4 term) and CO2 (CO2 term)
TC_CO2_LF, TC_CH4_LF = 304.13, 190.56
#: Li & Firoozabadi Fig. 8a, (T_r of the gas, k_ij)
LF = {"co2": [(0.97, 0.06), (1.00, 0.08), (1.17, 0.22), (1.36, 0.32), (1.55, 0.42), (1.75, 0.54)],
      "ch4": [(1.63, 0.07), (1.81, 0.21), (1.98, 0.345), (2.16, 0.48), (2.33, 0.61)]}
k = {"co2": lambda b, T: b["Ak13"] * (T / Tc3) ** 2 + b["Bk13"] * (T / Tc3) + b["Ck13"],
     "ch4": lambda b, T: b["Ak12"] * (T / Tc1) ** 2 + b["Bk12"] * (T / Tc1) + b["Ck12"]}
STY = [("SRK+Born refit", WONG[0], "-"), ("PR+Born refit", WONG[6], "--")]
T = np.linspace(273.15, 523.15, 200)
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, gas, lab, tcl in ((axs[0], "co2", r"$\mathbf{k_{CO_2-H_2O}}$", TC_CO2_LF),
                          (axs[1], "ch4", r"$\mathbf{k_{CH_4-H_2O}}$", TC_CH4_LF)):
    for name, c, ls in STY:
        ax.plot(T, k[gas](D["sets"][name], T), color=c, ls=ls, label=name.replace("SRK+Born refit", "ms-eCPA+ (SRK), this work").replace("PR+Born refit", "ms-eCPA+(PR), this work").replace("SRK published", "ms-eCPA+ (SRK), Paper IV").replace("PR published", "PR, before refit"))
    tr, kk = np.array(LF[gas]).T
    ax.plot(tr * tcl, kk, ls="none", marker="s", mfc="none", mec=WONG[3], mew=1.8,
            label="Li & Firoozabadi 2009 (PR-CPA)")
    ax.set_xlabel("T [K]"); ax.set_ylabel(lab)
    ax.text(0.04, 0.93, "(a)" if gas == "co2" else "(b)", transform=ax.transAxes, fontweight="bold")
    ax.set_xticks([300, 350, 400, 450, 500])
axs[0].legend(loc="lower right")
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "kij_compare"
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}")
print("wrote", out)
