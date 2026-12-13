"""SI figure: osmotic coefficients of CaCl2 and MgCl2 brines, ms-eCPA+ (SRK) and
ms-eCPA+(PR), (a) 298.15 K, (b) 323 K.  Reads ../results_cache/phi_scan_<m>.json and
phi_curve323_<m>.json.
    python3 fig_phi_CaCl2.py [OUTDIR]   -> OUTDIR/phi_cacl2.pdf/.png (default ../figures)
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "results_cache"
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)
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
STY = {("srk", "CaCl2"): (WONG[5], "-"), ("pr", "CaCl2"): (WONG[6], "--"),
       ("srk", "MgCl2"): (WONG[3], "-."), ("pr", "MgCl2"): (WONG[7], ":")}
LAB = {"CaCl2": r"CaCl$_\mathbf{2}$", "MgCl2": r"MgCl$_\mathbf{2}$", "srk": "SRK", "pr": "PR"}
MK = {"PitzerMayorga1973_TI_TVI": ("o", "Pitzer-Mayorga"), "ROBINSON(1968)": ("s", "measured"),
      "RARD(1981)": ("D", "measured"), "SAKO(1985)": ("^", "Sako"), "LUO(2021)": ("v", "Luo")}

S = {m: json.loads((HERE / f"phi_scan_{m}.json").read_text()) for m in ("srk", "pr")}
C3 = {m: json.loads((HERE / f"phi_curve323_{m}.json").read_text()) for m in ("srk", "pr")}

fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.9), sharey=True)
for (mod, salt), (c, ls) in STY.items():
    r = S[mod]["scan298"][salt]
    axs[0].plot([q["m"] for q in r], [q["phi"] for q in r], color=c, ls=ls,
                label=f"{LAB[salt]} {LAB[mod]}")
    axs[1].plot(C3[mod]["m"], C3[mod][salt], color=c, ls=ls, label=f"{LAB[salt]} {LAB[mod]}")
pts = S["srk"]["points"]
seen = set()
for q in pts:
    if q["kind"] == "phi":
        ax = axs[0]
    elif q["T"] < 330 and q["m"] >= 1.5:          # a_w -> phi is too noisy below ~1.5 mol/kg
        ax = axs[1]
    else:
        continue
    mk, nm = MK[q["source"]]
    col = WONG[5] if q["salt"] == "CaCl2" else WONG[3]
    key = (id(ax), q["source"], q["salt"])
    ax.plot(q["m"], q["value"], marker=mk, ls="none", mfc="white", mec=col, mew=1.8,
            label=f"{LAB[q['salt']]} {nm}" if key not in seen else None)
    seen.add(key)
for ax, tx, T in ((axs[0], "(a)", "298.15 K"), (axs[1], "(b)", "323 K")):
    ax.set_xlabel(r"m [mol kg$^\mathbf{-1}$]")
    ax.set_xlim(0, 9.2 if ax is axs[1] else 7.2)
    ax.set_xticks([0, 2, 4, 6, 8] if ax is axs[1] else [0, 2, 4, 6])
    ax.text(0.97, 0.04, f"{tx} {T}", transform=ax.transAxes, ha="right", va="bottom")
axs[0].set_ylabel(r"$\mathbf{\phi}$")
axs[0].set_yticks([1, 2, 3])
axs[0].legend(loc="upper left", fontsize=10.5, ncol=1)
axs[1].legend(loc="upper left", fontsize=10.5, ncol=1)
fig.tight_layout()
fig.savefig(OUTDIR / "phi_cacl2.pdf")
fig.savefig(OUTDIR / "phi_cacl2.png")
print("ok")
