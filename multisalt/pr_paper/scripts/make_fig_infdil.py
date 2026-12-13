#!/usr/bin/env python3
"""Figure of the infinite-dilution check (infdil_gas.py).

  infdil.pdf  partial molar volume (a, b) and heat capacity (c, d) of CO2 and
              CH4 at infinite dilution in water (volume: CO2 20 MPa, CH4 28 MPa;
              heat capacity 28 MPa); symbols Hnedkovsky et al. (1996, 1997) at
              the same pressures, SRK black solid, PR orange dashed.
usage: python3 make_fig_infdil.py
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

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
    "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.default": "bf",
})
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
RESD = HERE.parent / "results_cache"
D = {m: json.loads((RESD / f"infdil_{m}.json").read_text()) for m in ("srk", "pr")}
STY = {"srk": dict(color=WONG[0], ls="-", label="ms-eCPA+ (SRK)"),
       "pr": dict(color=WONG[1], ls="--", label="ms-eCPA+(PR)")}
GL = {"CO2": r"CO$_2$", "CH4": r"CH$_4$"}


def main():
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.4), sharex=True)
    for j, gas in enumerate(("CO2", "CH4")):
        for i, (q, ylab) in enumerate((("V", r"$\bar v^\infty$ [cm$^3$/mol]"),
                                       ("Cp", r"$\bar C_p^\infty$ [J/(K mol)]"))):
            ax = axs[i, j]
            for m in ("srk", "pr"):
                c = D[m]["curves"][gas]
                ax.plot(c["T"], c[q], color=STY[m]["color"], ls=STY[m]["ls"])
            pc = D["srk"]["curves"][gas]["V_P_MPa"] if q == "V" else 28.0
            pts = [r for r in D["srk"]["rows"] if r["kind"] == q and r["gas"] == gas
                   and abs(r["P_MPa"] - pc) < 0.2]
            ax.plot([r["T"] for r in pts], [r["exp"] for r in pts], ls="none", marker="o",
                    mfc="none", mec="black", mew=1.8, ms=8)
            pl = D["srk"]["curves"][gas]["V_P_MPa"] if q == "V" else 28.0
            ax.text(0.04, 0.93, f"({'abcd'[2 * i + j]}) " + GL[gas] + f", {pl:g} MPa", transform=ax.transAxes,
                    va="top", fontweight="bold")
            if i == 1:
                ax.set_xlabel(r"$T$ [K]")
            if j == 0:
                ax.set_ylabel(ylab)
            ax.set_xticks([300, 400, 500])
    h = [Line2D([], [], color=STY[m]["color"], ls=STY[m]["ls"], label=STY[m]["label"]) for m in ("srk", "pr")]
    h.append(Line2D([], [], ls="none", marker="o", mfc="none", mec="black", mew=1.8, ms=8,
                    label="Hnědkovský et al."))
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"infdil.{ext}")
    print("wrote infdil")


if __name__ == "__main__":
    main()
