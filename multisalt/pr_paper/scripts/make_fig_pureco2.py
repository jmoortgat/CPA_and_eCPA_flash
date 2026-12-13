#!/usr/bin/env python3
"""Figure of the pure-CO2 check (pure_co2_sw.py).

  pure_co2.pdf  (a) density, (b) isobaric heat capacity, (c) Joule-Thomson
                coefficient of pure CO2 against pressure at 320, 400, 473 K;
                symbols Span-Wagner (1996), SRK solid, PR dashed.
usage: python3 make_fig_pureco2.py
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
D = {m: [r for r in json.loads((RESD / f"pure_co2_{m}.json").read_text())["rows"] if "fail" not in r]
     for m in ("srk", "pr")}
LS = {"srk": "-", "pr": "--"}
TS = {320.0: dict(color=WONG[0], marker="o"), 400.0: dict(color=WONG[5], marker="s"),
      473.15: dict(color=WONG[6], marker="^")}
Q = (("rho", r"$\rho$ [kg/m$^3$]"), ("cp", r"$C_p$ [J/(mol K)]"), ("mu", r"$\mu_{JT}$ [K/MPa]"))


def main():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (q, ylab), tag in zip(axs, Q, "abc"):
        for T, st in TS.items():
            rs = sorted([r for r in D["srk"] if r["T"] == T], key=lambda r: r["p"])
            p = np.array([r["p"] for r in rs])
            ax.plot(p, [r[q + "_sw"] for r in rs], ls="none", marker=st["marker"], mfc="none",
                    mec=st["color"], mew=1.8)
            for m in ("srk", "pr"):
                y = [r[q] for r in sorted([r for r in D[m] if r["T"] == T], key=lambda r: r["p"])]
                ax.plot(p, y, ls=LS[m], color=st["color"])
        ax.set_xscale("log")
        ax.set_xticks([10, 30, 100, 300, 600])
        ax.set_xticklabels(["10", "30", "100", "300", "600"])
        ax.minorticks_off()
        if q == "cp":
            ax.set_yscale("log")
        ax.set_xlabel(r"$P$ [bar]")
        ax.set_ylabel(ylab)
        yl = 0.07 if tag == "c" else 0.93
        ax.text(0.04, yl, f"({tag})", transform=ax.transAxes,
                va="bottom" if tag == "c" else "top", fontweight="bold")
    h = [Line2D([], [], ls="none", marker=st["marker"], mfc="none", mec=st["color"], mew=1.8,
                label=f"{T:.0f} K") for T, st in TS.items()]
    h += [Line2D([], [], ls=LS[m], color="k", label=lab) for m, lab in (("srk", "SRK"), ("pr", "PR"))]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"pure_co2.{ext}")
    print("wrote pure_co2")


if __name__ == "__main__":
    main()
