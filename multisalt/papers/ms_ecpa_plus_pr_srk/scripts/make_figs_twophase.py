#!/usr/bin/env python3
"""Figures of the two-phase compressibility comparison (twophase_worker.py).

  tp_cf.pdf      c_f vs p, rows CO2/CH4, columns temperature
  tp_alpha.pdf   alpha_T vs p, same layout
  tp_vbar.pdf    total partial molar volume of the gas vs p, same layout
  tp_bubble.pdf  c_f and alpha_T for low-gas feeds that cross the bubble point
SRK black solid, PR orange dashed, no markers (symbols are reserved for data);
one column per temperature, 1 mol/kg NaCl.
usage: python3 make_figs_twophase.py
"""
import json
import os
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
    "lines.linewidth": 2.8, "lines.markersize": 7,
    "legend.frameon": True, "legend.edgecolor": "black",
    "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.default": "bf",
})
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
HERE = Path(__file__).resolve().parent
FIG = Path(os.environ.get("PR_FIG_OUT", str(HERE.parent / "figures")))
RESD = HERE.parent / "results_cache"
D = {m: json.loads((RESD / f"twophase_{m}.json").read_text()) for m in ("srk", "pr")}
# SRK black solid, PR orange dashed; one column per temperature; no markers
STY = {"srk": dict(color=WONG[0], ls="-"), "pr": dict(color=WONG[1], ls="--")}
TEMPS = sorted({c["T"] for c in D["srk"]["cases"] if c["kind"] == "twophase"})
T_BUB = sorted({c["T"] for c in D["srk"]["cases"] if c["kind"] == "boundary"})[0]
GLAB = {"co2": r"$\mathbf{CO_2}$", "ch4": r"$\mathbf{CH_4}$"}
GSLOT = {"co2": "2", "ch4": "1"}


def case(m, gas, salt, mol, T, kind):
    for c in D[m]["cases"]:
        if (c["gas"], c["salt"], c["m"], c["T"], c["kind"]) == (gas, salt, mol, T, kind):
            return c
    raise KeyError((m, gas, salt, mol, T, kind))


def series(c, q, pmin=10.0):
    pts = [pt for pt in c["pts"] if "fail" not in pt and pt["p"] >= pmin]
    # a mechanically unstable phase (dV/dP >= 0) is not plotted
    p = np.array([pt["p"] for pt in pts])
    if q == "v":
        y = np.array([pt["v"][GSLOT[c["gas"]]] * 1e6 for pt in pts])
    else:
        y = np.array([pt[q] for pt in pts])
    y = np.where([pt.get("unstable", False) for pt in pts], np.nan, y)
    return p, y, np.array([pt["nphase"] for pt in pts])


def draw(ax, c, q, m, pmin=10.0):
    p, y, ph = series(c, q, pmin)
    # break the line where the number of phases changes, and across the
    # vapor-liquid change of the gas-rich phase (largest drop of its molar volume)
    brk = list(np.where(np.diff(ph) != 0)[0] + 1)
    if True:
        vm = np.array([pt["VG"] / max(sum(pt["nG"]), 1e-300) if pt["nphase"] == 2 else np.nan
                       for pt in c["pts"] if "fail" not in pt and pt["p"] >= pmin])
        r = vm[:-1] / vm[1:]
        if np.any(np.isfinite(r)) and np.nanmax(r) > 1.5:
            brk.append(int(np.nanargmax(r)) + 1)
    idx = sorted(set([0, len(p)] + brk))
    for a, b in zip(idx[:-1], idx[1:]):
        ax.plot(p[a:b], y[a:b], **STY[m])


def legend_handles():
    return [Line2D([], [], label="ms-eCPA+ (SRK)", **STY["srk"]),
            Line2D([], [], label="ms-eCPA+(PR)", **STY["pr"])]


def ptick(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def grid(q, ylab, name, gas_rows=("co2", "ch4"), mol=1.0, log=True, pmin=10.0):
    fig, axs = plt.subplots(len(gas_rows), len(TEMPS), figsize=(13.5, 8.2), sharex=True, sharey="row")
    for i, gas in enumerate(gas_rows):
        for j, T in enumerate(TEMPS):
            ax = axs[i, j]
            for m in ("srk", "pr"):
                draw(ax, case(m, gas, "NaCl", mol, T, "twophase"), q, m, pmin)
            ptick(ax, [10, 30, 100, 300, 600])
            if log:
                ax.set_yscale("log")
            ax.text(0.04, 0.05, f"({'abcdef'[len(TEMPS) * i + j]}) " + GLAB[gas] + f", {T:.0f} K",
                    transform=ax.transAxes, fontweight="bold")
            if i == len(gas_rows) - 1:
                ax.set_xlabel(r"$\mathbf{P}$ [bar]")
            if j == 0:
                ax.set_ylabel(ylab)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def vbar():
    grid("v", r"$\mathbf{\bar{v}_{gas}}$ [cm$^\mathbf{3}$/mol]", "tp_vbar")


def bubble():
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True)
    for j, gas in enumerate(("co2", "ch4")):
        for i, (q, ylab) in enumerate((("cf", r"$\mathbf{c_f}$ [MPa$^\mathbf{-1}$]"),
                                       ("aT", r"$\mathbf{\alpha_T}$ [K$^\mathbf{-1}$]"))):
            ax = axs[i, j]
            for m in ("srk", "pr"):
                draw(ax, case(m, gas, "NaCl", 1.0, T_BUB, "boundary"), q, m, pmin=20.0)
            ptick(ax, [20, 50, 100, 300, 600])
            ax.set_yscale("log")
            ax.text(0.60, 0.88, f"({'abcd'[2 * i + j]}) " + GLAB[gas], transform=ax.transAxes,
                    fontweight="bold")
            if i == 1:
                ax.set_xlabel(r"$\mathbf{P}$ [bar]")
            if j == 0:
                ax.set_ylabel(ylab)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "tp_bubble.pdf")
    fig.savefig(FIG / "tp_bubble.png")
    plt.close(fig)


if __name__ == "__main__":
    grid("cf", r"$\mathbf{c_f}$ [MPa$^\mathbf{-1}$]", "tp_cf")
    grid("aT", r"$\mathbf{\alpha_T}$ [K$^\mathbf{-1}$]", "tp_alpha")
    vbar()
    bubble()
    print("wrote tp_cf, tp_alpha, tp_vbar, tp_bubble")
