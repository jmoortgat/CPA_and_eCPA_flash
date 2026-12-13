#!/usr/bin/env python3
"""Two-phase compressibility, thermal expansion and partial molar volume for feeds that are
single-phase liquid at high pressure and split into two phases as the pressure drops
(salt-free and in 1 and 4 mol/kg NaCl, at 298, 348 and 423 K).

  tp_bd_cf.pdf      c_f vs p
  tp_bd_alpha.pdf   alpha_T vs p
  tp_bd_vbar.pdf    total partial molar volume of the gas vs p
rows: CO2 (0.015 mol per mol of water + gas), CH4 (0.002); columns: temperature.
Color: salinity (black 0, blue 1, vermilion 4 mol/kg); line style: model (SRK solid, PR
dashed). Lines are not joined across the bubble pressure.

Input: results_cache/twophase_boundary_{srk,pr}.json from
  TP_CASES=boundary python3 twophase_worker.py {srk|pr} OUT.json
(the final models; stability fallback to the two-phase
flash and the phase-rule lever split, see twophase_worker._split).
usage: python3 make_figs_boundary.py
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
    "lines.linewidth": 2.8, "lines.markersize": 7,
    "legend.frameon": True, "legend.edgecolor": "black",
    "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.default": "bf",
})
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
RESD = HERE.parent / "results_cache"
D = {m: json.loads((RESD / f"twophase_boundary_{m}.json").read_text()) for m in ("srk", "pr")}
MCOL = {0.0: WONG[0], 1.0: WONG[5], 4.0: WONG[6]}
MLS = {"srk": "-", "pr": "--"}
GLAB = {"co2": r"$\mathbf{CO_2}$", "ch4": r"$\mathbf{CH_4}$"}
GSLOT = {"co2": "2", "ch4": "1"}
TEMPS = sorted({c["T"] for c in D["srk"]["cases"]})
QTY = {"cf": (r"$\mathbf{c_f}$ [MPa$^{-1}$]", lambda pt, g: pt["cf"]),
       "alpha": (r"$\mathbf{\alpha_T}$ [K$^{-1}$]", lambda pt, g: pt["aT"]),
       "vbar": (r"$\mathbf{\bar{v}_{gas}}$ [cm$^3$/mol]", lambda pt, g: 1e6 * pt["v"][GSLOT[g]])}


def segments(c, f, g):
    """(p, value) runs of constant phase count (not joined across the bubble pressure)."""
    pts = [pt for pt in c["pts"] if "fail" not in pt and not pt.get("unstable", False)]
    out, cur, ph = [], [], None
    for pt in pts:
        if ph is not None and pt["nphase"] != ph:
            out.append(cur); cur = []
        cur.append((pt["p"], f(pt, g))); ph = pt["nphase"]
    if cur:
        out.append(cur)
    return out


def figure(q):
    ylab, f = QTY[q]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), sharex=True, sharey="row")
    for r, g in enumerate(("co2", "ch4")):
        for cidx, T in enumerate(TEMPS):
            ax = axs[r, cidx]
            for model in ("srk", "pr"):
                for c in D[model]["cases"]:
                    if c["gas"] != g or c["T"] != T:
                        continue
                    for seg in segments(c, f, g):
                        p, v = np.array(seg).T
                        ok = np.isfinite(v) & (v > 0)
                        ax.plot(p[ok], v[ok], color=MCOL[c["m"]], ls=MLS[model])
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.text(0.96, 0.92, f"({'abcdef'[3 * r + cidx]}) {GLAB[g]}, {T:.0f} K",
                    transform=ax.transAxes, fontweight="bold", ha="right", va="top")
            if r == 1:
                ax.set_xlabel("P [bar]")
            if cidx == 0:
                ax.set_ylabel(ylab)
            ax.set_xticks([10, 30, 100, 300, 600]); ax.set_xticklabels(["10", "30", "100", "300", "600"])
    handles = [Line2D([], [], color=MCOL[m], ls="-", label=f"{m:g} mol/kg NaCl") for m in MCOL]
    handles += [Line2D([], [], color="0.4", ls=MLS[k], label=lab)
                for k, lab in (("srk", "ms-eCPA+ (SRK)"), ("pr", "ms-eCPA+(PR)"))]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"tp_bd_{q}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    for q in QTY:
        figure(q)
        print("wrote", FIG / f"tp_bd_{q}.pdf")
