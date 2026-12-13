#!/usr/bin/env python3
"""SI figure of the water content of the CH4-rich phase, from ../results_cache/yw_srk.json and yw_pr.json
(ch4_yw_analysis.py).

(a) PR minus SRK: ln phi_w^V in the CH4-rich phase and ln(x_w phi_w^aq) of the aqueous phase,
    salt-free CH4-water, at 298, 373 and 473 K.
(b) PR minus SRK, water at infinite dilution in CH4: the k12 cross term -2 A12 I / B and the
    rest of ln phi_w^inf.
(c) Median shift of k12 (bars: 25-75 % of the data points) that reproduces each measured
    y_w, and each measured x_CH4, by temperature band.
    python3 make_fig_yw.py  -> ../figures/yw_ch4_si.pdf/.png
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
RESD = HERE.parent / "results_cache"
mpl.rcParams.update({
    "font.size": 14, "axes.labelsize": 16,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 11,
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
S = json.loads((RESD / "yw_srk.json").read_text())
P = json.loads((RESD / "yw_pr.json").read_text())
TS = (298.15, 373.15, 473.15)
COL = {298.15: WONG[5], 373.15: WONG[6], 473.15: WONG[3]}
MK = {298.15: "o", 373.15: "s", 473.15: "^"}


def series(T, f):
    a = sorted((s for s in S["A"] if s["T"] == T), key=lambda s: s["P"])
    b = {s["P"]: s for s in P["A"] if s["T"] == T}
    p = np.array([s["P"] for s in a])
    return p, np.array([f(b[s["P"]]) - f(s) for s in a])


fig, axs = plt.subplots(1, 3, figsize=(17, 5.4))
ax = axs[0]
for T in TS:
    p, d = series(T, lambda s: s["lnphi_w_V"])
    ax.plot(p, d, color=COL[T], ls="-", marker=MK[T], label=rf"$\mathbf{{\ln\phi_w^V}}$, {T:.0f} K")
    p, d = series(T, lambda s: s["lnfw_over_P"])
    ax.plot(p, d, color=COL[T], ls="--", marker=MK[T], mfc="white",
            label=rf"$\mathbf{{\ln(x_w\phi_w^{{aq}})}}$, {T:.0f} K")
ax.axhline(0, color="0.5", lw=1.2)
ax.set_xscale("log"); ax.set_xlabel("P [bar]"); ax.set_ylabel("PR $-$ SRK")
ax.legend(loc="upper left", ncol=1, fontsize=10)
ax.text(0.0, 1.03, "(a)", transform=ax.transAxes, ha="left", fontweight="bold")

ax = axs[1]
for T in TS:
    p, d = series(T, lambda s: s["infdil"]["cross"])
    ax.plot(p, d, color=COL[T], ls="-", marker=MK[T], label=f"$k_{{12}}$ term, {T:.0f} K")
    p, d = series(T, lambda s: s["infdil"]["rest"])
    ax.plot(p, d, color=COL[T], ls="-.", marker=MK[T], mfc="white", label=f"rest, {T:.0f} K")
ax.axhline(0, color="0.5", lw=1.2)
ax.set_xscale("log"); ax.set_xlabel("P [bar]"); ax.set_ylabel(r"PR $-$ SRK in $\mathbf{\ln\phi_w^\infty}$")
ax.legend(loc="upper left", fontsize=10)
ax.text(0.0, 1.03, "(b)", transform=ax.transAxes, ha="left", fontweight="bold")

ax = axs[2]
lab = ["<323", "323-373", "373-473", ">473"]
xs = np.arange(4)
for k, (D, name, prop, c, m, off) in enumerate((
        (S, "SRK", "y", WONG[0], "o", -0.21), (P, "PR", "y", WONG[6], "s", -0.07),
        (S, "SRK", "x", WONG[0], "D", 0.07), (P, "PR", "x", WONG[6], "^", 0.21))):
    sm = D["B_summary"]
    med = np.array([b[f"med_dk_{prop}"] for b in sm])
    lo = med - np.array([b[f"q25_dk_{prop}"] for b in sm])
    hi = np.array([b[f"q75_dk_{prop}"] for b in sm]) - med
    ax.errorbar(xs + off, med, yerr=[lo, hi], color=c, marker=m, ls="none", capsize=4,
                mfc=c if prop == "y" else "white", mew=1.8, elinewidth=1.8,
                label=f"{name}, fit to {'$y_w$' if prop == 'y' else '$x_{CH_4}$'}")
ax.axhline(0, color="0.5", lw=1.2)
ax.set_xticks(xs); ax.set_xticklabels(lab); ax.set_xlabel("T [K]")
ax.set_ylabel(r"$\mathbf{\Delta k_{12}}$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=10)
ax.text(0.0, 1.03, "(c)", transform=ax.transAxes, ha="left", fontweight="bold")
fig.tight_layout()
FIG.mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"yw_ch4_si.{ext}")
print("wrote", FIG / "yw_ch4_si.pdf")
