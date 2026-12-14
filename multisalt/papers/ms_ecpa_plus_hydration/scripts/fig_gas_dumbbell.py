#!/usr/bin/env python3
"""Paper IV: gas-solubility deviations per brine, ms-eCPA (open) vs
ms-eCPA+ (filled), with the inter-source reproducibility of each slice.

Numbers: the same per-row predictions as tables/tab_gas.tex
(results_cache/predictions_{msecpa,final}.csv).
Spread between laboratories: the method of the gas-brine EoS benchmark,
interlab.py (pairwise_spreads: same gas, same 6-ion composition, T
within 1 K, molality interpolated linearly in P inside the overlapping
range of the other source; relative half-spread |a-b|/mean), applied to
the rows of each gas-brine slice; median per slice.

usage: fig_gas_dumbbell.py [FIGDIR OUT_JSON]   (default: figures/, results_cache/gas_dumbbell.json)
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

import paths                                          # noqa: E402  (sys.path, ECPA_GBB)
from interlab import pairwise_spreads, xc_saltfree_to_molality  # noqa: E402

PAP = paths.CACHE
from make_figures import mpl as _m, WONG, LBL, salt_of  # noqa: E402,F401

IONS = ("m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4")
ORDER = {"co2": ["NaCl", "KCl", "CaCl2", "MgCl2", "MgSO4", "Na2SO4"],
         "ch4": ["NaCl", "KCl", "CaCl2", "MgCl2", "MgSO4", "Na2SO4"]}


def load(tag):
    d = pd.read_csv(PAP / f"predictions_{tag}.csv", comment="#", low_memory=False)
    for c in IONS:
        d[c] = d[c].fillna(0.0)
    d["s"] = d.apply(salt_of, axis=1)
    d["rel"] = 100 * np.abs(d.pred / d.value - 1)
    return d


def floor(g):
    rows = []
    for _, r in g.iterrows():
        m = xc_saltfree_to_molality(float(r.value)) if r.property == "xc_saltfree" \
            else float(r.value)
        rows.append({"source": r.source_group, "gas": r.gas, "T": float(r.T_K),
                     "P": float(r.P_bar), "m": m, "urel": None,
                     "mi": tuple(round(float(r[c]), 3) for c in IONS)})
    comps = pairwise_spreads(rows)
    if not comps:
        return None, 0, 0
    pairs = {tuple(sorted((c["src_interp"], c["src_point"]))) for c in comps}
    return 100 * statistics.median(c["rel_spread"] for c in comps), len(comps), len(pairs)


def main():
    figdir, outj = ((Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) > 2
                    else (paths.FIG, paths.CACHE / "gas_dumbbell.json"))
    pm, pf = load("msecpa"), load("final")
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))
    for k, (ax, gas, lab) in enumerate(zip(axes, ("co2", "ch4"), ("(a) CO$_\\mathbf{2}$", "(b) CH$_\\mathbf{4}$"))):
        b = f"{gas}_solubility"
        gm, gf = pm[pm.block == b], pf[pf.block == b]
        rows = ["all"] + ORDER[gas]
        ypos = {r: len(rows) - 1 - i for i, r in enumerate(rows)}
        res[gas] = {}
        for r in rows:
            sm = gm if r == "all" else gm[gm.s == r]
            sf = gf if r == "all" else gf[gf.s == r]
            am, af, n = sm.rel.mean(), sf.rel.mean(), len(sf)
            if n == 0:                      # no data for this gas-brine pair
                res[gas][r] = dict(msecpa=None, final=None, n=0, floor=None,
                                   n_comparisons=0, n_source_pairs=0)
                continue
            fl, nc, npair = floor(sf)
            res[gas][r] = dict(msecpa=am, final=af, n=n, floor=fl,
                               n_comparisons=nc, n_source_pairs=npair)
            y = ypos[r]
            if fl is not None:
                ax.fill_between([0.3, fl], y - 0.35, y + 0.35, color="0.85", zorder=0)
            col = "black"
            ax.plot([am, af], [y, y], color=col, lw=2.0, zorder=2)
            ax.plot(am, y, "o", mfc="white", mec=col, mew=2.0, ms=10, zorder=3)
            ax.plot(af, y, "o", color=col, ms=10, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 25)
        ax.set_xticks([1, 2, 5, 10, 20])
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.minorticks_off()
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks([ypos[r] for r in rows])
        ax.set_yticklabels(["all" if r == "all" else LBL[r] for r in rows] if k == 0 else [])
        ax.axhline(len(rows) - 1.5, color="black", lw=1.0)
        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks([ypos[r] for r in rows])
        ax2.set_yticklabels([f"n = {res[gas][r]['n']}" for r in rows])
        ax2.tick_params(axis="y", length=0)
        ax.set_xlabel("Solubility AAD [%]")
        ax.text(0.03, 0.97, lab, transform=ax.transAxes, ha="left", va="top",
                fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=2))
    h = [plt.Line2D([], [], marker="o", mfc="white", mec="black", mew=2, ms=10, ls="none", label="ms-eCPA"),
         plt.Line2D([], [], marker="o", color="black", ms=10, ls="none", label="ms-eCPA+"),
         mpl.patches.Patch(color="0.85", label="inter-source spread of the data")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figdir / "gas_dumbbell.png")
    fig.savefig(figdir / "gas_dumbbell.pdf")
    outj.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
