#!/usr/bin/env python3
"""Paper IV: T-P maps of the gas-solubility deviations (main text) and
per-salt signed deviations vs T (SI).

Inputs: results_cache/predictions_{final,msecpa}.csv
(fitted single-salt CO2 and CH4 brine rows, all salts pooled) and
scatter.json / gas_dumbbell.json for the colour-scale anchor (the median
inter-source spread of the same data).

Main figure tp_maps.png: columns CO2, CH4. Row 1: median |deviation| of
ms-eCPA+ per (T, log P) cell (cividis; colour range 0 to 3x the median
inter-source spread, which is marked on the colour bar). Row 2: change of
the median |deviation|, ms-eCPA+ minus ms-eCPA (PuOr, symmetric). Cell
label: number of points; cells with fewer than 3 points are blank.

SI figure dev_vs_T.png: rows CO2, CH4; one panel per salt; signed
deviation of ms-eCPA+ (filled) and ms-eCPA (open) vs T, running median of
ms-eCPA+ (solid line).

usage: fig_tp_maps.py [FIGDIR OUT_JSON]   (default: figures/, results_cache/tp_maps.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402

import paths                                          # noqa: E402
from make_figures import WONG, LBL, salt_of          # noqa: E402  (also sets rcParams)

PAP = paths.CACHE
IONS = ("m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4")
TEDGE = np.arange(272.5, 548.0, 25.0)
PEDGE = np.array([1, 3, 10, 30, 100, 300, 1000, 3500.0])
NMIN = 3
GAS = {"co2": ("co2_solubility", r"CO$_\mathbf{2}$"), "ch4": ("ch4_solubility", r"CH$_\mathbf{4}$")}
SALTS = {"co2": ["NaCl", "KCl", "CaCl2", "MgCl2", "Na2SO4"],
         "ch4": ["NaCl", "KCl", "CaCl2", "MgCl2", "MgSO4", "Na2SO4"]}


def load(tag):
    d = pd.read_csv(PAP / f"predictions_{tag}.csv", comment="#", low_memory=False)
    for c in IONS:
        d[c] = d[c].fillna(0.0)
    d["s"] = d.apply(salt_of, axis=1)
    d["dev"] = 100 * (d.pred / d.value - 1)
    return d


def grid(g):
    it = np.digitize(g.T_K, TEDGE) - 1
    ip = np.digitize(g.P_bar, PEDGE) - 1
    med = np.full((len(PEDGE) - 1, len(TEDGE) - 1), np.nan)
    n = np.zeros_like(med, dtype=int)
    for i in range(med.shape[1]):
        for j in range(med.shape[0]):
            k = (it == i) & (ip == j)
            n[j, i] = int(k.sum())
            if n[j, i] >= NMIN:
                med[j, i] = float(np.median(np.abs(g.dev[k])))
    return med, n


def label_cells(ax, n, med):
    for j in range(n.shape[0]):
        for i in range(n.shape[1]):
            if n[j, i] >= NMIN:
                x = 0.5 * (TEDGE[i] + TEDGE[i + 1])
                y = np.sqrt(PEDGE[j] * PEDGE[j + 1])
                ax.text(x, y, str(n[j, i]), ha="center", va="center", fontsize=8,
                        fontweight="bold", color="black",
                        bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.5))


def main():
    figdir, outj = ((Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) > 2
                    else (paths.FIG, paths.CACHE / "tp_maps.json"))
    pf, pm = load("final"), load("msecpa")
    sc = json.loads((PAP / "gas_dumbbell.json").read_text())
    ssf = json.loads((PAP / "scatter.json").read_text())
    anchor = {"co2": sc["co2"]["all"]["floor"],
              "ch4": ssf["ch4_x_saltfree"]["median_pct"]}   # no overlapping CH4 brine sources
    res = {"anchor_pct": anchor, "cells": {}}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), sharey=True)
    for c, gas in enumerate(("co2", "ch4")):
        b, lab = GAS[gas]
        gf, gm = pf[pf.block == b], pm[pm.block == b]
        mf, n = grid(gf)
        mm, _ = grid(gm)
        res["cells"][gas] = {"n": n.tolist(), "final": np.round(mf, 2).tolist(),
                             "msecpa": np.round(mm, 2).tolist()}
        vmax = 3 * anchor[gas]
        ax = axes[0, c]
        im = ax.pcolormesh(TEDGE, PEDGE, mf, cmap="cividis", vmin=0, vmax=vmax, shading="flat")
        label_cells(ax, n, mf)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label("ms-eCPA+ median |dev.| [%]")
        cb.ax.axhline(anchor[gas], color="white", lw=2.5)
        cb.ax.axhline(anchor[gas], color="black", lw=1.2, ls="--")
        ax.set_title("")
        ax.text(0.0, 1.02, f"({'ab'[c]}) {lab}, ms-eCPA+", transform=ax.transAxes, va="bottom",
                fontweight="bold")
        ax = axes[1, c]
        dd = mf - mm
        lim = max(2.0, np.nanmax(np.abs(dd)))
        im = ax.pcolormesh(TEDGE, PEDGE, dd, cmap="PuOr_r", vmin=-lim, vmax=lim, shading="flat")
        label_cells(ax, n, dd)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label("ms-eCPA+ minus ms-eCPA [%]")
        ax.text(0.0, 1.02, f"({'cd'[c]}) {lab}, change vs ms-eCPA", transform=ax.transAxes,
                va="bottom", fontweight="bold")
        for a in axes[:, c]:
            a.set_yscale("log")
            a.set_xlim(TEDGE[0], TEDGE[-1])
            a.set_facecolor("white")
        axes[1, c].set_xlabel(r"$T$ [K]")
    for a in axes[:, 0]:
        a.set_ylabel(r"$P$ [bar]")
    fig.tight_layout()
    fig.savefig(figdir / "tp_maps.png")
    fig.savefig(figdir / "tp_maps.pdf")
    plt.close(fig)

    # SI: signed deviation vs T per salt
    fig, axes = plt.subplots(2, 6, figsize=(20, 7.5), sharey=True)
    for r, gas in enumerate(("co2", "ch4")):
        b, lab = GAS[gas]
        gf, gm = pf[pf.block == b], pm[pm.block == b]
        for c in range(6):
            ax = axes[r, c]
            if c >= len(SALTS[gas]):
                ax.axis("off")
                continue
            s = SALTS[gas][c]
            f, m = gf[gf.s == s].sort_values("T_K"), gm[gm.s == s].sort_values("T_K")
            ax.plot(m.T_K, m.dev, "o", mfc="none", mec=WONG[5], ms=4.5, mew=1.0, ls="none")
            ax.plot(f.T_K, f.dev, "o", color=WONG[6], ms=3.5, ls="none")
            if len(f) >= 5:
                w = max(5, len(f) // 15)
                rm = f.dev.rolling(w, center=True, min_periods=3).median()
                ax.plot(f.T_K, rm, "-", color="black", lw=2.2)
            ax.axhline(0, color="black", lw=1.0)
            ax.set_ylim(-40, 40)
            ax.text(0.05, 0.95, f"{lab}, {LBL[s]} (n = {len(f)})", transform=ax.transAxes,
                    va="top", fontsize=11, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
            if r == 1 or (gas == "co2" and c >= 5):
                ax.set_xlabel(r"$T$ [K]")
        axes[r, 0].set_ylabel("Deviation [%]")
    h = [plt.Line2D([], [], marker="o", color=WONG[6], ls="none", label="ms-eCPA+"),
         plt.Line2D([], [], marker="o", mfc="none", mec=WONG[5], ls="none", label="ms-eCPA"),
         plt.Line2D([], [], color="black", lw=2.2, label="running median, ms-eCPA+")]
    axes[0, 5].legend(handles=h, loc="center", frameon=True)
    fig.tight_layout()
    fig.savefig(figdir / "dev_vs_T.png")
    fig.savefig(figdir / "dev_vs_T.pdf")
    plt.close(fig)
    outj.write_text(json.dumps(res, indent=1))
    print("anchor", anchor)


if __name__ == "__main__":
    main()
