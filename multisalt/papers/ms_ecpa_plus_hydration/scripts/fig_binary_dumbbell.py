#!/usr/bin/env python3
"""Paper IV: salt-free gas-water deviations, ms-eCPA (open) vs ms-eCPA+
(filled), in the style of fig_gas_dumbbell.py.

Numbers: tables/numbers.json["binary"] (make_tables.tab_binary: inside the
validity range, rows where both models give two phases). Shaded band:
median inter-source spread from results/.../paper/scatter.json (whole
property; no per-band spread is computed, so the temperature-band rows have
no band).

usage: fig_binary_dumbbell.py [NUMBERS_JSON FIGDIR]   (default: tables/numbers.json, figures/)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

import paths                                          # noqa: E402
from make_figures import mpl  # noqa: E402,F401  (rcParams)

PAP = paths.CACHE
BANDS = ["273--323", "323--373", "373--473", "473--633"]


def main():
    nj, figdir = ((Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) > 2
                  else (paths.TAB / "numbers.json", paths.FIG))
    num = json.loads(nj.read_text())["binary"]
    sc = json.loads((PAP / "scatter.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))
    for k, (ax, gas, lab) in enumerate(zip(axes, ("co2", "ch4"),
                            ("(a) CO$_\\mathbf{2}$\u2013H$_\\mathbf{2}$O", "(b) CH$_\\mathbf{4}$\u2013H$_\\mathbf{2}$O"))):
        g = "CO$_\\mathbf{2}$" if gas == "co2" else "CH$_\\mathbf{4}$"
        rows = [(f"{gas}_binary_all", "$x_{\\mathbf{gas}}$\nsolubility", sc[f"{gas}_x_saltfree"]["median_pct"]),
                (f"{gas}_yh2o_all", "$y_{\\mathbf{H_2O}}$\nall T", sc[f"{gas}_y_saltfree"]["median_pct"])]
        rows += [(f"{gas}_yh2o_{b}", "$y_{\\mathbf{H_2O}}$\n" + b.replace("--", "\u2013") + " K", None)
                 for b in BANDS]
        n = len(rows)
        for i, (key, name, fl) in enumerate(rows):
            y = n - 1 - i
            am, af, npts = num[key]
            if fl is not None:
                ax.fill_between([0.5, fl], y - 0.35, y + 0.35, color="0.85", zorder=0)
            ax.plot([am, af], [y, y], color="black", lw=2.0, zorder=2)
            ax.plot(am, y, "o", mfc="white", mec="black", mew=2.0, ms=10, zorder=3)
            ax.plot(af, y, "o", color="black", ms=10, zorder=4)
        ax.axhline(n - 2.5, color="black", lw=1.0)
        ax.set_xscale("log")
        ax.set_xlim(2, 45)
        ax.set_xticks([2, 5, 10, 20, 40])
        ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks([n - 1 - i for i in range(n)])
        ax.set_yticklabels([r[1] for r in rows] if k == 0 else [])
        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks([n - 1 - i for i in range(n)])
        ax2.set_yticklabels([f"n = {num[r[0]][2]}" for r in rows])
        ax2.tick_params(axis="y", length=0)
        ax.set_xlabel("AAD [%]")
        ax.text(0.0, 1.02, lab, transform=ax.transAxes, va="bottom", fontweight="bold")
    h = [plt.Line2D([], [], marker="o", mfc="white", mec="black", mew=2, ms=10, ls="none", label="ms-eCPA"),
         plt.Line2D([], [], marker="o", color="black", ms=10, ls="none", label="ms-eCPA+"),
         plt.matplotlib.patches.Patch(color="0.85", label="inter-source spread of the data")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figdir / "binary_dumbbell.png")
    fig.savefig(figdir / "binary_dumbbell.pdf")


if __name__ == "__main__":
    main()
