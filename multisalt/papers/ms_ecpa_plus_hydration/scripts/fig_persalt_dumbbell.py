#!/usr/bin/env python3
"""Paper IV: per-salt deviations, ms-eCPA (open) vs ms-eCPA+ (filled).
(a) 298.15 K osmotic coefficients (plus Na2SO4 at 373.15 K), with the
values reported by Schlaikjer et al. (2018) as open diamonds; (b) brine
densities. Numbers: tables/numbers.json (written by make_tables.py, the
same numbers as tables/tab_persalt.tex).

usage: fig_persalt_dumbbell.py [NUMBERS_JSON FIGDIR]   (default: tables/numbers.json, figures/)
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths                                          # noqa: E402
from make_figures import mpl as _m, LBL               # noqa: E402,F401

SALTS = ["NaCl", "KCl", "CaCl2", "MgCl2", "Na2SO4"]
SCH = {"NaCl": 1.28, "KCl": 3.86, "CaCl2": 5.0, "MgCl2": 3.36, "Na2SO4": 9.37}


def main():
    nj, figdir = ((Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) > 2
                  else (paths.TAB / "numbers.json", paths.FIG))
    num = json.loads(nj.read_text())
    ps, sm = num["persalt"], num["summary"]
    rows_a = [("all", "all, 298 K", sm["msecpa"]["phi298"], sm["final"]["phi298"], None)]
    rows_a += [(s, LBL[s], ps[s]["phi_msecpa"], ps[s]["phi_final"], SCH[s]) for s in SALTS]
    rows_a += [("373", LBL["Na2SO4"] + ", 373 K", sm["msecpa"]["phi373"], sm["final"]["phi373"], None)]
    rows_b = [("all", "all", sm["msecpa"]["rho"], sm["final"]["rho"], None)]
    rows_b += [(s, LBL[s], ps[s]["rho_msecpa"], ps[s]["rho_final"], None) for s in SALTS]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6),
                             gridspec_kw=dict(width_ratios=[1, 1], wspace=0.45))
    for ax, rows, xl, lab, lim, ticks in (
            (axes[0], rows_a, r"$\phi_\mathbf{osm}$ AAD [%]", "(a)", (0.4, 14), [0.5, 1, 2, 5, 10]),
            (axes[1], rows_b, "Density AAD [%]", "(b)", (0.4, 3), [0.5, 1, 2])):
        n = len(rows)
        for i, (_, _, am, af, sc) in enumerate(rows):
            y = n - 1 - i
            ax.plot([am, af], [y, y], color="black", lw=2.0, zorder=2)
            ax.plot(am, y, "o", mfc="white", mec="black", mew=2.0, ms=10, zorder=3)
            ax.plot(af, y, "o", color="black", ms=10, zorder=4)
            if sc is not None:
                ax.plot(sc, y, "D", mfc="white", mec="#D55E00", mew=2.0, ms=9, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.minorticks_off()
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(range(n))
        ax.set_yticklabels([r[1] for r in rows][::-1])
        ax.axhline(n - 1.5, color="black", lw=1.0)
        ax.set_xlabel(xl)
        ax.text(0.97, 0.97, lab, transform=ax.transAxes, ha="right", va="top", fontweight="bold")
    h = [plt.Line2D([], [], marker="o", mfc="white", mec="black", mew=2, ms=10, ls="none", label="ms-eCPA"),
         plt.Line2D([], [], marker="o", color="black", ms=10, ls="none", label="ms-eCPA+"),
         plt.Line2D([], [], marker="D", mfc="white", mec="#D55E00", mew=2, ms=9, ls="none", label="Schlaikjer")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(figdir / "persalt_dumbbell.png")
    fig.savefig(figdir / "persalt_dumbbell.pdf")


if __name__ == "__main__":
    main()
