#!/usr/bin/env python3
"""Figures for paper_PR (SRK ms-eCPA+ vs ms-eCPA+(PR)).

  water_dev.pdf   pure-water deviations vs T (water_srk.json, pr_water*.json per_T)
  yh2o_iso.pdf    salt-free CO2 y_H2O vs P at 4 isotherms: curves from
                  curve_worker.py (curves_<key>.json), data = rows of block
                  co2_yh2o in pred_<key>.csv within 1 K of each isotherm
  dumbbell.pdf    (a) AAD per property, (b) other deviations in their units, SRK vs PR
                  (compare.json, results_cache/pure_co2_*.json, results_cache/infdil_*.json)
  toc.pdf         TOC graphic: deviation ratio PR/SRK per property, by property group
usage: python3 make_figs.py
"""
import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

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
FIG = Path(os.environ.get("PR_FIG_OUT", str(HERE.parent / "figures")))
FIG.mkdir(exist_ok=True)
RESP = HERE.parent / "results_cache"          # everything from run_final.sh
STY = {"srk": dict(label="ms-eCPA+ (SRK)", color=WONG[0], ls="-", mk="o"),
       "pr": dict(label="ms-eCPA+(PR)", color=WONG[6], ls="--", mk="s")}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def water():
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for k in ("srk", "pr"):
        pt = pd.DataFrame(json.loads((RESP / f"model_{k}.json").read_text())["pure_water"]["per_T"])
        s = STY[k]
        for ax, col in zip(axs, ("psat_dev", "rho_dev")):
            ax.plot(pt["T"], 100 * pt[col], color=s["color"], ls=s["ls"], label=s["label"])
    for ax, lab, t in zip(axs, (r"$\mathbf{\Delta P^{sat}/P^{sat}}$ [%]",
                                r"$\mathbf{\Delta\rho_{liq}/\rho_{liq}}$ [%]"), ("(a)", "(b)")):
        ax.axhline(0, color="0.5", lw=1.0)
        ax.set_xlabel("T [K]")
        ax.set_ylabel(lab)
        ax.set_xticks([300, 400, 500, 600])
        ax.text(0.04, 0.94, t, transform=ax.transAxes, va="top", fontweight="bold")
    axs[1].legend(loc="upper center")
    fig.tight_layout()
    save(fig, "water_dev")


def yh2o():
    keys = ("srk", "pr")
    cur = {k: {T: v for T, v in json.loads((RESP / f"curves_{k}.json").read_text()).items()
               if T != "provenance"} for k in keys}
    # salt-free CO2 water content, GasBrineBench v1.2.0 reliable rows
    from gbb12 import load_rows
    d = load_rows(["y_h2o"])
    d = d[(d.gas == "co2") & (d[["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]].sum(axis=1) == 0)]
    d = d[d["reliable"]] if "reliable" in d.columns else d
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 8.6))
    for ax, T, t in zip(axs.flat, cur["srk"], "abcd"):
        s = d[((d.T_K - float(T)).abs() <= 1.0) & (d.P_bar <= 700)]
        import data_band as DB
        ya = np.array([np.nan if v is None else v for v in cur["srk"][T]["y"]], float)
        yb = np.array([np.nan if v is None else v for v in cur["pr"][T]["y"]], float)
        bd = DB.curve_band("y_h2o", "co2", float(T) - 1, float(T) + 1, cur["srk"][T]["P"],
                           0.5 * (ya + yb), saltfree=True)
        if bd is not None:
            ax.fill_between(bd[0], bd[1], bd[2], color="0.82", lw=0, zorder=0,
                            label="spread between sources")
        ax.plot(s.P_bar, s.value, ls="none", marker="o", mfc="white", mec="black",
                mew=1.4, ms=7, label="data", zorder=1)
        for k in keys:
            c = cur[k][T]
            y = np.array([np.nan if v is None else v for v in c["y"]])
            ax.plot(c["P"], y, color=STY[k]["color"], ls=STY[k]["ls"], label=STY[k]["label"], zorder=2)
        ax.set_yscale("log")
        ax.set_xlim(0, 700)
        ax.set_xticks([0, 200, 400, 600])
        ax.set_xlabel("P [bar]")
        ax.set_ylabel(r"$\mathbf{y_{H_2O}}$ [-]")
        ax.text(0.96, 0.94, f"({t}) {float(T):.0f} K", transform=ax.transAxes, ha="right",
                va="top", fontweight="bold")
    h, lab = axs[0, 0].get_legend_handles_labels()
    hl = dict(zip(lab, h))
    # two rows: the two models on the first, band and data on the second (columns fill first)
    order = [STY["srk"]["label"], "spread between sources", STY["pr"]["label"], "data"]
    fig.legend([hl[k] for k in order], order, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "yh2o_iso")


TEXP = 539.15            # K, lowest temperature of the CO2-H2O critical curve (Toedheide and Franck)


def _cal_items():
    """Pure-CO2 and infinite-dilution deviations (pure_co2_sw.py, infdil_gas.py):
    ([% items], [other-unit items]) as (label, SRK, PR, group)."""
    pc = {m: [r for r in json.loads((RESP / f"pure_co2_{m}.json").read_text())["rows"]
              if "fail" not in r and r["same_phase"]] for m in ("srk", "pr")}

    def pcm(m, q, dense):
        s = [r for r in pc[m] if r["dense"] == dense]
        if q == "mu":
            return sum(abs(r["mu"] - r["mu_sw"]) for r in s) / len(s)
        return 100 * sum(abs(r[q] / r[q + "_sw"] - 1) for r in s) / len(s)
    pct = [(r"CO$_2$ $\rho$, $\rho<\rho_c$", pcm("srk", "rho", False), pcm("pr", "rho", False), "cal"),
           (r"CO$_2$ $\rho$, $\rho>\rho_c$", pcm("srk", "rho", True), pcm("pr", "rho", True), "cal"),
           (r"CO$_2$ $C_p$, $\rho<\rho_c$", pcm("srk", "cp", False), pcm("pr", "cp", False), "cal"),
           (r"CO$_2$ $C_p$, $\rho>\rho_c$", pcm("srk", "cp", True), pcm("pr", "cp", True), "cal")]
    oth = [(r"CO$_2$ $\mu_{JT}$, $\rho<\rho_c$ [K/MPa]", pcm("srk", "mu", False), pcm("pr", "mu", False), "cal"),
           (r"CO$_2$ $\mu_{JT}$, $\rho>\rho_c$ [K/MPa]", pcm("srk", "mu", True), pcm("pr", "mu", True), "cal")]
    idd = {m: json.loads((RESP / f"infdil_{m}.json").read_text())["rows"] for m in ("srk", "pr")}

    def idm(m, kind, gas):
        r = [x for x in idd[m] if x["kind"] == kind and x["gas"] == gas]
        return 100 * sum(abs(x["model"] / x["exp"] - 1) for x in r) / len(r)
    for kind, kl in (("V", r"$\bar v^\infty$"), ("Cp", r"$\bar C_p^\infty$")):
        for gas, gl, g in (("CO2", r"CO$_2$", "co2"), ("CH4", r"CH$_4$", "ch4")):
            pct.append((f"{gl} {kl} in water", idm("srk", kind, gas), idm("pr", kind, gas), g))
    return pct, oth


def _items():
    """All compared properties as (label, SRK, PR, group); groups
    brine / co2 / ch4 / cal. Returns (percent items, other-unit items)."""
    c = json.loads((RESP / "compare.json").read_text())

    def r(sec, lab):
        return next(x for x in c[sec] if x["label"] == lab)
    pw = c["pure_water"]
    pct = [("water $P^{sat}$", pw["srk"]["psat_AAD_pct"], pw["pr"]["psat_AAD_pct"], "brine"),
           (r"water $\rho_{liq}$", pw["srk"]["rho_AAD_pct"], pw["pr"]["rho_AAD_pct"], "brine")]
    for sec, lab, nm, g in (("brine", "density, all salts", r"brine $\rho$", "brine"),
                            ("binary", "CO2 x, all T", r"CO$_2$ $x$, no salt", "co2"),
                            ("binary", "CO2 y_H2O, all T", r"CO$_2$ $y_{H_2O}$, no salt", "co2"),
                            ("brine_gas", "CO2 in brine, all salts", r"CO$_2$ in brine", "co2"),
                            ("validation", "CO2 in mixed brines", r"CO$_2$ mixed brines", "co2"),
                            ("binary", "CH4 x, all T", r"CH$_4$ $x$, no salt", "ch4"),
                            ("binary", "CH4 y_H2O, all T", r"CH$_4$ $y_{H_2O}$, no salt", "ch4"),
                            ("brine_gas", "CH4 in brine, all salts", r"CH$_4$ in brine", "ch4")):
        x = r(sec, lab)
        pct.append((nm, x["srk"], x["pr"], g))
    cv = c["cv"]
    pct.insert(7, (r"CO$_2$ held out", cv["srk"]["co2"]["solubility_molality"]["pooled"],
                   cv["pr"]["co2"]["solubility_molality"]["pooled"], "co2"))
    pct.append((r"CH$_4$ held out", cv["srk"]["ch4"]["solubility_molality"]["pooled"],
                cv["pr"]["ch4"]["solubility_molality"]["pooled"], "ch4"))
    for gas, nm in (("N2", r"N$_2$"), ("H2", r"H$_2$"), ("C2H6", r"C$_2$H$_6$"), ("C3H8", r"C$_3$H$_8$")):
        x = r("validation", f"{gas} solubility (transfer gas)")
        pct.append((nm + " solubility", x["srk"], x["pr"], "ch4"))
    k, cr = c["koschel"], c["crit"]
    oth = [(r"$\phi_{osm}$, measured", r("brine", "osmotic coefficient (measured), all salts")["srk"],
            r("brine", "osmotic coefficient (measured), all salts")["pr"], "brine"),
           (r"$P^{sat}$ ratio, measured", r("brine", "vapor-pressure ratio, all salts")["srk"],
            r("brine", "vapor-pressure ratio, all salts")["pr"], "brine"),
           (r"CO$_2$ $\Delta_{sol}H$ [kJ/mol]", k["srk"], k["pr"], "co2"),
           (r"CO$_2$-H$_2$O $T_{min}$, $|\Delta T|$ [K]", abs(cr["srk"]["T_min_K"] - TEXP),
            abs(cr["pr"]["T_min_K"] - TEXP), "co2")]
    cp, co = _cal_items()
    return pct + cp, oth + co


def _noise(label):
    """Inter-source scatter (percent) of the property in a dumbbell label: GasBrineBench v1.2
    consensus, robust scale over all compared data points OF THAT GAS (revision 1; the
    submitted figure pooled the gases); None if not applicable."""
    import data_band as DB
    gas = next((g for t, g in (("CO$_2$", "co2"), ("CH$_4$", "ch4"), ("N$_2$", "n2"),
                               ("H$_2$ ", "h2"), ("C$_2$H$_6$", "c2h6"), ("C$_3$H$_8$", "c3h8"))
                if label.startswith(t)), None)
    if "y_{H_2O}" in label and gas:
        return 100 * DB.scale("y_h2o", gas, 0, 1e4)[0]
    if gas and any(k in label for k in ("$x$", "in brine", "held out", "mixed", "solubility")) \
            and "infty" not in label:
        return 100 * DB.scale("solubility_molality", gas, 0, 1e4)[0]
    s = DB.pooled_scales()
    if "brine $\\rho$" in label:
        return 100 * s["rho"]
    if "P^{sat}$ ratio" in label:
        return s["psat_ratio"]                      # panel (b): absolute ratio units
    return None


def _bells(ax, items, xlabel, xlim, ticks):
    n = len(items)
    for i, (nm, a, b, _g) in enumerate(items):
        y = n - 1 - i
        ns = _noise(nm)
        if ns is not None:
            ax.plot(ns, y, "|", color="0.45", ms=13, mew=3.0, zorder=2)
        ax.plot([a, b], [y, y], color="0.55", lw=2.0, zorder=1)
        ax.plot(a, y, "o", mfc="white", mec=STY["srk"]["color"], mew=2.0, ms=10, zorder=3)
        ax.plot(b, y, "s", color=STY["pr"]["color"], mec="black", mew=1.0, ms=9, zorder=4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([it[0] for it in items][::-1])
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.get_xaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    ax.minorticks_off()
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel(xlabel)


def dumbbell():
    pct, oth = _items()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15.5, 9.0),
                                 gridspec_kw=dict(width_ratios=(1, 1), wspace=0.9))
    _bells(a1, pct, "AAD [%]", (0.05, 40), [0.1, 0.3, 1, 3, 10, 30])
    _bells(a2, oth, "deviation [unit in label]", (0.01, 150), [0.01, 0.1, 1, 10, 100])
    a1.text(-0.02, 1.01, "(a)", transform=a1.transAxes, ha="right", va="bottom", fontweight="bold")
    a2.text(-0.02, 1.01, "(b)", transform=a2.transAxes, ha="right", va="bottom", fontweight="bold")
    h = [plt.Line2D([], [], marker="o", mfc="white", mec="black", mew=2, ms=10, ls="none",
                    label=STY["srk"]["label"]),
         plt.Line2D([], [], marker="s", color=STY["pr"]["color"], mec="black", ms=9, ls="none",
                    label=STY["pr"]["label"]),
         plt.Line2D([], [], marker="|", color="0.45", ms=13, mew=3.0, ls="none",
                    label="spread between sources")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "dumbbell")


def toc():
    """TOC graphic (3.33 x 1.87 in): deviation ratio PR/SRK of every
    compared property, one row per property group."""
    pct, oth = _items()
    groups = (("brine", "Brine, water"), ("co2", r"CO$_2$"), ("ch4", r"CH$_4$, other gases"),
              ("cal", r"Caloric, pure CO$_2$"))
    with mpl.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7.5, "axes.linewidth": 1.0,
                         "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                         "xtick.major.size": 3, "ytick.major.size": 0}):
        fig, ax = plt.subplots(figsize=(3.33, 1.87))
        ax.axvspan(0.2, 1.0, color=WONG[1], alpha=0.18, lw=0)
        ax.axvspan(1.0, 5.0, color="0.6", alpha=0.18, lw=0)
        ax.axvline(1.0, color="black", lw=1.0)
        for k, (g, _lab) in enumerate(groups):
            y = len(groups) - 1 - k
            rs = [b / a for (_n, a, b, gg) in pct + oth if gg == g and a > 0 and b > 0]
            jit = np.linspace(-0.22, 0.22, len(rs)) if len(rs) > 1 else [0.0]
            for rr, dj in zip(sorted(rs), jit):
                better_pr = rr < 1.0
                ax.plot(min(max(rr, 0.21), 4.8), y + dj, "s" if better_pr else "o",
                        ms=4.2, mfc=WONG[1] if better_pr else "white",
                        mec="black", mew=0.9)
        ax.set_xscale("log")
        ax.set_xlim(0.2, 5.0)
        ax.set_xticks([0.2, 0.5, 1, 2, 5])
        ax.get_xaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        ax.minorticks_off()
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([lab for _g, lab in groups][::-1])
        ax.set_ylim(-0.6, len(groups) - 0.4)
        ax.set_xlabel("deviation ratio PR / SRK")
        ax.text(0.45, len(groups) - 0.45, "PR better", ha="center", va="bottom", fontsize=7.5,
                fontweight="bold")
        ax.text(2.2, len(groups) - 0.45, "SRK better", ha="center", va="bottom", fontsize=7.5,
                fontweight="bold")
        fig.savefig(FIG / "toc.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(FIG / "toc.png", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    water()
    yh2o()
    dumbbell()
    toc()
    print("figures in", FIG)
