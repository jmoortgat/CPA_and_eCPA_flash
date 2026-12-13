#!/usr/bin/env python3
"""Effect of NaCl on the water content of the CO2-rich phase: y_H2O vs
pressure at 323, 358, 373 and 393 K for 0, 1.33, 2.5 and 4 mol/kg NaCl (models), with the
salt-free and NaCl-brine data of GasBrineBench v1.2.0 within 1 K (brine: Hou et al. 2013b,
Jooss et al. 2026; data molality within 0.15 mol/kg of a model curve).

  python3 yh2o_salt.py compute srk ; python3 yh2o_salt.py compute pr ; python3 yh2o_salt.py plot
Model curves: the final models (model_bind.py).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESD = HERE.parent / "results_cache"
FIG = HERE.parent / "figures"
sys.path.insert(0, str(HERE))
import model_bind as MB  # noqa: E402  (the final models)
TEMPS = (323.15, 358.15, 373.15, 393.15)
MOLS = (0.0, 1.33, 2.5, 4.0)
PGRID = np.unique(np.r_[np.geomspace(10, 700, 50), [100.0, 300.0]])


def compute(model):
    m, _ = MB.bind(model)
    out = {}
    for T in TEMPS:
        for mol in MOLS:
            ys = []
            for p in PGRID:
                try:
                    ys.append(m.y_h2o("co2", T, float(p), [mol, mol, 0, 0, 0, 0]))
                except Exception:
                    ys.append(float("nan"))
            out[f"{T}|{mol}"] = dict(p=PGRID.tolist(), y=ys)
    out["provenance"] = MB.provenance()
    (RESD / f"yh2o_salt_{model}.json").write_text(json.dumps(out))
    print("wrote", RESD / f"yh2o_salt_{model}.json")


def plot():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import pandas as pd
    mpl.rcParams.update({
        "font.size": 14, "axes.labelsize": 16,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
        "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.linewidth": 1.6, "axes.edgecolor": "black",
        "xtick.major.width": 1.6, "ytick.major.width": 1.6,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.color": "black", "ytick.color": "black",
        "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 2.2, "lines.markersize": 8,
        "legend.frameon": True, "legend.edgecolor": "black",
        "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.default": "bf",
    })
    WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00",
            "#CC79A7"]
    MCOL = {0.0: WONG[0], 1.33: WONG[2], 2.5: WONG[5], 4.0: WONG[6]}
    MLS = {"srk": "-", "pr": "--"}
    SRCMK = {"HOU(2013b)": "s", "JOOSS(2026)": "o"}
    C = {k: json.loads((RESD / f"yh2o_salt_{k}.json").read_text()) for k in ("srk", "pr")}
    # GasBrineBench v1.2.0, reliable rows only
    from gbb12 import load_rows
    d = load_rows()
    d = d[d["reliable"]].copy() if "reliable" in d.columns else d
    ions = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
    for c in ions + ["T_K", "P_bar", "value"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    d = d[(d.property == "y_h2o") & (d.gas == "co2") & (d[ions].sum(axis=1) == 2 * d.m_Na)]
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 10.5), sharex=True, sharey="row")
    for ax, T in zip(axs.flat, TEMPS):
        for k in ("srk", "pr"):
            for mol in MOLS:
                cv = C[k][f"{T}|{mol}"]
                ax.plot(cv["p"], cv["y"], color=MCOL[mol], ls=MLS[k])
        g = d[(d.T_K - T).abs() <= 1.0]
        import data_band as DB
        g0 = g[g.m_Na == 0]
        ca, cb = C["srk"][f"{T}|0.0"], C["pr"][f"{T}|0.0"]
        ym = 0.5 * (np.array(ca["y"], float) + np.array(cb["y"], float))
        bd = DB.curve_band("y_h2o", "co2", T - 1, T + 1, ca["p"], ym, saltfree=True)
        if bd is not None:
            ax.fill_between(bd[0], bd[1], bd[2], color="0.82", lw=0, zorder=0)
        for _, r in g.iterrows():
            mol = min(MOLS, key=lambda q: abs(q - r.m_Na))
            if abs(mol - r.m_Na) > 0.15:
                continue
            mk = SRCMK.get(r.source, "D" if r.m_Na == 0 else "^")
            ax.plot(r.P_bar, r.value, ls="none", marker=mk, mfc="none", mec=MCOL[mol], mew=1.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.text(0.95, 0.94, f"({'abcd'[TEMPS.index(T)]}) {T:.0f} K", transform=ax.transAxes,
                ha="right", va="top", fontweight="bold")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\mathbf{y_{H_2O}}$ [-]")
    for ax in axs[1]:
        ax.set_xlabel("P [bar]")
    # three rows (matplotlib fills columns first): SRK at the four molalities, PR at the four
    # molalities, the data; the gray band is explained in the caption
    srk = [Line2D([], [], color=MCOL[m], ls=MLS["srk"], label=f"SRK, {m:g} mol/kg") for m in MOLS]
    pr = [Line2D([], [], color=MCOL[m], ls=MLS["pr"], label=f"PR, {m:g} mol/kg") for m in MOLS]
    dat = [Line2D([], [], color="0.3", ls="none", marker=mk, mfc="none", mew=1.8, ms=9, label=s)
           for s, mk in (("salt-free data", "D"), ("Hou et al. 2013", "s"), ("Jooss et al. 2026", "o"))]
    dat.append(Line2D([], [], ls="none", label=" "))
    h = [x for col in zip(srk, pr, dat) for x in col]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005), fontsize=13,
               columnspacing=1.6, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"yh2o_salt.{ext}")
    print("wrote", FIG / "yh2o_salt.pdf")


if __name__ == "__main__":
    if sys.argv[1] == "compute":
        compute(sys.argv[2])
    else:
        plot()
