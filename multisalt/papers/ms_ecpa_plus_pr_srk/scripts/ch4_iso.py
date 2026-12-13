#!/usr/bin/env python3
"""Salt-free CH4-water isotherms at low temperature: CH4 mole fraction in
the aqueous phase and water mole fraction in the CH4-rich phase vs pressure, at 298 and
311 K, with the data of GasBrineBench v1.2 within 1 K.

  python3 ch4_iso.py compute srk      (separate processes: SRK and PR cannot share one)
  python3 ch4_iso.py compute pr
  python3 ch4_iso.py plot             -> figures/ch4_iso.pdf (main text: one data symbol)
                                         figures/ch4_iso_si_{a,b,c,d}.pdf (SI: data by source)

Model curves: the final models (model_bind.py). x_CH4 = m Mw / (1 + m Mw).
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
TEMPS = (298.15, 311.0)
PGRID = np.unique(np.r_[np.geomspace(5, 1400, 60), [100.0, 300.0, 600.0]])
MW = 0.01801528


def compute(model):
    m, _ = MB.bind(model)
    out = {}
    for T in TEMPS:
        xs, ys = [], []
        for p in PGRID:
            try:
                mol = m.solubility("ch4", T, float(p), [0, 0, 0, 0, 0, 0])
                xs.append(mol * MW / (1 + mol * MW))
            except Exception:
                xs.append(float("nan"))
            try:
                ys.append(m.y_h2o("ch4", T, float(p), [0, 0, 0, 0, 0, 0]))
            except Exception:
                ys.append(float("nan"))
        out[str(T)] = dict(p=PGRID.tolist(), x=xs, y=ys)
    out["provenance"] = MB.provenance()
    (RESD / f"ch4_iso_{model}.json").write_text(json.dumps(out))
    print("wrote", RESD / f"ch4_iso_{model}.json")


def plot():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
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
    WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00",
            "#CC79A7"]
    MK = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "h", "*", "p", "d", "8", "H", "1", "2"]
    C = {k: json.loads((RESD / f"ch4_iso_{k}.json").read_text()) for k in ("srk", "pr")}
    # GasBrineBench v1.2.0, reliable rows only
    from gbb12 import load_rows
    d = load_rows()
    d = d[d["reliable"]].copy() if "reliable" in d.columns else d
    ions = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
    for c in ions + ["T_K", "P_bar", "value"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    d = d[(d[ions].sum(axis=1) == 0) & (d.gas == "ch4")]
    import data_band as DB
    PANELS = [(T, prop, key, lab) for T in TEMPS
              for prop, key, lab in (("xc_saltfree", "x", r"$\mathbf{x_{CH_4}}$ [-]"),
                                     ("y_h2o", "y", r"$\mathbf{y_{H_2O}}$ [-]"))]
    CURVE = (("srk", dict(color=WONG[0], ls="-", label="ms-eCPA+ (SRK)")),
             ("pr", dict(color=WONG[6], ls="--", label="ms-eCPA+(PR)")))

    def base(ax, T, prop, key):
        """Band and model curves of one panel; returns the data of the panel."""
        g = d[(d.property == prop) & ((d.T_K - T).abs() <= 1.0) & (d.P_bar >= 4) & (d.P_bar <= 1500)]
        ca, cb = C["srk"][str(T)], C["pr"][str(T)]
        ym = 0.5 * (np.array(ca[key], float) + np.array(cb[key], float))
        bd = DB.curve_band("solubility_molality" if prop == "xc_saltfree" else "y_h2o", "ch4",
                           T - 1, T + 1, ca["p"], ym, saltfree=True)
        if bd is not None:
            ax.fill_between(bd[0], bd[1], bd[2], color="0.82", lw=0, zorder=0,
                            label="spread between sources")
        for k, sty in CURVE:
            cv = C[k][str(T)]
            ax.plot(cv["p"], cv[key], zorder=3, **sty)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(4, 1500)
        v = np.concatenate([np.array(ca[key], float), np.array(cb[key], float), g.value.to_numpy(float)])
        v = v[np.isfinite(v) & (v > 0)]
        ax.set_ylim(v.min() / 1.6, v.max() * 1.6)
        return g

    # main text: one symbol for all data, one legend below the panels
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.6), sharex=True)
    for ax, (T, prop, key, lab), t in zip(axs.flat, PANELS, "abcd"):
        g = base(ax, T, prop, key)
        ax.plot(g.P_bar, g.value, ls="none", marker="o", mfc="white", mec="black", mew=1.4,
                ms=7, label="data", zorder=2)
        ax.set_ylabel(lab)
        # x rises with P (label top left), y falls with P (label bottom left)
        ax.text(0.04, 0.94 if key == "x" else 0.06, f"({t}) {T:.0f} K", transform=ax.transAxes,
                va="top" if key == "x" else "bottom", fontweight="bold")
    for ax in axs[1]:
        ax.set_xlabel("P [bar]")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"ch4_iso.{ext}")
    plt.close(fig)
    print("wrote", FIG / "ch4_iso.pdf")

    # source labels as GasBrineBench cites them: its own table of label corrections
    # (tools/make_sources.py SOURCE_KEY_FIXES, e.g. FROST(2013) -> FROST(2014)) at the pinned commit
    import gbb12
    ms = gbb12.make_sources()

    def src_label(src):
        return ms.apply_source_key_fix(src.split(" /")[0]).replace("(", " (").replace("  ", " ")

    # SI: one figure per panel, data marked by source, legend outside the axes
    for (T, prop, key, lab), t in zip(PANELS, "abcd"):
        fig, ax = plt.subplots(figsize=(11, 7.2))
        g = base(ax, T, prop, key)
        for i, (src, gg) in enumerate(sorted(g.groupby("source"), key=lambda kv: kv[0])):
            ax.plot(gg.P_bar, gg.value, ls="none", marker=MK[i % len(MK)], mfc="none",
                    mec=WONG[(i % 7) + 1] if i % 8 != 7 else WONG[0], mew=1.6, ms=8,
                    label=src_label(src), zorder=2)
        ax.set_xlabel("P [bar]")
        ax.set_ylabel(lab)
        ax.text(0.03, 0.94 if key == "x" else 0.06, f"{T:.0f} K", transform=ax.transAxes,
                va="top" if key == "x" else "bottom", fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=12, ncol=4,
                  borderaxespad=0, columnspacing=1.2, handletextpad=0.4)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"ch4_iso_si_{t}.{ext}")
        plt.close(fig)
        print("wrote", FIG / f"ch4_iso_si_{t}.pdf")


if __name__ == "__main__":
    if sys.argv[1] == "compute":
        compute(sys.argv[2])
    else:
        plot()
