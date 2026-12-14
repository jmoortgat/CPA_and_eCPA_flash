#!/usr/bin/env python3
"""Paper IV figures from the regenerated result files.

Inputs (results_cache/):
  figdata.json            curves (figdata.py)
  predictions_final.csv   model values of ms-eCPA+ at every data point (make_predictions.py)
  predictions_msecpa.csv  the same data points for ms-eCPA
plus the Na2SO4 measurements at 298 K of Schlaikjer et al. 2018, digitized from their
Figure 3 (data/phi_osm_Na2SO4_298K_digitized.csv).

usage: make_figures.py [FIGDIR]   (default: figures/)
Style: bold text, thick frame and lines, colors of Wong (2011) with line styles,
no titles, 300 dpi.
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
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "mathtext.fontset": "custom", "mathtext.rm": "DejaVu Sans:bold",
    "mathtext.it": "DejaVu Sans:italic:bold", "mathtext.bf": "DejaVu Sans:bold",
    "mathtext.default": "it",
})
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73",
        "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
LBL = {"NaCl": "NaCl", "KCl": "KCl", "CaCl2": r"CaCl$_\mathbf{2}$",
       "MgCl2": r"MgCl$_\mathbf{2}$", "Na2SO4": r"Na$_\mathbf{2}$SO$_\mathbf{4}$",
       "MgSO4": r"MgSO$_\mathbf{4}$"}
SALTS = ["NaCl", "KCl", "CaCl2", "MgCl2", "Na2SO4"]
PHI = r"$\phi_\mathbf{osm}$"
MSP, MS = "ms-eCPA+", "ms-eCPA"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths                                          # noqa: E402
RES = paths.CACHE
SO4 = paths.DATA / "phi_osm_Na2SO4_298K_digitized.csv"
MW = 0.018015


def salt_of(r):
    if r.m_SO4 > 0:
        return "MgSO4" if r.m_Mg > 0 else "Na2SO4"
    for k, s in (("m_Ca", "CaCl2"), ("m_Mg", "MgCl2"), ("m_K", "KCl")):
        if r[k] > 0:
            return s
    return "NaCl"


def load():
    fd = json.loads((RES / "figdata.json").read_text())
    pf = pd.read_csv(RES / "predictions_final.csv", comment="#", low_memory=False)
    pm = pd.read_csv(RES / "predictions_msecpa.csv", comment="#", low_memory=False)
    for d in (pf, pm):
        for c in ("m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"):
            d[c] = d[c].fillna(0.0)
    return fd, pf, pm


def label(ax, text):
    ax.text(0.05, 0.95, text, transform=ax.transAxes, ha="left", va="top",
            fontweight="bold", bbox=dict(facecolor="white", alpha=0.85,
                                         edgecolor="none", pad=2))


def pitzer(pf, salt):
    d = pf[(pf.block == "phi298") & (pf.salt == salt)]
    return d.m.to_numpy(float), d.value.to_numpy(float)


def so4_298():
    d = pd.read_csv(SO4)
    return d[(d.T_K == 298.15) & (d.kind == "exp_digitized")]


def fig_shapes(fd, pf, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, salt in zip(axes, ["NaCl", "KCl", "Na2SO4"]):
        m, v = pitzer(pf, salt)
        ax.plot(m, v, "o", mfc="none", mec=WONG[0], mew=1.8,
                label="Pitzer-Mayorga (1973)")
        for key, col, ls, lab in (("baseline", WONG[7], ":", "baseline, $s$ = 1"),
                                  ("C_s1", WONG[5], "--", "model C, $s$ = 1"),
                                  ("final", WONG[6], "-", MSP)):
            c = fd[key]["phi"][salt]
            ax.plot(c["m"], np.array(c["phi"], float), color=col, ls=ls, label=lab)
        ax.set_xlabel(r"$m$ [mol/kg]")
        rg = v.max() - v.min()
        ax.set_ylim(v.min() - 0.3 * rg, v.max() + 0.3 * rg)
        label(ax, LBL[salt] + ", 298 K")
    axes[0].set_ylabel(PHI)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(out / "phi_shapes.png")
    plt.close(fig)


def fig_phi(fd, pf, out):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0))
    e298 = so4_298()
    for k, salt in enumerate(SALTS):
        ax = axes.flat[k]
        m, v = pitzer(pf, salt)
        ax.plot(m, v, "o", mfc="none", mec=WONG[0], mew=1.8,
                label="Pitzer-Mayorga (1973)")
        if salt == "Na2SO4":
            ax.plot(e298.m, e298.value, "D", mfc="none", mec=WONG[0],
                    mew=1.6, ms=5.5, label=r"Na$_\mathbf{2}$SO$_\mathbf{4}$ measurements")
        for key, col, ls, lab in (("final", WONG[6], "-", MSP),
                                  ("msecpa", WONG[5], ":", MS)):
            c = fd[key]["phi"][salt]
            ax.plot(c["m"], np.array(c["phi"], float), color=col, ls=ls, label=lab)
        ax.set_xlabel(r"$m$ [mol/kg]")
        label(ax, LBL[salt] + ", 298 K")
    ax = axes.flat[5]
    d = pf[pf.block == "phi373"]
    ax.plot(d.m, d.value, "D", mfc="none", mec=WONG[0], mew=1.6, ms=5.5)
    for key, col, ls in (("final", WONG[6], "-"), ("msecpa", WONG[5], ":")):
        c = fd[key]["phi"]["Na2SO4_373"]
        ax.plot(c["m"], np.array(c["phi"], float), color=col, ls=ls)
    ax.set_xlabel(r"$m$ [mol/kg]")
    label(ax, LBL["Na2SO4"] + ", 373 K")
    for a in axes[:, 0]:
        a.set_ylabel(PHI)
    h, l = axes.flat[4].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.01, 1, 1))
    fig.savefig(out / "phi_osm_final.png")
    plt.close(fig)


def fig_eps(fd, pf, out):
    d = pf[pf.block == "eps"].sort_values("m")
    m, e = d.m.to_numpy(float), d.value.to_numpy(float)
    e0 = e[m == 0][0]
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.fill_between(m, e0 - 0.25 * (e0 - e), e0 - 0.75 * (e0 - e),
                    color="0.85", label="equilibrium window")
    ax.plot(m, e, "o", mfc="none", mec=WONG[0], mew=1.8, label="measured")
    for key, col, ls, lab in (("final", WONG[6], "-", MSP),
                              ("C_s1", WONG[5], "--", "model C, $s$ = 1"),
                              ("msecpa", WONG[7], ":", MS)):
        c = fd[key]["eps"]
        ax.plot(c["m"], np.array(c["eps"], float), color=col, ls=ls, label=lab)
    ax.set_xlabel(r"$m$ NaCl [mol/kg]")
    ax.set_ylabel(r"$\varepsilon_\mathbf{r}$")
    ax.legend(loc="lower left", fontsize=11)
    fig.savefig(out / "eps_r_final.png")
    plt.close(fig)


def fig_density(pf, out):
    d = pf[pf.block == "rho"].copy()
    d["err"] = 100 * (d.pred / d.value - 1)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharey=True)
    mk = ["o", "s", "^"]
    cl = [WONG[5], WONG[6], WONG[3]]
    for k, salt in enumerate(SALTS):
        ax = axes.flat[k]
        g = d[d.salt == salt]
        ax.axvspan(423.5, 480, color="0.9", zorder=0)
        lev = sorted(g.m.round(2).unique())
        for j, mv in enumerate(lev):
            s = g[g.m.round(2) == mv]
            ax.plot(s.T_K, s.err, mk[j], mfc="none", ms=6, mew=1.5,
                    color=cl[j], ls="none")
        ax.axhline(0, color="k", lw=1.2)
        ax.set_xlim(275, 480)
        ax.set_xlabel(r"$T$ [K]")
        mtxt = ", ".join(f"{v:g}" for v in lev)
        label(ax, f"{LBL[salt]}, AAD {g.err.abs().mean():.2f}%\n$m$ = {mtxt}")
    for a in axes[:, 0]:
        a.set_ylabel("Density deviation [%]")
    ax = axes.flat[5]
    ax.axis("off")
    for j, t in enumerate(("lowest molality", "middle molality",
                           "highest molality")):
        ax.plot([], [], mk[j], mfc="none", mew=1.5, ms=7, color=cl[j], label=t)
    ax.fill_between([], [], color="0.9", label="held out (T > 423.5 K)")
    ax.legend(loc="upper left", fontsize=12)
    ax.text(0.0, 0.25, "Markers at one temperature:\ndifferent pressures (9-686 bar)",
            transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "density_residuals_final.png")
    plt.close(fig)


def fig_parity(pf, out):
    for block, name, unit, scale in (
            ("co2_solubility", "si_co2_parity.png",
             r"$x_\mathbf{CO_2}$ $\times \mathbf{10^3}$", 1e3),
            ("ch4_solubility", "si_ch4_parity.png",
             r"$m_\mathbf{CH_4}$ [mol/kg]", 1.0)):
        d = pf[pf.block == block].copy()
        d["s"] = d.apply(salt_of, axis=1)
        fig, ax = plt.subplots(figsize=(6.2, 6.0))
        mk = {"NaCl": "o", "KCl": "s", "CaCl2": "^", "MgCl2": "v",
              "Na2SO4": "D", "MgSO4": "P"}
        col = {"NaCl": WONG[5], "KCl": WONG[6], "CaCl2": WONG[3],
               "MgCl2": WONG[7], "Na2SO4": WONG[1], "MgSO4": WONG[0]}
        hi = 1.05 * scale * max(d.value.max(), d.pred.max())
        for s, g in d.groupby("s"):
            ax.plot(scale * g.value, scale * g.pred, mk[s], mfc="none",
                    mec=col[s], mew=1.3, ms=5,
                    label=f"{LBL[s]} ({len(g)})")
        xx = np.array([0, hi])
        ax.plot(xx, xx, "k-", lw=1.6)
        ax.plot(xx, 1.2 * xx, "k--", lw=1.4)
        ax.plot(xx, 0.8 * xx, "k--", lw=1.4)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_xlabel("Measured " + unit)
        ax.set_ylabel("ms-eCPA+ " + unit)
        ax.legend(loc="upper left", fontsize=10)
        fig.savefig(out / name)
        plt.close(fig)


def fig_vpsat(fd, pf, out):
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    cols = {1.0: WONG[5], 3.0: WONG[6], 6.0: WONG[3]}
    ls = {1.0: "-", 3.0: "--", 6.0: "-."}
    nacl = pf[(pf.block == "phi298") & (pf.salt == "NaCl")]
    for mv in (1.0, 3.0, 6.0):
        for key, style, lw in (("final", ls[mv], 2.2), ("msecpa", ":", 2.0)):
            c = fd[key]["psat"]
            r = np.array(c[str(mv)], float) / np.array(c["0.0"], float)
            ax.plot(c["T"], r, style, color=cols[mv], lw=lw,
                    label=f"{MSP if key == 'final' else MS}, {mv:g} mol/kg")
        phi = np.interp(mv, nacl.m, nacl.value)
        ax.plot([298.15], [np.exp(-2 * mv * MW * phi)], "D", color=cols[mv],
                mec="k", ms=9, ls="none")
        h = pf[(pf.block == "psat") & np.isclose(pf.m_Na, mv)]
        ax.plot(h.T_K, h.value, "s", mfc="none", mec=cols[mv], mew=1.8,
                ms=8, ls="none")
    ax.plot([], [], "D", color="0.6", mec="k", ls="none",
            label="Pitzer-Mayorga (1973) $a_\\mathbf{w}$, 298 K")
    ax.plot([], [], "s", mfc="none", mec="0.3", mew=1.8, ls="none",
            label="Haas (1976), NaCl solutions")
    ax.set_xlabel(r"$T$ [K]")
    ax.set_ylabel(r"$P_\mathbf{sat}(m)\,/\,P_\mathbf{sat}(\mathbf{0})$")
    ax.set_xlim(295, 530)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2,
              fontsize=10.5)
    fig.savefig(out / "si_vpsat.png")
    plt.close(fig)


def fig_koschel(fd, pf, out):
    d = pf[pf.block == "dh_sol"].copy()
    d["mm"] = d.m_Na.round(1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    cols = {0.0: WONG[0], 1.0: WONG[5], 3.0: WONG[6]}
    mk = {0.0: "o", 1.0: "s", 3.0: "^"}
    for ax, T in zip(axes, (323.1, 373.1)):
        g = d[np.isclose(d.T_K, T, atol=0.2)]
        for mv in (0.0, 1.0, 3.0):
            s = g[g.mm == mv]
            ax.errorbar(s.P_bar, s.value, yerr=s.uncertainty, fmt=mk[mv],
                        mfc="none", mec=cols[mv], ecolor=cols[mv], mew=1.8,
                        ms=8, capsize=3, ls="none",
                        label=f"Koschel et al. (2006), {mv:g} mol/kg")
            for key, ls in (("final", "-"), ("msecpa", "--")):
                c = fd[key]["koschel"]
                ax.plot(c["P_bar"], np.array(c[f"{T}_{mv}"], float), ls=ls,
                        color=cols[mv],
                        label=f"{MSP if key == 'final' else MS}, {mv:g} mol/kg")
        ax.set_xlabel(r"$P$ [bar]")
        label(ax, f"{T} K")
    axes[0].set_ylabel(r"$\Delta H_\mathbf{sol}$ [kJ/mol]")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17),
               fontsize=10.5)
    fig.tight_layout()
    fig.savefig(out / "koschel_newphys.png")
    plt.close(fig)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.FIG
    out.mkdir(parents=True, exist_ok=True)
    fd, pf, pm = load()
    need = {"C_s1", "baseline"}
    if need <= set(fd):
        fig_shapes(fd, pf, out)
        fig_phi(fd, pf, out)
        fig_eps(fd, pf, out)
    else:
        print("variant curves missing; skipped Figs. 1-3:", need - set(fd))
    fig_density(pf, out)
    fig_parity(pf, out)
    fig_vpsat(fd, pf, out)
    fig_koschel(fd, pf, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
