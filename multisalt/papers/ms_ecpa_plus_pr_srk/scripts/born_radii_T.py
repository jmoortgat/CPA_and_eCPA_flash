"""Born radii R_B(T) of Ca2+ and Mg2+ (eq bornT) from the final fits of ms-eCPA+ (SRK) and
ms-eCPA+(PR): the all-data fit and the ten fits with a tenth of the laboratories left out.

    python3 born_radii_T.py [FIGDIR TABDIR]     (no model code needed; reads the fit records)
-> ../results_cache/born_radii_T.json, born_radii_T.csv; FIGDIR/born_radii_T.pdf/.png
   (default ../figures); TABDIR/tab_born_radii_rows.tex (default ../tables)

R_B(T) = R_B(298.15) (1 + b1 x + b2 x^2), x = (T - 298.15)/100 K, with R_B(298.15) = Rb_<ion>
[Angstrom] and b1, b2 = born_b1_<ion>, born_b2_<ion> of x_best (the kernel uses exactly this:
ms_ecpa/parameters.py rbi_T).  Panel (b) uses the model's pure-water permittivity at 100 bar
from ../results_cache/phi_scan_<model>.json (if present).
Fits: fits.record / fits.fold_records(..., as_published=True). The published table and figure
used the fold fits of the control run, whose ms-eCPA+(PR) fold 2 is a second fit of that fold
(the cross-validation scores use the first); as_published=True returns that set.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "results_cache"
FIGDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
TABDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tables"
FIGDIR.mkdir(parents=True, exist_ok=True)
TABDIR.mkdir(parents=True, exist_ok=True)
FILES = {"SRK": "srk", "PR": "pr"}
IONS = ("Ca", "Mg")
T_REP = (273.15, 298.15, 373.15, 473.15, 524.15, 573.15)
T_FIT_MAX = {"Ca": 524.12, "Mg": 573.15}     # highest T of the CaCl2 / MgCl2 phi data (GBB v1.2.0)


def rb(x, ion, T):
    th = (np.asarray(T, float) - 298.15) / 100.0
    return x[f"Rb_{ion}"] * (1 + x[f"born_b1_{ion}"] * th + x[f"born_b2_{ion}"] * th ** 2)


def load(label):
    return fits.record(label)["x_best"]


out = {}
TT = np.arange(273.15, 573.16, 1.0)
for mod, stem in FILES.items():
    xa = load(stem)
    xf = [f["x_best"] for f in fits.fold_records(stem, as_published=True)]
    out[mod] = {}
    for ion in IONS:
        allv = {f"{T:.2f}": float(rb(xa, ion, T)) for T in T_REP}
        folds = np.array([[rb(x, ion, T) for T in T_REP] for x in xf])
        out[mod][ion] = dict(
            Rb298=xa[f"Rb_{ion}"], b1=xa[f"born_b1_{ion}"], b2=xa[f"born_b2_{ion}"],
            all=allv,
            ratio_all={k: v / xa[f"Rb_{ion}"] for k, v in allv.items()},
            folds_min={f"{T:.2f}": float(v) for T, v in zip(T_REP, folds.min(0))},
            folds_max={f"{T:.2f}": float(v) for T, v in zip(T_REP, folds.max(0))},
            folds_sd={f"{T:.2f}": float(v) for T, v in zip(T_REP, folds.std(0, ddof=1))},
            folds_b1=[x[f"born_b1_{ion}"] for x in xf], folds_b2=[x[f"born_b2_{ion}"] for x in xf],
            folds_Rb298=[x[f"Rb_{ion}"] for x in xf],
            # dR_B/dT > 0 everywhere in 273-573 K?
            monotone_273_573=bool(np.all(np.diff(rb(xa, ion, TT)) > 0)),
            T_max_of_quadratic=float(298.15 - 100 * xa[f"born_b1_{ion}"] / (2 * xa[f"born_b2_{ion}"]))
            if xa[f"born_b2_{ion}"] < 0 else None,
            curve_all=[float(v) for v in rb(xa, ion, TT)],
            curve_fmin=[float(v) for v in np.min([rb(x, ion, TT) for x in xf], 0)],
            curve_fmax=[float(v) for v in np.max([rb(x, ion, TT) for x in xf], 0)],
        )
out["T_grid"] = TT.tolist()
out["sources"] = {m: dict(record=f"fits/{s}.json", folds="fold_records(as_published=True)",
                         fold_md5=[f["checkpoint_md5"] for f in fits.fold_records(s, as_published=True)])
                  for m, s in FILES.items()}
out["T_fit_max"] = T_FIT_MAX
# Born cavity radii of Rashin and Honig, as tabulated (diameters) in Selam et al. 2018, Table 3
out["RashinHonig_radius_A"] = {"Ca": 3.724 / 2, "Mg": 2.910 / 2}
(HERE / "born_radii_T.json").write_text(json.dumps(out, indent=1))

with open(HERE / "born_radii_T.csv", "w") as f:
    f.write("model,ion,quantity," + ",".join(f"{T:.2f}" for T in T_REP) + "\n")
    for mod in FILES:
        for ion in IONS:
            o = out[mod][ion]
            for q in ("all", "ratio_all", "folds_min", "folds_max", "folds_sd"):
                f.write(f"{mod},{ion},{q}," + ",".join(f"{o[q][f'{T:.2f}']:.4f}" for T in T_REP) + "\n")

for mod in FILES:
    for ion in IONS:
        o = out[mod][ion]
        print(mod, ion, "Rb298 %.4f b1 %.4f b2 %.4f" % (o["Rb298"], o["b1"], o["b2"]),
              " ".join(f"{k}:{v:.3f}[{o['folds_min'][k]:.3f}-{o['folds_max'][k]:.3f}]"
                       for k, v in o["all"].items()), "monotone", o["monotone_273_573"],
              "Tmax", o["T_max_of_quadratic"])

# ---------------------------------------------------------------- figure
import matplotlib as mpl  # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
})
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
STY = {("SRK", "Ca"): (WONG[5], "-"), ("PR", "Ca"): (WONG[6], "--"),
       ("SRK", "Mg"): (WONG[3], "-."), ("PR", "Mg"): (WONG[7], ":")}
ION_TXT = {"Ca": r"Ca$^{\mathbf{2+}}$", "Mg": r"Mg$^{\mathbf{2+}}$"}

eps = {}
for mod, key in (("SRK", "srk"), ("PR", "pr")):
    p = HERE / f"phi_scan_{key}.json"
    if p.exists():
        e = json.loads(p.read_text())["eps_water_100bar"]
        eps[mod] = (np.array([r["T"] for r in e]), np.array([r["eps_r"] for r in e]))

ncol = 2 if eps else 1
fig, axs = plt.subplots(1, ncol, figsize=(6.2 * ncol, 4.8))
axs = np.atleast_1d(axs)
ax = axs[0]
for (mod, ion), (c, ls) in STY.items():
    o = out[mod][ion]
    msk = TT <= T_FIT_MAX[ion] + 0.5
    ax.plot(TT[msk], np.array(o["curve_all"])[msk], color=c, ls=ls,
            label=f"{ION_TXT[ion]} {mod}")
    ax.plot(TT[~msk], np.array(o["curve_all"])[~msk], color=c, ls=ls, lw=1.0)
for ion, mk in (("Ca", "s"), ("Mg", "o")):
    ax.plot([298.15], [out["RashinHonig_radius_A"][ion]], marker=mk, color="black", ls="none",
            mfc="white", mew=1.8, label=f"{ION_TXT[ion]} Rashin-Honig")
ax.set_xlabel("T [K]")
ax.set_ylabel(r"$\mathbf{R_B}$ [$\mathbf{\AA}$]")
ax.set_xticks([300, 400, 500])
ax.set_xlim(273, 573)
ax.legend(loc="upper left", ncol=1, fontsize=11)
ax.text(0.97, 0.04, "(a)", transform=ax.transAxes, ha="right", va="bottom")

if eps:
    ax = axs[1]
    for (mod, ion), (c, ls) in STY.items():
        if mod not in eps:
            continue
        Te, er = eps[mod]
        o = out[mod][ion]
        x = load(FILES[mod])
        r = rb(x, ion, Te)
        er298 = np.interp(298.15, Te, er)
        y = (1 / (r * er)) / (1 / (x[f"Rb_{ion}"] * er298))
        ax.plot(Te, y, color=c, ls=ls, marker="o" if ion == "Ca" else "s",
                label=f"{ION_TXT[ion]} {mod}")
    Te, er = eps["SRK"]
    ax.plot(Te, np.interp(298.15, Te, er) / er, color="0.45", ls=(0, (3, 1, 1, 1, 1, 1)),
            label=r"constant $\mathbf{R_B}$ (SRK)")
    ax.set_xlabel("T [K]")
    ax.set_ylabel(r"$\mathbf{(R_B\,\varepsilon_r)_{298}/(R_B\,\varepsilon_r)}$")
    ax.set_xticks([300, 400, 500])
    ax.set_xlim(273, 573)
    ax.legend(loc="upper left", fontsize=11)
    ax.text(0.97, 0.04, "(b)", transform=ax.transAxes, ha="right", va="bottom")

fig.tight_layout()
fig.savefig(FIGDIR / "born_radii_T.pdf")
fig.savefig(FIGDIR / "born_radii_T.png")
print("figure written")

# ---------------------------------------------------------------- SI table rows
# R_B [Angstrom] of the all-data fit at 298.15, 373.15, 473.15, 524.15, 573.15 K; values beyond
# the highest data temperature in italics (revision: held-out ranges removed, the folds barely move).
TT_TAB = (298.15, 373.15, 473.15, 524.15, 573.15)
ION_TEX = {"Ca": r"\ce{Ca^{2+}}", "Mg": r"\ce{Mg^{2+}}"}
MOD_TEX = {"SRK": "ms-eCPA+ (SRK)", "PR": "ms-eCPA+(PR)"}
with open(TABDIR / "tab_born_radii_rows.tex", "w") as f:
    for mod in FILES:
        for k, ion in enumerate(IONS):
            o = out[mod][ion]
            cells = []
            for T in TT_TAB:
                key = f"{T:.2f}"
                s = f"{o['all'][key]:.2f}"
                if T > T_FIT_MAX[ion] + 0.5:
                    s = r"\textit{" + s + "}"
                cells.append(s)
            f.write((MOD_TEX[mod] if k == 0 else "") + f" & {ION_TEX[ion]} & " + " & ".join(cells) + r" \\" + "\n")
print(open(TABDIR / "tab_born_radii_rows.tex").read())
