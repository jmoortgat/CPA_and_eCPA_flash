"""SI figure for R2.10/R2.11: c_f of CO2-brine (0.10 mol CO2, 0.90 mol water, 1 mol/kg NaCl)
on the stable two-phase solution of each model, with the Span-Wagner reference.
(a) 298.15 K, 56-100 bar; (b) 348.15 K, 80-250 bar. Reads ../results_cache/tp_ref_stable_<m>.json
and tp_reference_<m>.json (tp_ref_stable.py, tp_reference.py). Output: ../figures/cf_reference.pdf/.png (the SI file name)"""
import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent.parent / "results_cache"
FIG = H.parent / "figures"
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
STY = {"srk": dict(color=WONG[0], ls="-", label="ms-eCPA+ (SRK)"),
       "pr": dict(color=WONG[1], ls="--", label="ms-eCPA+(PR)")}
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ref_done = False
for m in ("srk", "pr"):
    st = json.loads((H / f"tp_ref_stable_{m}.json").read_text())["rows"]
    d = json.loads((H / f"tp_reference_{m}.json").read_text())["rows"]
    pts = [(r["p"], r["cf"], r["cf_ref"], r["vG_molar"] < 9.4e-5, r["v_sw"] < 9.4e-5) for r in st]
    pts += [(r["p"], r["cf"], r["cf_ref"], True, True) for r in d if "fail" not in r and r["T"] == 298.15 and r["p"] > 76]
    pts.sort()
    for liq in (False, True):
        s = [q for q in pts if q[3] == liq]
        ax[0].plot([q[0] for q in s], [q[1] for q in s], **(STY[m] if liq else {k: v for k, v in STY[m].items() if k != "label"}))
    if m == "srk":     # reference with the SRK aqueous term; the PR-based one differs by at most 2.8 %
        s = [q for q in pts if q[3] == q[4]]
        ax[0].plot([q[0] for q in s], [q[2] for q in s], ls="none", marker="o", mfc="none", mec=WONG[5], mew=1.8, label="Span-Wagner reference")
    b = [r for r in d if "fail" not in r and r["T"] == 348.15]
    ax[1].plot([r["p"] for r in b], [r["cf"] for r in b], **STY[m])
    if m == "srk":
        ax[1].plot([r["p"] for r in b], [r["cf_ref"] for r in b], ls="none", marker="o", mfc="none", mec=WONG[5], mew=1.8, label="Span-Wagner reference")
ax[0].set_yscale("log"); ax[1].set_yscale("log")
for a, t in zip(ax, ("(a) 298 K", "(b) 348 K")):
    a.set_xlabel("P [bar]")
    a.text(0.04, 0.06, t, transform=a.transAxes, fontweight="bold")
ax[0].set_ylabel(r"$\mathbf{c_f}$ [MPa$^{\mathbf{-1}}$]")
ax[0].set_xticks([60, 70, 80, 90, 100])
ax[1].set_xticks([100, 150, 200, 250])
h, l = ax[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "cf_reference.pdf"); fig.savefig(FIG / "cf_reference.png")
