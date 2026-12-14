#!/usr/bin/env python3
"""One figure with the deviations of ms-eCPA (open circles) and ms-eCPA+ (filled
circles) for every property of the paper.

No number is typed here. Every value is read from the files written by make_tables.py:
numbers.json (summary block) and tab_binary, tab_gas, tab_validation, tab_brine_y.

usage: fig_summary_dumbbell.py   (writes figures/summary_dumbbell.{pdf,png} and
       results_cache/summary_dumbbell.json)
"""
import json, re
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

import sys                                            # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths                                          # noqa: E402
TAB = paths.TAB

mpl.rcParams.update({
    "font.size": 13, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 12.5,
    "legend.fontsize": 12, "font.weight": "bold", "axes.labelweight": "bold",
    "axes.linewidth": 1.6, "axes.edgecolor": "black",
    "xtick.major.width": 1.6, "ytick.major.width": 1.6, "xtick.major.size": 6,
    "xtick.minor.width": 1.2, "xtick.minor.size": 3.5,
    "xtick.color": "black", "ytick.color": "black", "xtick.direction": "in",
    "ytick.direction": "in", "legend.frameon": True, "legend.edgecolor": "black",
    "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.default": "bf",
})
BLUE = "#0072B2"


def rows(name):
    out = []
    for ln in (TAB / f"{name}.tex").read_text().splitlines():
        if "&" in ln and ln.strip().endswith(r"\\"):
            out.append([c.strip() for c in ln.strip()[:-2].split("&")])
    return out


def num(s):
    return float(re.sub(r"[^0-9.]", "", s.replace(r"\textbf", "").split("(")[0]))


def find(name, *keys):
    hit = [r for r in rows(name) if all(k in " & ".join(r) for k in keys)]
    assert len(hit) == 1, (name, keys, hit)
    return hit[0]


N = json.loads((TAB / "numbers.json").read_text())["summary"]
R = []          # (group, label, ms-eCPA, ms-eCPA+)


def add(group, label, a, b):
    R.append((group, label, float(a), float(b)))


g = "Gas-free brines (fitted)"   # group titles: fitted data first, validation data last
add(g, r"$\phi_{osm}$, five salts, 298 K", N["msecpa"]["phi298"], N["final"]["phi298"])
add(g, r"$\phi_{osm}$, Na$_2$SO$_4$, 373 K", N["msecpa"]["phi373"], N["final"]["phi373"])
add(g, "Brine density", N["msecpa"]["rho"], N["final"]["rho"])
add(g, "NaCl vapor pressure, 373-523 K", N["msecpa"]["psat"], N["final"]["psat"])
g = "Salt-free gas-water (fitted)"
r = find("tab_binary", r"\ce{CO2}", r"$x_{\ce{CO2}}$"); add(g, r"CO$_2$ solubility in water", num(r[4]), num(r[5]))
r = find("tab_binary", r"\ce{CO2}", r"$y_{\ce{H2O}}$", "& all &"); add(g, r"Water in CO$_2$-rich phase", num(r[4]), num(r[5]))
r = find("tab_binary", r"\ce{CO2}", r"$y_{\ce{H2O}}$", "273--323"); add(g, r"Water in CO$_2$-rich phase, < 323 K", num(r[4]), num(r[5]))
r = find("tab_binary", r"\ce{CH4}", r"$x_{\ce{CH4}}$"); add(g, r"CH$_4$ solubility in water", num(r[4]), num(r[5]))
r = find("tab_binary", r"\ce{CH4}", r"$y_{\ce{H2O}}$", "& all &"); add(g, r"Water in CH$_4$-rich phase", num(r[4]), num(r[5]))
g = "Gas in single-salt brines (fitted)"
r = find("tab_gas", r"\ce{CO2}", r"\emph{all}"); add(g, r"CO$_2$ solubility", num(r[2]), num(r[3]))
r = find("tab_gas", r"\ce{CH4}", r"\emph{all}"); add(g, r"CH$_4$ solubility", num(r[2]), num(r[3]))
g = "Validation: data not used in any fit"
for key, lab in (("Density, held-out", "Brine density, 448-473 K"),
                 (r"\ce{CO2}, mixed brines", r"CO$_2$ in mixed brines"),
                 (r"\ce{CO2}, single-salt test-only", r"CO$_2$, test-only data"),
                 (r"\ce{CH4}, single-salt test-only", r"CH$_4$, test-only data"),
                 (r"\ce{N2} in", r"N$_2$ in NaCl brine"),
                 (r"\ce{H2} in", r"H$_2$ in NaCl brine"),
                 (r"\ce{C3H8} in", r"C$_3$H$_8$ in NaCl brine")):
    r = find("tab_validation", key); add(g, lab, num(r[3]), num(r[4]))
r = find("tab_brine_y", "Jooss"); add(g, r"Water in CO$_2$-rich phase over brine, Jooss", num(r[3]), num(r[4]))
r = find("tab_brine_y", "Hou", "& all &"); add(g, r"Water in CO$_2$-rich phase over brine, Hou", num(r[3]), num(r[4]))

fig, ax = plt.subplots(figsize=(9.6, 9.2))
y, yt, yl, heads, bands = 0.0, [], [], [], []
last = None
for grp, lab, a, b in R:
    if grp != last:
        if last:
            bands[-1][1] = y + 0.5
        heads.append((y, grp)); bands.append([y + 0.6, None]); y -= 1.0; last = grp
    ax.plot([a, b], [y, y], "-", color="0.45", lw=2.2, zorder=1)
    ax.plot(a, y, "o", ms=10, mfc="white", mec="black", mew=2.0, zorder=3)
    ax.plot(b, y, "o", ms=10, mfc=BLUE, mec="black", mew=1.2, zorder=4)
    yt.append(y); yl.append(lab); y -= 1.0
bands[-1][1] = y + 0.5
for k, (top, bot) in enumerate(bands):          # alternate light gray and white blocks
    if k % 2 == 0:
        ax.axhspan(bot, top, color="0.91", zorder=0, lw=0)
ax.set_xscale("log"); ax.set_xlim(0.12, 100)
ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
ax.set_yticks(yt); ax.set_yticklabels(yl)
ax.set_ylim(y + 0.5, 0.6)
for yy, grp in heads:
    ax.text(0.128, yy, grp, ha="left", va="center", fontsize=13)
ax.grid(axis="x", which="major", color="0.78", lw=0.8, zorder=0.5)
ax.set_xlabel("AAD [%]")
ax.plot([], [], "o", ms=10, mfc="white", mec="black", mew=2.0, label="ms-eCPA")
ax.plot([], [], "o", ms=10, mfc=BLUE, mec="black", mew=1.2, label="ms-eCPA+")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, borderaxespad=0.0)
for ext in ("pdf", "png"):
    paths.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.FIG / f"summary_dumbbell.{ext}")
(paths.CACHE / "summary_dumbbell.json").write_text(json.dumps(
    [dict(group=g_, label=l, msecpa=a, msecpa_plus=b) for g_, l, a, b in R], indent=1))
for g_, l, a, b in R:
    print(f"{g_[:22]:22s} {l[:45]:45s} {a:7.2f} {b:7.2f}")
