"""TOC graphic for Paper IV (ms-eCPA+): ions without and with bound water.

Left: ms-eCPA, ions in free water. Right: ms-eCPA+, water bound to the ions and one
water bonded to CO2. The factor in the bottom line is computed from
results_cache/summary_dumbbell.json (NaCl vapor pressure, 373-523 K), which
fig_summary_dumbbell.py writes from the tables.
Output: figures/toc_before_after.pdf/.png (3.25 x 1.75 in). Run: python3 toc_before_after.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

mpl.rcParams.update({"font.weight": "bold", "mathtext.default": "bf", "font.size": 6.5,
                     "savefig.dpi": 300, "hatch.linewidth": 0.6})
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
import sys                                            # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths                                          # noqa: E402
NUM = {d["label"]: d for d in json.loads(
    (paths.CACHE / "summary_dumbbell.json").read_text())}
W, H = 3.25, 1.75


def water(ax, x, y, ang, r=0.058, bound=True, z=3):
    """O at (x, y); the two H atoms on the side given by ang (degrees)."""
    for d in (-52, 52):
        a = np.radians(ang + d)
        ax.add_patch(Circle((x + 1.25 * r * np.cos(a), y + 1.25 * r * np.sin(a)), 0.55 * r,
                            fc="white", ec="black", lw=0.6, zorder=z))
    ax.add_patch(Circle((x, y), r, fc=WONG[6] if bound else "white", ec="black", lw=0.7,
                        hatch=None if bound else "////", zorder=z + 1))


def co2(ax, x, y, ang=0.0, r=0.05, z=3):
    """Linear O=C=O: C black, O grey."""
    a = np.radians(ang)
    for s in (-1, 1):
        ax.add_patch(Circle((x + s * 1.7 * r * np.cos(a), y + s * 1.7 * r * np.sin(a)), r,
                            fc="0.65", ec="black", lw=0.6, zorder=z))
    ax.add_patch(Circle((x, y), 0.85 * r, fc="black", ec="black", lw=0.6, zorder=z + 1))


def ion(ax, x, y, label, r, color, fs, z=5):
    ax.add_patch(Circle((x, y), r, fc=color, ec="black", lw=1.2, zorder=z))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=z + 1)


def hydrated(ax, x, y, label, R, r_ion, color, outward, n=6, rw=0.052, fs=5.2):
    ax.add_patch(Circle((x, y), R + 1.75 * rw, fill=False, ls="--", lw=0.9, ec=WONG[5]))
    ion(ax, x, y, label, r_ion, color, fs)
    for k in range(n):
        a = 90 + 360 / n * k
        water(ax, x + R * np.cos(np.radians(a)), y + R * np.sin(np.radians(a)),
              a if outward else a + 180, r=rw, bound=True)


fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")
rng = np.random.default_rng(5)

# left: ms-eCPA, all water free
ax.text(0.68, 1.60, "ms-eCPA", ha="center", fontsize=7.2)
ion(ax, 0.42, 1.08, r"Na$^+$", 0.13, WONG[2], 5.8)
ion(ax, 0.98, 0.62, r"Cl$^-$", 0.15, WONG[1], 5.8)
for (x, y) in [(0.12, 1.36), (0.84, 1.26), (0.13, 0.72), (0.50, 0.62), (1.22, 1.05),
               (0.74, 0.92), (0.20, 0.35), (1.26, 0.36)]:
    water(ax, x, y, rng.uniform(0, 360), bound=False)
co2(ax, 0.66, 0.30, 15)

# right: ms-eCPA+, water bound to the ions, one water bonded to CO2
xo = 1.86
ax.text(xo + 0.70, 1.60, "ms-eCPA+", ha="center", fontsize=7.2, color=WONG[5])
hydrated(ax, xo + 0.36, 1.10, r"Na$^+$", 0.235, 0.11, WONG[2], True)
hydrated(ax, xo + 1.02, 0.66, r"Cl$^-$", 0.255, 0.13, WONG[1], False)
for (x, y) in [(xo + 1.24, 1.36), (xo + 0.06, 0.60)]:
    water(ax, x, y, rng.uniform(0, 360), bound=False)
co2(ax, xo + 0.40, 0.30, 0)
water(ax, xo + 0.40, 0.52, 90, r=0.052, bound=True)
ax.plot([xo + 0.40, xo + 0.40], [0.345, 0.468], color="black", lw=1.2, ls=":", zorder=6)

ax.add_patch(FancyArrowPatch((1.44, 0.95), (1.82, 0.95), arrowstyle="-|>",
                             mutation_scale=9, lw=1.6, color="black"))
d = NUM["NaCl vapor pressure, 373-523 K"]
f = d["msecpa"] / d["msecpa_plus"]
ax.text(W / 2, 0.045, f"deviation of the brine vapor pressure: {f:.0f} times lower",
        ha="center", fontsize=6.2)

for ext in ("pdf", "png"):
    fig.savefig(paths.FIG / f"toc_before_after.{ext}", dpi=300)
