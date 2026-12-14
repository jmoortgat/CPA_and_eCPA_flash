#!/usr/bin/env python3
"""Paper IV: upper critical locus of salt-free CO2-H2O, model vs experiment.

For each parameter set (yh2o_sets.py) and each temperature on a dense grid
(default 480-650 K, 2 K), the two-phase indicator is evaluated on a
pressure grid (5-4000 bar, log-spaced). "Two-phase" means the same route
as every y_H2O prediction in the paper: fitting.predict.y_h2o (stability
test + flash over the feed ladder, Fortran backend) returns a water
content. Every change of the indicator between neighbouring grid
pressures is refined by bisection to 0.25 bar. The upper boundary at T is
the highest pressure with two phases (a 2->1 change going up in P).

Experimental critical curve: Toedheide & Franck, Z. Phys. Chem. N.F. 37
(1963) 387-401, Table 1b/c (critical points at 267, 268, 270, 275, 300,
350 C) and the text p. 387 (temperature minimum 266 C, 2450 bar; pure-water
critical point 374.15 C, 221.3 bar).

Validity check: every salt-free CO2 x and y row of GasBrineBench (quality
!= U, not lle-regime, 273-633 K, P <= 3500 bar) is evaluated for two-phase
by the same route; rows predicted one-phase are listed per set.

Usage:
  critical_curve.py --res RES --sets PUB,V2,V6 --cache DIR --fig FIGDIR [--workers 8]
  critical_curve.py ... --plot-only       (redraw from DIR/critical_<key>.json)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths                                           # noqa: E402  (sys.path, ECPA_GBB)
import yh2o_sets as S                                  # noqa: E402
R = S.R
from fitting import predict as pr                      # noqa: E402

# Toedheide & Franck 1963, Table 1b/c and p. 387; T in C, P in bar
TF63 = [(266.0, 2450.0), (267.0, 1890.0), (267.0, 3140.0), (268.0, 1620.0),
        (270.0, 1370.0), (275.0, 1080.0), (300.0, 608.0), (350.0, 333.0),
        (374.15, 221.3)]
PGRID = np.geomspace(5.0, 4000.0, 72)
TOL = 0.25

_PS = None


def two_phase(T, P):
    try:
        y = pr.y_h2o(float(T), float(P), np.zeros(6), "co2", "fortran")
    except Exception:
        return False
    return bool(np.isfinite(y))


def _init(ps):
    global _PS
    _PS = ps


def _scan_T(T):
    S.ensure(_PS)
    f = np.array([two_phase(T, p) for p in PGRID])
    trans = []
    for i in np.nonzero(f[1:] != f[:-1])[0]:
        lo, hi = PGRID[i], PGRID[i + 1]
        flo = f[i]
        while hi - lo > TOL:
            m = 0.5 * (lo + hi)
            if two_phase(T, m) == flo:
                lo = m
            else:
                hi = m
        # P at the two-phase side, and the direction (up = 2->1 with P up)
        trans.append({"P": float(lo if flo else hi), "kind": "upper" if flo else "lower"})
    return {"T": float(T), "flags": f.tolist(), "trans": trans,
            "P_upper": max([t["P"] for t in trans if t["kind"] == "upper"],
                           default=(float(PGRID[-1]) if f[-1] else None))}


def _rows_task(a):
    idx, pts = a
    S.ensure(_PS)
    return idx, [two_phase(T, P) for T, P in pts]


def data_rows():
    root = R.gbb.ensure() / "data"
    out = []
    for f, prop in (("solubility", "xc_saltfree"), ("y_h2o", "y_h2o")):
        d = pd.read_csv(root / f"{f}.csv")
        d = d[(d["gas"] == "co2") & (d["property"] == prop)]
        d = d[d[R.IONS].fillna(0).abs().sum(axis=1) == 0]
        d = d[~d["quality"].eq("U") & ~d["tag"].eq("lle-regime")]
        d = d[(d["T_K"] >= 273) & (d["T_K"] <= 633) & (d["P_bar"] <= 3500)]
        d = d[d["value"].notna() & (d["value"] > 0)]
        out.append(d.assign(block="x" if prop == "xc_saltfree" else "y"))
    return pd.concat(out, ignore_index=True)


def compute(ps, a, rows):
    T = np.arange(a.tmin, a.tmax + 1e-9, a.dT)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork"),
                             initializer=_init, initargs=(ps,)) as ex:
        scan = list(ex.map(_scan_T, T, chunksize=1))
        pts = list(zip(rows["T_K"].astype(float), rows["P_bar"].astype(float)))
        ch = [c for c in np.array_split(np.arange(len(pts)), 4 * a.workers) if len(c)]
        flags = np.zeros(len(pts), bool)
        for idx, v in ex.map(_rows_task, [(c, [pts[i] for i in c]) for c in ch]):
            flags[idx] = v
    one = rows[~flags]
    rec = {"set": S.describe([ps])[ps.key], "PGRID": PGRID.tolist(), "scan": scan,
           "rows_one_phase": one[["block", "source", "T_K", "P_bar", "value"]]
           .to_dict("records"),
           "row_two_phase": flags.tolist(), "n_rows": int(len(rows))}
    return rec


def validity(rec, rows):
    """Largest P-T region free of measured rows predicted one-phase.

    Reported as: T_all = highest T below which every row at every P is two-
    phase; and P_all = highest P below which every row at every T is two-
    phase. Both are measured on the rows."""
    ok = np.array(rec["row_two_phase"])
    T, P = rows["T_K"].to_numpy(float), rows["P_bar"].to_numpy(float)
    bad = ~ok
    if not bad.any():
        return {"n_one_phase": 0, "T_all": None, "P_all": None}
    T_all = float(T[bad].min())
    P_all = float(P[bad].min())
    return {"n_one_phase": int(bad.sum()),
            "one_phase_T": [float(T[bad].min()), float(T[bad].max())],
            "one_phase_P": [float(P[bad].min()), float(P[bad].max())],
            "rows_below_T_all": int((T < T_all).sum()),
            "T_all_first_bad": T_all, "P_all_first_bad": P_all,
            "sources": pd.Series(rows.loc[bad, "source"]).value_counts().to_dict()}


def exp_distance(rec):
    """Pressure offset of the model upper boundary at each measured critical
    point temperature (interpolated on the T grid), and the temperature of
    the model's minimum critical temperature is not reported (the upper
    boundary is a function of T only)."""
    Ts = np.array([s["T"] for s in rec["scan"]])
    Pu = np.array([np.nan if s["P_upper"] is None else s["P_upper"] for s in rec["scan"]])
    out = []
    for tc, pc in TF63:
        tk = tc + 273.15
        pm = float(np.interp(tk, Ts, Pu)) if Ts.min() <= tk <= Ts.max() else None
        out.append({"T_K": tk, "P_exp": pc, "P_model_upper": pm,
                    "dP": None if pm is None else pm - pc})
    return out


def plot(recs, sets, rows, figdir):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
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
        "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.fontset": "custom", "mathtext.rm": "DejaVu Sans:bold",
    "mathtext.it": "DejaVu Sans:italic:bold", "mathtext.bf": "DejaVu Sans:bold",
    "mathtext.default": "it",
    })
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    # Measured two-phase states are not plotted (co-author request): only the
    # measured critical points and the model critical curves are shown.
    # Shade the measured two-phase region: bounded by the critical points of
    # Todheide & Franck (1963), interpolated linearly in T and log P. The locus
    # has a temperature minimum near 539 K (2450 bar); above it the upper
    # branch (to 3140 bar at 540 K) is extrapolated to the top of the plot.
    tcK = np.array(sorted(((t + 273.15, p) for t, p in TF63), key=lambda q: (q[0], q[1])))
    lower = [q for q in tcK if q[1] <= 2450.0]            # T rising, P falling
    lower = np.array(sorted(lower, key=lambda q: q[0]))
    up = np.array([q for q in tcK if q[1] >= 2450.0])      # minimum and upper branch
    up = up[np.argsort(up[:, 1])]
    ptop = 5000.0
    slope = (up[-1, 0] - up[-2, 0]) / (up[-1, 1] - up[-2, 1])
    T_top = up[-1, 0] + slope * (ptop - up[-1, 1])

    def dense(pts, n=40):
        out = []
        for (t0, p0), (t1, p1) in zip(pts[:-1], pts[1:]):
            f = np.linspace(0.0, 1.0, n, endpoint=False)
            out.append(np.column_stack([t0 + f * (t1 - t0),
                                        np.exp(np.log(p0) + f * (np.log(p1) - np.log(p0)))]))
        out.append(np.array(pts[-1:]))
        return np.vstack(out)

    upper_path = dense(np.vstack([[[T_top, ptop]], up[::-1]]))   # top -> minimum
    lower_path = dense(lower)                                     # minimum -> water Tc
    poly = np.vstack([[[470.0, 0.0], [470.0, ptop]], upper_path, lower_path[1:],
                      [[lower_path[-1, 0], 0.0]]])
    ax.fill(poly[:, 0], poly[:, 1], color="0.88", lw=0, zorder=0)
    ax.text(0.97, 0.94, "one phase", transform=ax.transAxes, ha="right",
            va="top", fontsize=14, fontweight="bold", zorder=7)
    ax.text(0.04, 0.80, "two phases", transform=ax.transAxes,
            ha="left", va="center", fontsize=14, fontweight="bold", zorder=7)
    for s in sets:
        rec = recs[s.key]
        # upper boundary; split where it jumps (separate branches)
        T = np.array([x["T"] for x in rec["scan"]])
        P = np.array([np.nan if x["P_upper"] is None or x["P_upper"] >= PGRID[-1] - 1
                      else x["P_upper"] for x in rec["scan"]])
        ax.plot(T, P, color=s.color, ls=s.ls, lw=2.6, label=s.label, zorder=4)
    tc = np.array(TF63)
    ax.plot(tc[:, 0] + 273.15, tc[:, 1], ls="none", marker="*", ms=15, mfc="white",
            mec="black", mew=1.8, label="critical points,\nTödheide and Franck (1963)", zorder=6)
    ax.set_xlim(478, 652)
    ax.set_ylim(0, 3600)
    ax.set_xlabel(r"$T$ [K]")
    ax.set_ylabel(r"$P$ [bar]")
    ax.set_xticks([500, 540, 580, 620])
    ax.set_yticks([0, 1000, 2000, 3000])
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    for ext in ("png", "pdf"):
        fig.savefig(Path(figdir) / f"critical_curve.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(paths.V2R))
    ap.add_argument("--sets", default="PUB,V2")
    ap.add_argument("--cache", default=str(paths.CACHE))
    ap.add_argument("--fig", default=str(paths.FIG))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tmin", type=float, default=480.0)
    ap.add_argument("--tmax", type=float, default=650.0)
    ap.add_argument("--dT", type=float, default=2.0)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute even if the cache matches")
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    sets = S.get_sets(a.sets.split(","), a.res)
    rows = data_rows()
    recs, summ = {}, {}
    for ps in sets:
        f = cache / f"critical_{ps.key}.json"
        if a.plot_only or (not a.force and f.exists()
                           and json.loads(f.read_text())["set"]["src"] == ps.src):
            rec = json.loads(f.read_text())
        else:
            rec = compute(ps, a, rows)
            S.dump(rec, f)
        recs[ps.key] = rec
        summ[ps.key] = {"validity": validity(rec, rows), "vs_TF63": exp_distance(rec)}
        print(ps.key, json.dumps(summ[ps.key], indent=1), flush=True)
    S.dump(summ, cache / "critical_summary.json")
    plot(recs, sets, rows, a.fig)


if __name__ == "__main__":
    main()
