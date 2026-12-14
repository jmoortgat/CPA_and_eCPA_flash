#!/usr/bin/env python3
"""Paper IV: water content of the gas-rich phase, ms-eCPA vs ms-eCPA+.

Rows (GasBrineBench v1.1.1):
  co2   salt-free CO2 y_H2O rows of the binary fit (binary_iv.load_rows)
  ch4   salt-free CH4 y_H2O rows of the binary fit (binary_iv.load_rows)
  brine CO2 brine y_H2O rows tagged test-only (validation_iv 'val_co2_yh2o');
        never fitted by any set.
Validity range (critical_curve.py, published ms-eCPA, the smaller range):
  CO2 rows with T >= VAL_T and P >= VAL_P are outside it and are dropped
  from every AAD, for every set. A row is also dropped if any shown set
  predicts one phase for it (the count is reported; 0 expected inside).
Parameter sets: --sets (yh2o_sets.py). Sets without a final brine chain
(has_brine False) are left out of the brine figure and table.

Outputs in FIGDIR: yh2o_co2_parity, yh2o_co2_isotherms, yh2o_ch4_parity,
yh2o_ch4_isotherms, yh2o_brine_parity (.png, .pdf); in CACHE: per-row
predictions pred_<key>.csv and aad_tables.json.

usage: fig_yh2o_paper.py --res RES --sets PUB,V2,V6 --cache DIR --fig FIGDIR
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
import binary_iv as B                                  # noqa: E402
import validation_iv as V                              # noqa: E402
from fitting import predict as pr                      # noqa: E402

import matplotlib as mpl                               # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402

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

VAL_T, VAL_P = 520.0, 435.0          # outside: T >= 520 K and P >= 435 bar
BANDS = [(273, 323, "273-323 K"), (323, 373, "323-373 K"),
         (373, 473, "373-473 K"), (473, 700, "> 473 K")]
BAND_MK = ["o", "s", "^", "D"]
BAND_FILL = ["white", "0.75", "0.45", "black"]
BAND_EDGE = ["black", "black", "black", "0.5"]
FLOOR = 16.0                          # inter-laboratory scatter, % (median)
MARK = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "h", "*", "p", "d", "8"]
ISO = {"co2": [298.15, 323.15, 373.15, 423.15]}
_PS = None



_SPECIAL = {"DSOUZA": "D'Souza", "MULLER": "M\u00fcller", "MUELLER": "M\u00fcller",
            "TODHEIDE": "T\u00f6dheide", "BAMBERGE": "Bamberger", "BAMBERGER": "Bamberger",
            "OSULLIVAN": "O'Sullivan", "KIEPE": "Kiepe"}


def author(src):
    """First-author surname of a GasBrineBench source code (legend label)."""
    import re
    base = re.split(r"[(/_\d]", str(src).strip())[0].strip()
    key = base.upper()
    return _SPECIAL.get(key, base[:1].upper() + base[1:].lower())


# Publication year of each salt-free CO2 y_H2O source (GasBrineBench SOURCES.md)
YEAR = {"BAMBERGE": "2000", "Briones": "1987", "DOHRN": "1993", "DSOUZA": "1988",
        "HOU": "2013", "MULLER": "1988", "SAKO": "1991", "TAKENOUCHI": "1964",
        "TODHEIDE": "1963", "Valtz": "2004", "king": "1992", "Meyer": "2015"}


def author_labels(srcs):
    """Surname and year of each source (year from YEAR or from the source code)."""
    import re
    out = {}
    for s in srcs:
        m = re.search(r"(\d{4}[a-z]?)", str(s))
        y = YEAR.get(str(s)) or (m.group(1) if m else None)
        out[s] = f"{author(s)} ({y})" if y else author(s)
    return out


def _author_labels_old(srcs):
    """Surnames; add the year where two sources share a first author."""
    import re
    names = {s: author(s) for s in srcs}
    out = {}
    for s in srcs:
        if sum(1 for t in srcs if names[t] == names[s]) > 1:
            m = re.search(r"(\d{4}[a-z]?)", str(s))
            out[s] = f"{names[s]} {m.group(1)}" if m else names[s]
        else:
            out[s] = names[s]
    return out

def rows_all():
    root = R.gbb.ensure()
    out = {"co2": B.load_rows("co2")["y"], "ch4": B.load_rows("ch4")["y"],
           "brine": V.build(root)["val_co2_yh2o"]}
    return {k: d.reset_index(drop=True) for k, d in out.items()}


def _init(ps):
    global _PS
    _PS = ps


def _pred(a):
    kind, recs = a
    S.ensure(_PS)
    out = []
    for r in recs:
        try:
            if kind == "curve":
                gas, T, P = r
                v = pr.y_h2o(T, P, np.zeros(6), gas, "fortran")
            else:
                v = pr.predict_family(f"{r['gas']}_yh2o", pd.Series(r), "fortran")
        except Exception:
            v = np.nan
        out.append(v if np.isfinite(v) else np.nan)
    return out


def run(ps, jobs, n):
    ch = [c for c in np.array_split(np.arange(len(jobs[1])), 4 * n) if len(c)]
    with ProcessPoolExecutor(n, mp_context=mp.get_context("fork"),
                             initializer=_init, initargs=(ps,)) as ex:
        parts = list(ex.map(_pred, [(jobs[0], [jobs[1][i] for i in c]) for c in ch]))
    return np.array([v for p in parts for v in p], float)


def band_of(T):
    for i, (a, b, _) in enumerate(BANDS):
        if (T >= a if i == 0 else T > a) and T <= b:
            return i
    return len(BANDS) - 1


def aad(p, o):
    return float(100 * np.mean(np.abs(p / o - 1)))


def table(d, keys, mask):
    t = {}
    for k in keys:
        p, o = d[f"pred_{k}"].to_numpy(), d["value"].to_numpy()
        t[k] = {"all": [aad(p[mask], o[mask]), int(mask.sum())]}
        for i, (_, _, lab) in enumerate(BANDS):
            m = mask & (d["band"].to_numpy() == i)
            t[k][lab] = [aad(p[m], o[m]), int(m.sum())] if m.any() else [None, 0]
    return t


def parity(d, sets, mask, fname, tab, xlab):
    n = len(sets)
    fig = plt.figure(figsize=(4.6 * n + 4.8, 5.0))
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [1.15], wspace=0.12)
    o = d["value"].to_numpy()
    lo, hi = 10 ** np.floor(np.log10(o[mask].min() * 0.7)), 1.0
    ax0 = None
    for j, s in enumerate(sets):
        ax = fig.add_subplot(gs[j], sharey=ax0) if ax0 else fig.add_subplot(gs[j])
        ax0 = ax0 or ax
        xx = np.array([lo, hi])
        ax.plot(xx, xx, color="black", lw=1.6)
        ax.plot(xx, xx * (1 + FLOOR / 100), color="0.4", ls="--", lw=1.4)
        ax.plot(xx, xx * (1 - FLOOR / 100), color="0.4", ls="--", lw=1.4)
        p = d[f"pred_{s.key}"].to_numpy()
        for i in range(len(BANDS)):
            m = mask & (d["band"].to_numpy() == i)
            if m.any():
                ax.plot(o[m], p[m], ls="none", marker=BAND_MK[i], mfc=BAND_FILL[i],
                        mec=BAND_EDGE[i], mew=1.2, ms=6.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        tk = [10.0 ** e for e in range(int(np.log10(lo)), 0)]
        ax.set_xticks(tk)
        ax.set_xticks([], minor=True)
        ax.set_xlabel(xlab)
        if j == 0:
            ax.set_ylabel(r"$y_\mathbf{H_2O}$ model [-]")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.text(0.04, 0.95, f"({'abcdef'[j]}) {s.label}\nAAD {tab[s.key]['all'][0]:.1f} %",
                transform=ax.transAxes, va="top", fontsize=12, fontweight="bold")
    h = [plt.Line2D([], [], ls="none", marker=BAND_MK[i], mfc=BAND_FILL[i],
                    mec=BAND_EDGE[i], mew=1.2, ms=8, label=BANDS[i][2]) for i in range(4)]
    h.append(plt.Line2D([], [], color="0.4", ls="--", lw=1.4, label=f"±{FLOOR:.0f} %"))
    ax0.legend(handles=h, loc="lower right", fontsize=10.5, handletextpad=0.3)
    # bars: AAD by T band
    axb = fig.add_subplot(gs[n])
    w = 0.8 / n
    x = np.arange(len(BANDS))
    hatch = ["", "//", "xx", ".."]
    top = 0
    for j, s in enumerate(sets):
        v = [tab[s.key][b[2]][0] or 0 for b in BANDS]
        top = max(top, max(v))
        axb.bar(x + (j - (n - 1) / 2) * w, v, w, color=s.color, edgecolor="black",
                lw=1.4, hatch=hatch[j], label=s.label, alpha=0.9)
    axb.axhline(FLOOR, color="0.4", ls="--", lw=1.4)
    axb.set_xticks(x)
    axb.set_xticklabels(["273-\n323", "323-\n373", "373-\n473", ">473"], fontsize=12)
    axb.set_xlabel(r"$T$ band [K]")
    axb.yaxis.tick_right()
    axb.yaxis.set_label_position("right")
    axb.set_ylabel("AAD [%]")
    axb.set_ylim(0, top * 1.45)
    axb.legend(loc="upper left", fontsize=10, ncol=1)
    axb.text(0.96, 0.95, f"({'abcdef'[n]})", transform=axb.transAxes, ha="right", va="top",
             fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(f"{fname}.{ext}")
    plt.close(fig)


def iso_scatter(d, Ts, win=2.0, wide=12.0):
    """Median inter-laboratory scatter (%) of the rows at each isotherm:
    interlab.pairwise_spreads (gas-brine EoS benchmark) on the rows inside the
    validity range; comparisons within `win` K of the isotherm, or within
    `wide` K when there are none."""
    from interlab import pairwise_spreads
    d = d[~((d["T_K"] >= VAL_T) & (d["P_bar"] >= VAL_P))]
    rows = [{"source": r.source, "gas": "g", "T": float(r.T_K), "P": float(r.P_bar),
             "m": float(r.value), "urel": None, "mi": (0.0,) * 6} for r in d.itertuples()]
    comps = pairwise_spreads(rows)
    out = {}
    for T in Ts:
        c = [x for x in comps if abs(x["T"] - T) <= win] or \
            [x for x in comps if abs(x["T"] - T) <= wide]
        out[T] = dict(pct=100 * float(np.median([x["rel_spread"] for x in c])) if c else None,
                      n=len(c), pairs=len({tuple(sorted((x["src_interp"], x["src_point"])))
                                           for x in c}))
    return out


def isotherms(d, sets, curves, P, Ts, fname, gas):
    sc = iso_scatter(d, Ts)
    kplus = next((s.key for s in sets if s.label == "ms-eCPA+"), None)
    fig, axs = plt.subplots(1, len(Ts), figsize=(4.3 * len(Ts), 5.0), sharey=True)
    srcs = sorted(d[d["T_K"].apply(lambda t: min(abs(t - x) for x in Ts) <= 2)]["source"].unique())
    smk = {s: MARK[i % len(MARK)] for i, s in enumerate(srcs)}
    for i, (T, ax) in enumerate(zip(Ts, axs)):
        f = sc[T]["pct"]
        if kplus is not None and f is not None:
            c = np.asarray(curves[kplus][i], float)
            ax.fill_between(P, c * (1 - f / 100), c * (1 + f / 100), color="0.87",
                            lw=0, zorder=0)
            ax.text(0.95, 0.95, f"\u00b1{f:.0f} %", transform=ax.transAxes, ha="right",
                    va="top", fontweight="bold", fontsize=12)
        for s in sets:
            ax.plot(P, curves[s.key][i], color=s.color, ls=s.ls)
        g = d[np.abs(d["T_K"] - T) <= 2]
        for src, gg in g.groupby("source"):
            ax.plot(gg["P_bar"], gg["value"], ls="none", marker=smk[src], mfc="0.7",
                    mec="black", mew=1.2, ms=7, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(P.min(), P.max())
        ax.set_xlabel(r"$P$ [bar]")
        ax.text(0.05, 0.05, f"({'abcdef'[i]}) {T:.0f} K", transform=ax.transAxes,
                fontweight="bold")
    axs[0].set_ylabel(r"$y_\mathbf{H_2O}$ [-]")
    h1 = [plt.Line2D([], [], color=s.color, ls=s.ls, label=s.label) for s in sets]
    lab = author_labels(srcs)
    h1.append(mpl.patches.Patch(color="0.87", label="ms-eCPA+ \u00b1 inter-lab. scatter"))
    h2 = [plt.Line2D([], [], ls="none", marker=smk[s], mfc="0.7", mec="black", mew=1.2,
                     label=lab[s]) for s in srcs]
    fig.subplots_adjust(wspace=0.06)
    top = axs[0].get_position().y1
    fig.legend(handles=h1, loc="lower center", ncol=len(h1),
               bbox_to_anchor=(0.5, top + 0.01), handlelength=3.0)
    fig.legend(handles=h2, loc="upper center", ncol=min(6, len(h2)),
               bbox_to_anchor=(0.5, -0.01), fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(f"{fname}.{ext}")
    plt.close(fig)
    Path(f"{fname}_scatter.json").write_text(json.dumps({str(k): v for k, v in sc.items()}, indent=1))


def pick_T(d, n=4):
    t = d["T_K"].round(0)
    return sorted(t.value_counts().index[:n].astype(float) + 0.15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(paths.V2R))
    ap.add_argument("--sets", default="PUB,V2")
    ap.add_argument("--cache", default=str(paths.CACHE))
    ap.add_argument("--fig", default=str(paths.FIG))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="recompute even if the cache matches")
    a = ap.parse_args()
    cache, figd = Path(a.cache), Path(a.fig)
    cache.mkdir(parents=True, exist_ok=True)
    sets = S.get_sets(a.sets.split(","), a.res)
    rows = rows_all()
    Pc = np.geomspace(1.0, 700.0, 90)
    iso = {"co2": ISO["co2"], "ch4": pick_T(rows["ch4"])}
    curves = {g: {} for g in iso}
    for ps in sets:
        f = cache / f"pred_{ps.key}.json"
        if not a.force and f.exists() and json.loads(f.read_text())["src"] == ps.src:
            rec = json.loads(f.read_text())
        else:
            rec = {"src": ps.src}
            for k, d in rows.items():
                if k == "brine" and not ps.has_brine:
                    rec[k] = [None] * len(d)
                    continue
                rec[k] = run(ps, ("row", d.to_dict("records")), a.workers).tolist()
            for g, Ts in iso.items():
                pts = [(g, T, p) for T in Ts for p in Pc]
                rec[f"curve_{g}"] = run(ps, ("curve", pts), a.workers).tolist()
            S.dump(rec, f)
        for k, d in rows.items():
            d[f"pred_{ps.key}"] = np.array([np.nan if v is None else v for v in rec[k]], float)
        for g, Ts in iso.items():
            curves[g][ps.key] = np.array(rec[f"curve_{g}"], float).reshape(len(Ts), len(Pc))
    out = {"validity": f"CO2 rows with T >= {VAL_T} K and P >= {VAL_P} bar excluded",
           "sets": S.describe(sets), "tables": {}, "dropped": {}}
    for k, d in rows.items():
        d["band"] = d["T_K"].apply(band_of)
        sh = [s for s in sets if k != "brine" or s.has_brine]
        inside = np.ones(len(d), bool)
        if k in ("co2", "brine"):
            inside = ~((d["T_K"] >= VAL_T) & (d["P_bar"] >= VAL_P)).to_numpy()
        fin = np.all([np.isfinite(d[f"pred_{s.key}"]) for s in sh], axis=0)
        mask = inside & fin
        out["dropped"][k] = {"n": len(d), "outside_range": int((~inside).sum()),
                             "inside_one_phase": int((inside & ~fin).sum()),
                             "one_phase_by_set": {s.key: int((inside & ~np.isfinite(
                                 d[f"pred_{s.key}"])).sum()) for s in sh}}
        out["tables"][k] = table(d, [s.key for s in sh], mask)
        # own-range AAD for each set (all rows it predicts two-phase)
        out["tables"][k + "_own_range"] = {
            s.key: [aad(d[f"pred_{s.key}"].to_numpy()[np.isfinite(d[f"pred_{s.key}"])],
                        d["value"].to_numpy()[np.isfinite(d[f"pred_{s.key}"])]),
                    int(np.isfinite(d[f"pred_{s.key}"]).sum())] for s in sh}
        d.to_csv(cache / f"rows_{k}.csv", index=False)
        lab = {"co2": r"$y_\mathbf{H_2O}$ exp. [-]", "ch4": r"$y_\mathbf{H_2O}$ exp. [-]",
               "brine": r"$y_\mathbf{H_2O}$ exp. [-]"}[k]
        parity(d, sh, mask, str(figd / f"yh2o_{k}_parity"), out["tables"][k], lab)
    for g, Ts in iso.items():
        isotherms(rows[g], sets, curves[g], Pc, Ts, str(figd / f"yh2o_{g}_isotherms"), g)
    S.dump(out, cache / "aad_tables.json")
    print(json.dumps({k: v for k, v in out.items() if k != "sets"}, indent=1))


if __name__ == "__main__":
    main()
