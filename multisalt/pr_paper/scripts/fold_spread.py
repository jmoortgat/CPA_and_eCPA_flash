"""Spread of every fitted parameter over the ten laboratory-held-out fits,
relative to its bracket width, for ms-eCPA+ (SRK) and ms-eCPA+(PR).

Inputs: the fit records of ../fits (fits.record, fits.fold_records(..., as_published=True):
the published numbers used the fold fits of the control run, whose ms-eCPA+(PR) fold 2 is a
second fit of that fold; the cross-validation scores use the first).
Brackets: recovered from each fit's own (x_best, z_best) pair, z = 1 + (x - lo)/(hi - lo),
using the all-data fit and the fold with the largest z difference, and checked against the
other folds and against the brackets stored in the fit record.
Also: the move of each parameter from the common warm start (all eleven fits start there).
Functions k13(T), beta13(T), k12(T) on 273.15-473.15 K: fold min/max and SD.
Output: ../results_cache/fold_spread.json.
    python3 fold_spread.py [OUT.json]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fits  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(__file__).resolve().parents[1] / "results_cache" / "fold_spread.json"
ENT = {"srk": "srk", "pr": "pr"}
TC3, TC1 = 304.4, 647.29          # ms_ecpa.parameters Tc3, Tc1
T = np.linspace(273.15, 473.15, 41)
LAWS = {"k13": ("Ak13", "Bk13", "Ck13", TC3), "beta13": ("CO2X_B0", "CO2X_B1", "CO2X_B2", TC3),
        "k12": ("Ak12", "Bk12", "Ck12", TC1)}
TRANSFER = lambda n: n.startswith("tr_")


def group(n):
    if n.startswith(("sig_", "Rb_", "dU_", "BPen_", "alpha0", "s_hyd", "alfa_", "Talfa_")):
        return "water-ion"
    if n.startswith(("A_co2", "B_co2")):
        return "CO2-ion"
    if n.startswith(("A_ch4", "B_ch4")):
        return "CH4-ion"
    if n.startswith("born_"):
        return "Born(T)"
    if n.startswith("tr_"):
        return "transfer gas"
    return "water-gas binary"


def law(x, a, b, c, tc):
    t = T / tc
    return x[a] * t ** 2 + x[b] * t + x[c]


def main():
    out = {}
    for m, e in ENT.items():
        A = fits.record(e)
        F = fits.fold_records(e, as_published=True)
        names = A["param_names"]
        xa = np.array([A["x_best"][k] for k in names])
        za = np.array(A["z_best"])
        xf = np.array([[f["x_best"][k] for k in names] for f in F])
        zf = np.array([f["z_best"] for f in F])
        x0 = np.array([A["start"]["x0"][k] for k in names])
        # brackets from (x, z) of the all-data fit and the fold with the largest z difference
        j = np.argmax(np.abs(zf - za), axis=0)
        width = (xf[j, range(len(names))] - xa) / (zf[j, range(len(names))] - za)
        lo = xa - (za - 1) * width
        # check: every fold reproduces its z with these brackets
        zchk = 1 + (xf - lo) / width
        zerr = float(np.nanmax(np.abs(zchk - zf)))
        cb = {r["name"]: (r["lo"], r["hi"]) for r in A["brackets"]}
        berr = max(abs(cb[n][1] - cb[n][0] - w) / abs(w) for n, w in zip(names, width) if n in cb)
        rows = []
        for i, n in enumerate(names):
            d = xf[:, i] - xa[i]
            rows.append(dict(
                name=n, group=group(n), in_71=not TRANSFER(n), lo=float(lo[i]), hi=float(lo[i] + width[i]),
                x_all=float(xa[i]), x_start=float(x0[i]),
                move_from_start_pct=float(100 * (xa[i] - x0[i]) / width[i]),
                fold_sd_pct=float(100 * np.std(xf[:, i], ddof=1) / width[i]),
                fold_range_pct=float(100 * (xf[:, i].max() - xf[:, i].min()) / width[i]),
                fold_maxdev_from_all_pct=float(100 * np.max(np.abs(d)) / width[i]),
                fold_cv_rel_pct=float(100 * np.std(xf[:, i], ddof=1) / abs(xa[i])) if xa[i] else None,
                at_bound=bool(min(za[i] - 1, 2 - za[i]) < 1e-3)))
        funcs = {}
        for key, (a, b, c, tc) in LAWS.items():
            fa = law(A["x_best"], a, b, c, tc)
            ff = np.array([law(f["x_best"], a, b, c, tc) for f in F])
            fs = law(A["start"]["x0"], a, b, c, tc)
            funcs[key] = dict(T=T.tolist(), all=fa.tolist(), fold_min=ff.min(0).tolist(),
                              fold_max=ff.max(0).tolist(), fold_sd=ff.std(0, ddof=1).tolist(),
                              max_fold_range=float((ff.max(0) - ff.min(0)).max()),
                              max_fold_sd=float(ff.std(0, ddof=1).max()),
                              max_abs_dev_all=float(np.abs(ff - fa).max()),
                              range_all=[float(fa.min()), float(fa.max())],
                              max_move_from_start=float(np.abs(fa - fs).max()),
                              folds=ff.tolist())
            # coefficient spread vs function spread
            for q in (a, b, c):
                r = next(r for r in rows if r["name"] == q)
                funcs[key].setdefault("coef_fold_sd_pct_bracket", {})[q] = r["fold_sd_pct"]
        main71 = [r for r in rows if r["in_71"]]
        summ = dict(
            n_params=len(names), n_main=len(main71),
            bracket_check_max_z_error=zerr, bracket_vs_compare_json_max_rel=float(berr),
            n_fold_sd_lt_1pct=sum(r["fold_sd_pct"] < 1 for r in main71),
            n_fold_sd_lt_0p1pct=sum(r["fold_sd_pct"] < 0.1 for r in main71),
            n_fold_range_gt_5pct=sum(r["fold_range_pct"] > 5 for r in main71),
            max_fold_sd_pct=max(r["fold_sd_pct"] for r in main71),
            max_fold_range_pct=max(r["fold_range_pct"] for r in main71),
            median_fold_sd_pct=float(np.median([r["fold_sd_pct"] for r in main71])),
            max_move_from_start_pct=max(abs(r["move_from_start_pct"]) for r in main71),
            median_move_from_start_pct=float(np.median([abs(r["move_from_start_pct"]) for r in main71])),
            n_at_bound=sum(r["at_bound"] for r in main71),
            by_group={g: dict(n=sum(r["group"] == g for r in main71),
                              max_fold_sd_pct=max([r["fold_sd_pct"] for r in main71 if r["group"] == g] or [0]),
                              max_fold_range_pct=max([r["fold_range_pct"] for r in main71 if r["group"] == g] or [0]))
                      for g in sorted({r["group"] for r in main71})},
            largest_fold_range=sorted(((r["name"], round(r["fold_range_pct"], 2)) for r in main71),
                                      key=lambda t: -t[1])[:10],
            cost_all=A["cost"], cost_folds=[f["cost"] for f in F],
            # the fit records keep the evaluation counts of the all-data fit only
            ls_iterations=[A["ls"]["nfev"]] + [f["ls"]["nfev"] if "ls" in f else None for f in F],
            nfev_total=[A["nfev_total"]] + [f.get("nfev_total") for f in F])
        out[m] = dict(summary=summ, params=rows, functions=funcs)
        print(m, json.dumps(summ, indent=1))
        for k, v in funcs.items():
            print(" ", k, "range(all)", np.round(v["range_all"], 3), "max fold range %.4f" % v["max_fold_range"],
                  "max fold sd %.4f" % v["max_fold_sd"], "move from start %.4f" % v["max_move_from_start"],
                  {q: round(s, 2) for q, s in v["coef_fold_sd_pct_bracket"].items()})
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
