"""Counts behind the SI table of fit, scored and held-out data points per property, with the
publications and laboratories behind them, and the laboratory-weighted SRK - PR differences
(Reviewer 2, point 8).

Inputs: the final fits (../fits: fit subsample, fold sizes, model values at every data point),
GasBrineBench v1.2.0 (gbb12), the laboratory grouping and folds (cvlib), and
../results_cache/compare.json (regression check of the Table 1 intervals).
The selection of data points and the bootstrap are those of make_compare.py.

    python3 r28_counts.py
-> ../results_cache/r28_counts.json, r28_counts.log; ../tables/tab_r28_counts_rows.tex
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import cvlib as CP
import fits
import gbb12

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results_cache"
TAB = HERE.parent / "tables"

ENTRANT = {"srk": "ecpa_plus_v2_born_f", "pr": "ecpa_plus_pr_born_f"}
START = "warm"
IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
B, SEED = 4000, 0


# ------------------------------------------------ copies from make_compare.py
def _salt(r):
    m = {k: float(r[k] or 0) for k in IONS}
    nz = [k for k, v in m.items() if v > 0]
    if not nz:
        return "salt-free"
    if len(nz) > 2:
        return "mixed"
    for ion, s in (("m_SO4", "Na2SO4"), ("m_Ca", "CaCl2"), ("m_Mg", "MgCl2"), ("m_K", "KCl"),
                   ("m_Na", "NaCl")):
        if m[ion] > 0:
            return s
    return "?"


def _scores(model, fold=None):
    d = fits.score_frame(model, fold)
    for c in IONS + ["T_K", "P_bar", "value", "pred"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["salt"] = [_salt(r) for _, r in d[IONS].iterrows()]
    return d


def _common(D):
    a, b = D["srk"], D["pr"]
    m = a.merge(b[["row_id", "status", "pred"]], on="row_id", suffixes=("", "_pr"))
    m = m.rename(columns={"pred": "p_srk"}).rename(columns={"pred_pr": "p_pr"})
    m["ok"] = (m.status == "ok") & (m.status_pr == "ok")
    m = m[m["reliable"].astype(str).str.lower() == "true"].reset_index(drop=True)
    return m


def _boot(diff, groups, B=B, seed=SEED):
    """make_compare._boot: point-weighted mean, whole laboratories resampled."""
    d = np.asarray(diff, float)
    g = np.unique(groups, return_inverse=True)[1]
    n_g, s_g = np.bincount(g), np.bincount(g, weights=d)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(n_g), np.ones(len(n_g)) / len(n_g), size=B)
    boot = (w @ s_g) / (w @ n_g)
    return dict(mean=float(d.mean()), lo=float(np.percentile(boot, 2.5)),
                hi=float(np.percentile(boot, 97.5)), n=int(len(d)), labs=int(len(n_g)))


def _boot_eq(diff, groups, B=B, seed=SEED):
    """Sensitivity: every laboratory weighted equally.  Statistic = mean over laboratories of
    the per-laboratory mean of d; one resample draws L laboratories with replacement (same
    random weights as _boot for the same seed) and averages their per-laboratory means."""
    d = np.asarray(diff, float)
    g = np.unique(groups, return_inverse=True)[1]
    n_g, s_g = np.bincount(g), np.bincount(g, weights=d)
    lab_mean = s_g / n_g
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(n_g), np.ones(len(n_g)) / len(n_g), size=B)
    boot = (w @ lab_mean) / len(n_g)
    return dict(mean=float(lab_mean.mean()), lo=float(np.percentile(boot, 2.5)),
                hi=float(np.percentile(boot, 97.5)), n=int(len(d)), labs=int(len(n_g)))


# ------------------------------------------------ fit subsample -> score row ids
def _fileidx_to_rowid():
    """bench assemble_comparison._fileidx_to_rowid: 'file.csv#i' -> scoring row_id."""
    mp = {}
    for fname in gbb12.DATA_FILES:
        df = pd.read_csv(gbb12.DATA_DIR / fname, dtype=str, keep_default_na=False)
        for i, vals in enumerate(df[gbb12.ID_FIELDS].itertuples(index=False, name=None)):
            mp[f"{fname}#{i}"] = hashlib.md5("|".join(vals).encode()).hexdigest()[:16]
    return mp


def _fit_ids(ck, mp):
    keep = [i for i in ck["selected_row_ids"] if i not in set(ck["dropped_row_ids"])]
    assert len(keep) == ck["n_rows_fit"]
    return keep, {mp[i] for i in keep}


def main():
    log = []
    say = lambda *a: (print(*a), log.append(" ".join(map(str, a))))
    D = {m: _scores(m) for m in ("srk", "pr")}
    d = _common(D)
    ok = d.ok.to_numpy()
    gmap = CP.cv.source_group_map()
    with open(CP.cv.GROUPS_CSV, newline="") as f:
        pmap = {r["source"]: r["paper"] for r in csv.DictReader(f)}
    d["lab"] = [gmap.get(s, s) for s in d.source]
    d["pub"] = [pmap.get(s, s) for s in d.source]
    grp = d.lab.to_numpy()

    # fit subsample of the fit to all data (same for SRK and PR: checked)
    mp = _fileidx_to_rowid()
    ck = {m: fits.record(m) for m in ENTRANT}
    keep_s, fit_s = _fit_ids(ck["srk"], mp)
    keep_p, fit_p = _fit_ids(ck["pr"], mp)
    assert fit_s == fit_p, "SRK and PR fit subsamples differ"
    fit_ids = fit_s
    allrid = set(D["srk"].row_id)
    n_fit_total = len(keep_s)
    n_fit_in_scores = len(fit_ids & allrid)
    fitonly = [i for i in keep_s if mp[i] not in allrid]
    # the fit-only targets (Pitzer-Mayorga, Schlaikjer, Haas) are in the fit but not in the score files
    say(f"fit subsample {n_fit_total} points; {n_fit_in_scores} of them are measurements in the score "
        f"file; {len(fitonly)} are fit-only calculated targets")
    fo_by = {}
    for i in fitonly:
        fo_by[i.split("#")[0]] = fo_by.get(i.split("#")[0], 0) + 1
    say("fit-only targets by file:", fo_by)
    d["infit"] = d.row_id.isin(fit_ids)

    # fold subsamples: sizes
    fold_n = {m: [f["n_rows_fit"] for f in fits.fold_records(m, as_published=False)]
                  for m in ENTRANT}
    say("fold-fit subsample sizes:", fold_n)

    # held-out pairs (make_compare._ci, held-out part)
    A, cvm = CP.A, CP.cv
    fmap = cvm.fold_map()
    h = {}
    for mdl in ("srk", "pr"):
        parts, cvc = [], None
        for fo in range(10):
            df = A._prep(fits.score_frame(mdl, fo), gmap)
            if cvc is None:
                cg = df.groupby(["cell_fam", "gas"]).group.nunique()
                cvc = {c for c, n in cg.items() if n >= cvm.MIN_GROUPS}
            df = df[A.heldout_mask(df, fo, fmap, cvc) & (df.status == "ok") & df.dev.notna()]
            df = df[df["reliable"].astype(str).str.lower() == "true"]
            df = df.assign(fold=fo)
            parts.append(df[["row_id", "gas", "property", "group", "dev", "fold"]])
        h[mdl] = pd.concat(parts)          # paired on the data-row position (make_compare._ci)
    say("cross-validated cells:", sorted(cvc))
    J = h["srk"].join(h["pr"][["dev"]], rsuffix="_pr", how="inner")
    held_ids = set(J.row_id)

    # ------------------------------------------------ cells (make_compare._ci + enthalpy)
    sf = (d.salt == "salt-free").to_numpy()
    P, G = d.property.to_numpy(), d.gas.to_numpy()
    T, Pb = d.T_K.to_numpy(float), d.P_bar.to_numpy(float)
    crit = (G == "co2") & (T >= 520) & (Pb >= 435)
    rel = lambda k: np.abs(d[f"p_{k}"].to_numpy(float) - d.value.to_numpy(float)) / np.abs(d.value.to_numpy(float)) * 100
    ab = lambda k: np.abs(d[f"p_{k}"].to_numpy(float) - d.value.to_numpy(float))
    sol = P == "solubility_molality"
    cells = [  # (key in compare.json ci, label for the SI table, mask, deviation)
        ("CO2 x, salt-free", r"\ce{CO2} in water, $x$", (P == "xc_saltfree") & (G == "co2") & sf & ~crit, rel),
        ("CO2 y_H2O, salt-free", r"\ce{CO2}-rich phase, $y_\mathrm{H_2O}$", (P == "y_h2o") & (G == "co2") & sf & ~crit, rel),
        ("CO2 in brine", r"\ce{CO2} in brines", sol & (G == "co2") & ~sf, rel),
        ("CO2 mixed brines", r"\ce{CO2} in mixed brines", sol & (G == "co2") & (d.salt == "mixed").to_numpy(), rel),
        ("CH4 x, salt-free", r"\ce{CH4} in water, $x$", (P == "xc_saltfree") & (G == "ch4") & sf, rel),
        ("CH4 y_H2O, salt-free", r"\ce{CH4}-rich phase, $y_\mathrm{H_2O}$", (P == "y_h2o") & (G == "ch4") & sf, rel),
        ("CH4 in brine", r"\ce{CH4} in brines", sol & (G == "ch4") & ~sf, rel),
        ("N2 solubility", r"\ce{N2} solubility", sol & (G == "n2"), rel),
        ("H2 solubility", r"\ce{H2} solubility", sol & (G == "h2"), rel),
        ("C2H6 solubility", r"\ce{C2H6} solubility", sol & (G == "c2h6"), rel),
        ("C3H8 solubility", r"\ce{C3H8} solubility", sol & (G == "c3h8"), rel),
        ("density", "Brine density", P == "rho", rel),
        ("osmotic coefficient (abs)", "Osmotic coefficient", P == "phi_osm", ab),
        ("vapor-pressure ratio (abs)", "Vapor-pressure ratio", P == "psat_ratio", ab),
        ("dissolution enthalpy (abs)", r"\ce{CO2} dissolution enthalpy", (P == "dh_sol") & (G == "co2"), ab),
    ]
    # note on "CO2 in brine": make_compare's ~sf includes mixed brines; the Table 1 label is
    # "single-salt brines" but the mask is all brines (checked below against compare.json n).
    cmp = json.loads((RES / "compare.json").read_text())
    out = {"run": "final fits (../fits)", "fit_subsample_total": n_fit_total, "fit_subsample_measurements": n_fit_in_scores,
           "fit_only_targets": len(fitonly), "fit_only_by_file": fo_by, "fold_fit_sizes": fold_n,
           "cells": {}, "sensitivity": {}}

    def dups(sub):
        """repeated measurements: data points of one property at an identical state
        (gas, T to 0.01 K, P to 0.001 bar, the six molalities to 1e-6)."""
        k = sub.assign(Tk=sub.T_K.round(2), Pk=sub.P_bar.fillna(-1.0).round(3),
                       **{f"q{c}": sub[c].round(6) for c in IONS})
        key = ["gas", "property", "Tk", "Pk"] + [f"q{c}" for c in IONS]
        same_lab = k.groupby(key + ["lab"]).size()
        all_lab = k.groupby(key).agg(n=("lab", "size"), L=("lab", "nunique"))
        # data lines that occur twice in GasBrineBench have one row_id; the SRK x PR merge
        # (make_compare._common) then counts them 4 times instead of 2
        return dict(states=int(len(all_lab)), merge_repeats=int(sub.row_id.duplicated().sum()),
                    pts_repeated_within_lab=int(same_lab[same_lab > 1].sum()),
                    states_repeated_within_lab=int((same_lab > 1).sum()),
                    pts_at_states_shared_by_labs=int(all_lab.n[all_lab.L > 1].sum()),
                    states_shared_by_labs=int((all_lab.L > 1).sum()))

    for key, lab, m, f in cells:
        m = m & ok
        sub = d[m]
        fit = sub[sub.infit]
        nf = sub[~sub.infit]
        ho = sub[sub.row_id.isin(held_ids)]
        lab_n = sub.lab.value_counts()
        e_s, e_p = f("srk")[m], f("pr")[m]
        rec = dict(label=lab, n=int(len(sub)), labs=int(sub.lab.nunique()), pubs=int(sub.pub.nunique()),
                   fit_n=int(len(fit)), fit_labs=int(fit.lab.nunique()),
                   notfit_n=int(len(nf)), notfit_labs=int(nf.lab.nunique()),
                   held_n=int(len(ho)), held_labs=int(ho.lab.nunique()),
                   largest_lab=str(lab_n.index[0]), largest_lab_share=float(lab_n.iloc[0] / len(sub)),
                   median_lab_n=float(lab_n.median()), min_lab_n=int(lab_n.min()),
                   aad_srk=float(e_s.mean()), aad_pr=float(e_p.mean()),
                   aad_srk_fitpts=float(e_s[sub.infit.to_numpy()].mean()) if len(fit) else None,
                   aad_pr_fitpts=float(e_p[sub.infit.to_numpy()].mean()) if len(fit) else None,
                   aad_srk_notfit=float(e_s[~sub.infit.to_numpy()].mean()) if len(nf) else None,
                   aad_pr_notfit=float(e_p[~sub.infit.to_numpy()].mean()) if len(nf) else None,
                   **dups(sub))
        out["cells"][key] = rec
        if key in cmp["ci"] and key != "dissolution enthalpy (abs)":
            diff = e_s - e_p
            pw = _boot(diff, grp[m])
            eq = _boot_eq(diff, grp[m])
            ref = cmp["ci"][key]
            assert pw["n"] == ref["n"] and pw["labs"] == ref["labs"], (key, pw, ref)
            assert abs(pw["lo"] - ref["lo"]) < 1e-9 and abs(pw["hi"] - ref["hi"]) < 1e-9, (key, pw, ref)
            out["sensitivity"][key] = dict(point_weighted=pw, lab_weighted=eq)

    # held-out lines of Table 1
    for gas in ("co2", "ch4", "h2"):
        for prop in ("solubility_molality", "y_h2o"):
            s = J[(J.gas == gas) & (J.property == prop)]
            key = f"held out {gas.upper()} {prop}"
            if len(s) < 5:
                continue
            diff = (s.dev.abs() - s.dev_pr.abs()).to_numpy()
            pw = _boot(diff, s.group.to_numpy())
            eq = _boot_eq(diff, s.group.to_numpy())
            ref = cmp["ci"][key]
            assert pw["n"] == ref["n"] and abs(pw["lo"] - ref["lo"]) < 1e-9, (key, pw, ref)
            out["sensitivity"][key] = dict(point_weighted=pw, lab_weighted=eq)
            ln = s.group.value_counts()
            pub_of = d.drop_duplicates("row_id").set_index("row_id").pub
            out["cells"][key] = dict(n=int(len(s)), labs=int(s.group.nunique()),
                                     pubs=int(pub_of.reindex(s.row_id).nunique()),
                                     largest_lab=str(ln.index[0]), largest_lab_share=float(ln.iloc[0] / len(s)),
                                     folds_used=int(s.fold.nunique()))

    # brine-only part of "CO2 in brine": single-salt vs mixed (Table 1 label says single-salt)
    m1 = sol & (G == "co2") & ~sf & ok
    out["co2_brine_split"] = dict(all_brines=int(m1.sum()),
                                  mixed=int((m1 & (d.salt == "mixed").to_numpy()).sum()))

    # publications -> laboratories, whole scored set (reliable, both models ok)
    sc = d[ok]
    out["scored_total"] = dict(points=int(len(sc)), pubs=int(sc.pub.nunique()), labs=int(sc.lab.nunique()),
                               sources=int(sc.source.nunique()))
    allsc = d  # reliable, any status
    out["reliable_total"] = dict(points=int(len(allsc)), pubs=int(allsc.pub.nunique()),
                                 labs=int(allsc.lab.nunique()))
    pl = sc.groupby("lab").pub.nunique()
    out["pubs_per_lab"] = dict(labs_with_1_pub=int((pl == 1).sum()), labs_with_2plus=int((pl >= 2).sum()),
                               max_pubs=int(pl.max()), max_lab=str(pl.idxmax()))
    pr_ = allsc.groupby("lab").pub.nunique()
    out["pubs_per_lab_reliable"] = dict(labs_with_1_pub=int((pr_ == 1).sum()), labs_with_2plus=int((pr_ >= 2).sum()),
                                        max_pubs=int(pr_.max()), max_lab=str(pr_.idxmax()))
    say("pubs per lab, reliable set", out["pubs_per_lab_reliable"])
    fitsc = sc[sc.infit]
    out["fit_measurements_total"] = dict(points=int(len(fitsc)), pubs=int(fitsc.pub.nunique()),
                                         labs=int(fitsc.lab.nunique()))
    # every fit point is a reliable point, and how many of them are in the ok-common set
    out["fit_points_not_common_ok"] = int(len(fit_ids & allrid) - len(fitsc))
    with open(CP.cv.FOLDS_CSV, newline="") as f:
        out["cv_groups_with_fold"] = len(list(csv.DictReader(f)))

    # sensitivity verdicts
    nsig_pw = nsig_eq = 0
    for k, v in out["sensitivity"].items():
        s_pw = v["point_weighted"]["lo"] > 0 or v["point_weighted"]["hi"] < 0
        s_eq = v["lab_weighted"]["lo"] > 0 or v["lab_weighted"]["hi"] < 0
        v["sig_pw"], v["sig_eq"] = bool(s_pw), bool(s_eq)
        nsig_pw += s_pw; nsig_eq += s_eq
        say(f"{k:38s} pw {v['point_weighted']['mean']:+.3f} [{v['point_weighted']['lo']:+.3f},"
            f"{v['point_weighted']['hi']:+.3f}] {'S' if s_pw else '-'}   "
            f"eq {v['lab_weighted']['mean']:+.3f} [{v['lab_weighted']['lo']:+.3f},"
            f"{v['lab_weighted']['hi']:+.3f}] {'S' if s_eq else '-'}  L={v['point_weighted']['labs']}")
    out["n_comparisons"] = len(out["sensitivity"])
    out["n_sig_point_weighted"], out["n_sig_lab_weighted"] = int(nsig_pw), int(nsig_eq)
    say(f"significant: point-weighted {nsig_pw}/{len(out['sensitivity'])}, lab-weighted {nsig_eq}")
    for k, v in out["cells"].items():
        say(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "label"})
    say("scored total", out["scored_total"], "reliable total", out["reliable_total"])
    say("fit measurements", out["fit_measurements_total"], "pubs per lab", out["pubs_per_lab"])
    say("CO2 brine split", out["co2_brine_split"], "fit pts outside common-ok", out["fit_points_not_common_ok"])

    RES.mkdir(exist_ok=True)
    (RES / "r28_counts.json").write_text(json.dumps(out, indent=1))
    (RES / "r28_counts.log").write_text("\n".join(log) + "\n")
    write_tex(out)


def _f(x, nd=1):
    if x is None:
        return "--"
    if nd == 1 and abs(x) < 0.05:
        nd = 2                       # a bound that rounds to 0.0 is shown with two decimals
    s = f"{x:.{nd}f}"
    if float(s) == 0.0:
        s = s.lstrip("-")
    return s.replace("-", "$-$") if s.startswith("-") else s


def write_tex(out):
    """SI table rows: property & points & publications & laboratories & fit points & not-fitted
    points & their laboratories & held-out points & their laboratories & laboratory-weighted
    SRK - PR difference & its 95 % interval.  Every laboratory of a property has data points in
    the fit subsample (asserted), so the fit has no separate laboratory column."""
    C, S = out["cells"], out["sensitivity"]
    order = [("CO2 x, salt-free", None), ("CO2 y_H2O, salt-free", None), ("CO2 in brine", None),
             ("CO2 mixed brines", None), ("held out CO2 solubility_molality", r"\ce{CO2} solubility, held out"),
             ("held out CO2 y_h2o", r"\ce{CO2}-rich phase, $y_\mathrm{H_2O}$, held out"), "add",
             ("CH4 x, salt-free", None), ("CH4 y_H2O, salt-free", None), ("CH4 in brine", None),
             ("held out CH4 solubility_molality", r"\ce{CH4} solubility, held out"),
             ("held out CH4 y_h2o", r"\ce{CH4}-rich phase, $y_\mathrm{H_2O}$, held out"), "add",
             ("N2 solubility", None), ("H2 solubility", None),
             ("held out H2 solubility_molality", r"\ce{H2} solubility, held out"),
             ("C2H6 solubility", None), ("C3H8 solubility", None), "add",
             ("density", None), ("osmotic coefficient (abs)", "Osmotic coefficient (absolute)"), ("vapor-pressure ratio (abs)", "Vapor-pressure ratio (absolute)"),
             ("dissolution enthalpy (abs)", r"\ce{CO2} dissolution enthalpy (kJ/mol)")]
    lines = []
    for it in order:
        if it == "add":
            lines.append(r"\addlinespace")
            continue
        k, lab = it
        c = C[k]
        lab = lab or c["label"]
        nd = 3 if k in ("osmotic coefficient (abs)", "vapor-pressure ratio (abs)") else 1
        if k.startswith("held out"):
            cnt = f"{c['n']} & {c['pubs']} & {c['labs']} & -- & -- & -- & {c['n']} & {c['labs']}"
        else:
            assert c["fit_labs"] == c["labs"] or c["fit_n"] == 0
            cnt = (f"{c['n']} & {c['pubs']} & {c['labs']} & {c['fit_n']} & {c['notfit_n']} & {c['notfit_labs']} & "
                   f"{c['held_n'] if c['held_n'] else '--'} & {c['held_labs'] if c['held_n'] else '--'}")
        if k in S:
            e = S[k]["lab_weighted"]
            sig = S[k]["sig_eq"]
            m = _f(e["mean"], nd)
            sens = (rf"\textbf{{{m}}}" if sig else m) + f" & [{_f(e['lo'], nd)}, {_f(e['hi'], nd)}]"
        else:
            sens = "-- & --"
        lines.append(f"{lab} & {cnt} & {sens} \\\\")
    TAB.mkdir(exist_ok=True)
    (TAB / "tab_r28_counts_rows.tex").write_text(
        "% generated by scripts/r28_counts.py from the final fits; do not edit\n"
        + "\n".join(lines) + "\n")
    print("wrote", TAB / "tab_r28_counts_rows.tex")


if __name__ == "__main__":
    main()
