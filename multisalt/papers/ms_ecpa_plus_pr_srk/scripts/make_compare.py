#!/usr/bin/env python3
"""The PR paper's comparison summary (results_cache/compare.json, read by make_tables.py and
make_figs.py) from the fits of the two final models.

Two steps:
  1. model-only quantities, one process per model (model_bind.py, final parameters):
        python3 make_compare.py model srk ../results_cache/model_srk.json
        python3 make_compare.py model pr  ../results_cache/model_pr.json
     pure-water saturation (fit_water grid, IAPWS-95), the CO2-H2O critical locus, and the
     fit-only targets (Pitzer-Mayorga 298 K and Schlaikjer 373 K osmotic coefficients, Haas
     NaCl vapor-pressure ratios: fitted, never scored as measurements; labelled as such).
  2. the summary, from the model value at every data point of the all-data fit and of the
     ten fold fits (../fits, read through fits.py):
        python3 make_compare.py summarize ../results_cache/compare.json

Sections (labels kept from the legacy file so make_tables.py keeps working):
  brine       osmotic coefficient (measurements), density, vapor-pressure ratio, by salt
  binary      salt-free CO2 / CH4: aqueous gas content (x) and y_H2O, all T and T bands
  brine_gas   CO2 / CH4 in brine, by salt
  validation  transfer gases, mixed brines, test-only rows, brine y_H2O (CO2) by source
  koschel     CO2 dissolution enthalpy (MAD kJ/mol, bias)
  cv          laboratory-grouped 10-fold held-out AAD (replaces 'loso')
  pure_water, crit, fit_targets   from step 1
  params      free-parameter counts from the checkpoint
Every model column is computed on the data points BOTH models evaluated ("common rows").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENTRANT = {"srk": "ecpa_plus_v2_born_f", "pr": "ecpa_plus_pr_born_f"}
IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
BANDS = [(273.0, 323.0), (323.0, 373.0), (373.0, 473.0), (473.0, 2000.0)]
BAND_LAB = ["273-323", "323-373", "373-473", ">473"]
TRANSFER = ("n2", "h2", "c2h6", "c3h8")
CRIT_T = np.arange(500.0, 600.0, 2.0)


# ------------------------------------------------------------------ step 1: model-only
def model_step(model, out):
    sys.path.insert(0, str(HERE))
    import model_bind as MB
    ent, eng = MB.bind(model)
    res = {"provenance": MB.provenance()}
    # pure water on the fit_water grid
    import ms_ecpa
    import ms_ecpa.newton  # noqa: F401
    from ms_ecpa_plus.pr import fit_water as W
    mod = ms_ecpa
    if model == "pr":
        from ms_ecpa_plus import pr as PRF
        mod = PRF.load()
    data = [W.iapws(T) for T in W.T_GRID]
    ep, er = W.evaluate(mod, data)
    res["pure_water"] = dict(
        psat_AAD_pct=100 * float(np.nanmean(np.abs(ep))), rho_AAD_pct=100 * float(np.nanmean(np.abs(er))),
        psat_max_pct=100 * float(np.nanmax(np.abs(ep))), rho_max_pct=100 * float(np.nanmax(np.abs(er))),
        per_T=[dict(T=float(T), psat_dev=float(p), rho_dev=float(r))
               for T, p, r in zip(W.T_GRID, ep, er)])
    # CO2-H2O critical locus: lowest T at which the two-phase region closes below 4000 bar
    pgrid = np.geomspace(5.0, 4000.0, 72)

    def two(T, p):
        try:
            return bool(np.isfinite(ent.y_h2o("co2", float(T), float(p), [0.0] * 6)))
        except Exception:  # noqa: BLE001
            return False
    scan = []
    for T in CRIT_T:
        fl = [two(T, p) for p in pgrid]
        pu = None
        if fl[-1]:
            pu = float(pgrid[-1])
        else:
            for i in range(len(pgrid) - 2, -1, -1):
                if fl[i]:
                    lo, hi = pgrid[i], pgrid[i + 1]
                    while hi - lo > 0.5:
                        mid = 0.5 * (lo + hi)
                        lo, hi = (mid, hi) if two(T, mid) else (lo, mid)
                    pu = float(lo)
                    break
        scan.append({"T": float(T), "P_upper": pu})
    closed = [s for s in scan if s["P_upper"] is not None and s["P_upper"] < pgrid[-1]]
    res["crit"] = dict(scan=scan, T_min_K=closed[0]["T"] if closed else None,
                       P_at_T_min_bar=closed[0]["P_upper"] if closed else None,
                       note="lowest grid T (2 K steps) at which the two-phase region closes below "
                            "4000 bar; experiment 539.15 K / 2450 bar (Toedheide & Franck 1963)")
    # fit-only targets, evaluated directly (they are never in a score file)
    import gbb12 as CV
    DATA_DIR = CV.DATA_DIR
    import pandas as pd
    rows = []
    for fam, prop in (("phi_osm.csv", "phi_osm"), ("psat_ratio.csv", "psat_ratio")):
        d = pd.read_csv(DATA_DIR / fam, keep_default_na=False, dtype=str)
        d = d[[CV.fit_only(s, f) for s, f in zip(d.source, d.get("flags", [""] * len(d)))]]
        for r in d.itertuples():
            T, mi = float(r.T_K), [float(getattr(r, c)) for c in IONS]
            P = float(r.P_bar) if r.P_bar else 1.01325
            try:
                v = ent.phi_osm(T, P, mi) if prop == "phi_osm" else \
                    ent.psat_brine(T, mi) / ent.psat_brine(T, [0.0] * 6)
            except Exception:  # noqa: BLE001
                v = float("nan")
            rows.append(dict(source=r.source, prop=prop, T=T, mi=mi, value=float(r.value), pred=float(v)))
    res["fit_targets"] = rows
    res["t2"] = _t2(ent)
    res["verify"] = _verify(model, eng)
    # free parameters with their brackets (parameter-change table)
    res["params"] = [dict(name=f.name, lo=f.lo, hi=f.hi) for f in ent.free_param_spec()]
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out)


def _verify(model, eng):
    """Compiled engine vs the Python kernel at the bound final parameters (Born(T) laws and
    hydration included): max relative difference of ln phi, aqueous and gas phase."""
    import ms_ecpa.lnphi as LS
    L = LS
    if model == "pr":
        from ms_ecpa_plus import pr as PRF
        L = PRF.load().lnphi
    aq, gs, n = 0.0, 0.0, 0
    for T in (298.15, 348.15, 423.15, 473.15):
        for P in (50e5, 200e5, 500e5):
            for x, mi in ((np.array([0.97, 0.0, 0.03]), np.array([1.0, 1.0, 0, 0, 0, 0])),
                          (np.array([0.98, 0.02, 0.0]), np.array([0, 4.0, 0, 2.0, 0, 0])),
                          (np.array([0.97, 0.01, 0.02]), np.array([0, 3.0, 0, 0, 1.5, 0])),
                          (np.array([0.96, 0.0, 0.04]), np.array([2.0, 0, 0, 0, 0, 1.0]))):
                xs = x / x.sum()
                lf = np.asarray(eng.lnphi_aq(xs, mi, T, P)[0], float)
                lp = np.asarray(L.lnphi_aq(tuple(xs), tuple(mi), T, P), float)
                m = (np.abs(lp) > 1e-12) & np.isfinite(lp) & np.isfinite(lf)
                aq = max(aq, float(np.max(np.abs(lf[m] - lp[m]) / np.abs(lp[m]))))
                y = np.array([0.02, 0.0, 0.98]) if x[2] > 0 else np.array([0.02, 0.98, 0.0])
                gf = np.asarray(eng.lnphi_gas(y, T, P)[0], float)
                gp = np.asarray(L.lnphi_gas(tuple(y), T, P), float)
                m = (np.abs(gp) > 1e-12) & np.isfinite(gp) & np.isfinite(gf)
                gs = max(gs, float(np.max(np.abs(gf[m] - gp[m]) / np.abs(gp[m]))))
                n += 1
    return dict(lnphi_aq=aq, lnphi_gas=gs, n_states=n)


def _t2(ent):
    """Test 2: split the NaCl-brine solubility error of CH4, N2, H2, C3H8 into a salt-free and a
    salting-out factor (legacy pr_compare/t2_decompose.py definition), on reliable rows:
        s_b / S_b = (s_w / S_w) * (ratio_pred / ratio_meas),  ratio = brine / salt-free
    S_w = a measured salt-free molality of the SAME source within 0.5 K and 2 % in pressure;
    s_w = the model in pure water at the brine row's T and P."""
    from gbb12 import load_rows
    d = load_rows(["solubility_molality"])
    d = d[d["reliable"]] if "reliable" in d.columns else d
    d["grp"] = d.source.str.split(" /").str[0]
    z = d[IONS].fillna(0.0)
    nacl = (z.m_Na > 0) & ((z.m_Na - z.m_Cl).abs() < 1e-9) & (z[["m_K", "m_Ca", "m_Mg", "m_SO4"]].sum(axis=1) == 0)
    sf = z.sum(axis=1) == 0
    out = {}
    for gas in ("ch4", "n2", "h2", "c3h8"):
        b, w = d[nacl & (d.gas == gas)], d[sf & (d.gas == gas)]
        f_sf, f_so, l_sf, l_so, f_b = [], [], [], [], []
        for r in b.itertuples():
            same = w[(w.grp == r.grp) & ((w.T_K - r.T_K).abs() <= 0.5)
                     & ((w.P_bar / r.P_bar - 1).abs() <= 0.02)]
            if not len(same):
                continue
            k = ((same.T_K - r.T_K).abs() / 0.5 + (same.P_bar / r.P_bar - 1).abs() / 0.02).idxmin()
            Sw, Sb = float(same.loc[k, "value"]), float(r.value)
            try:
                sb = float(ent.solubility(gas, r.T_K, r.P_bar, [getattr(r, c) for c in IONS]))
                sw = float(ent.solubility(gas, r.T_K, r.P_bar, [0.0] * 6))
            except Exception:  # noqa: BLE001
                continue
            a_sf, a_so = sw / Sw, (sb / sw) / (Sb / Sw)
            f_b.append(sb / Sb); f_sf.append(a_sf); f_so.append(a_so)
            l_sf.append(np.log(a_sf)); l_so.append(np.log(a_so))
        if f_b:
            out[gas] = dict(n=len(f_b),
                            brine_aad=100 * float(np.mean(np.abs(np.array(f_b) - 1))),
                            saltfree_aad=100 * float(np.mean(np.abs(np.array(f_sf) - 1))),
                            saltingout_aad=100 * float(np.mean(np.abs(np.array(f_so) - 1))),
                            saltfree_bias_ln=float(np.mean(l_sf)), saltingout_bias_ln=float(np.mean(l_so)))
    return out


# ------------------------------------------------------------------ step 2: summary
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
    import fits
    import pandas as pd
    d = fits.score_frame(model, fold)
    for c in IONS + ["T_K", "P_bar", "value", "pred"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["salt"] = [_salt(r) for _, r in d[IONS].iterrows()]
    # revision 1: the score files hold Delta_sol H from validation_iv.dh_sol before the fix of
    # ms-eCPA dcae1b9 (salt-free x passed with the molalities); results_cache/dh_sol_truex_<model>.json
    # holds the same points on the corrected route (true mole fractions with the ions).
    fx = HERE.parent / "results_cache" / f"dh_sol_truex_{model}.json"
    if fold is None and fx.exists():
        new = {r["row_id"]: r["new"] for r in json.loads(fx.read_text())["rows"]}
        s = (d.property == "dh_sol") & d.row_id.astype(str).isin(new)
        if s.sum() != len(new):
            raise SystemExit(f"{fx.name}: {s.sum()} of {len(new)} row ids found")
        d.loc[s, "pred"] = d.loc[s, "row_id"].astype(str).map(new)
    return d


def _common(D):
    """One frame: data columns + p_srk, p_pr, on rows both models scored."""
    a, b = D["srk"], D["pr"]
    key = "row_id"
    m = a.merge(b[[key, "status", "pred"]], on=key, suffixes=("", "_pr"))
    m = m.rename(columns={"pred": "p_srk"}).rename(columns={"pred_pr": "p_pr"})
    m["ok"] = (m.status == "ok") & (m.status_pr == "ok")
    # the paper reports on GasBrineBench's reliable rows only (the rows the fits used)
    if "reliable" in m.columns:
        m = m[m["reliable"].astype(str).str.lower() == "true"].reset_index(drop=True)
    return m


def _stat(d, mask, label, absolute=False, n_total=None):
    r = {"label": label, "n": int(mask.sum()), "n_total": int(n_total if n_total is not None else len(d))}
    for k in ("srk", "pr"):
        p, o = d[f"p_{k}"].to_numpy(float)[mask], d["value"].to_numpy(float)[mask]
        if not mask.any():
            r[k] = None
        elif absolute:
            r[k] = float(np.mean(np.abs(p - o)))
        else:
            r[k] = float(100 * np.mean(np.abs(p - o) / np.abs(o)))
    return r


def summarize(out):
    import fits
    D = {m: _scores(m) for m in ("srk", "pr")}
    d = _common(D)
    ok = d.ok.to_numpy()
    res = {"config": "final fits (../fits)", "models": ENTRANT}
    P = d.property
    # brine (gas-free)
    rows = []
    for prop, lab, ab in (("phi_osm", "osmotic coefficient (measured)", True), ("rho", "density", False),
                          ("psat_ratio", "vapor-pressure ratio", True)):
        s = (P == prop).to_numpy()
        rows.append(_stat(d, ok & s, f"{lab}, all salts", ab, s.sum()))
        for salt in sorted(d.salt[s].unique()):
            ss = s & (d.salt == salt).to_numpy()
            rows.append(_stat(d, ok & ss, f"{lab}, {salt}", ab, ss.sum()))
    res["brine"] = rows
    # salt-free binaries
    rows = []
    T, Pb = d.T_K.to_numpy(float), d.P_bar.to_numpy(float)
    sf = (d.salt == "salt-free").to_numpy()
    for gas in ("co2", "ch4"):
        g = (d.gas == gas).to_numpy()
        valid = ~((T >= 520) & (Pb >= 435)) if gas == "co2" else np.ones(len(d), bool)
        for prop, lab in (("xc_saltfree", "x"), ("y_h2o", "y_H2O")):
            s = sf & g & (P == prop).to_numpy() & valid
            rows.append(_stat(d, ok & s, f"{gas.upper()} {lab}, all T", n_total=s.sum()))
            for (lo, hi), bl in zip(BANDS, BAND_LAB):
                sb = s & (T >= lo) & (T < hi)
                rows.append(_stat(d, ok & sb, f"{gas.upper()} {lab}, {bl} K", n_total=sb.sum()))
    res["binary"] = rows
    # gases in brine
    rows = []
    for gas in ("co2", "ch4"):
        s = (~sf) & (d.gas == gas).to_numpy() & (P == "solubility_molality").to_numpy()
        rows.append(_stat(d, ok & s, f"{gas.upper()} in brine, all salts", n_total=s.sum()))
        for salt in sorted(d.salt[s].unique()):
            ss = s & (d.salt == salt).to_numpy()
            rows.append(_stat(d, ok & ss, f"{gas.upper()} in brine, {salt}", n_total=ss.sum()))
    res["brine_gas"] = rows
    # validation
    rows = []
    sol = (P == "solubility_molality").to_numpy()
    for gas in TRANSFER:
        s = sol & (d.gas == gas).to_numpy()
        rows.append(_stat(d, ok & s, f"{gas.upper()} solubility (transfer gas)", n_total=s.sum()))
    s = sol & (d.gas == "co2").to_numpy() & (d.salt == "mixed").to_numpy()
    rows.append(_stat(d, ok & s, "CO2 in mixed brines", n_total=s.sum()))
    for gas in ("co2", "ch4"):
        s = sol & (d.gas == gas).to_numpy() & (d.tag == "test-only").to_numpy()
        rows.append(_stat(d, ok & s, f"{gas.upper()} test-only rows", n_total=s.sum()))
    s = (P == "y_h2o").to_numpy() & (d.gas == "co2").to_numpy() & ~sf
    rows.append(_stat(d, ok & s, "brine y_H2O (CO2), all sources", n_total=s.sum()))
    for src in sorted(d.source[s].str.split(" /").str[0].unique()):
        ss = s & (d.source.str.split(" /").str[0] == src).to_numpy()
        rows.append(_stat(d, ok & ss, f"brine y_H2O (CO2), {src}", n_total=ss.sum()))
    res["validation"] = rows
    # Koschel CO2 dissolution enthalpy
    s = ((P == "dh_sol") & (d.gas == "co2")).to_numpy()
    k = _stat(d, ok & s, "CO2 heat of solution, MAD kJ/mol", True, s.sum())
    for m in ("srk", "pr"):
        k[f"{m}_bias"] = float(np.mean(d[f"p_{m}"].to_numpy(float)[ok & s] - d.value.to_numpy(float)[ok & s]))
    res["koschel"] = k
    # held-out folds
    res["cv"] = _cv()
    # laboratory-resampled 95 % intervals of the SRK - PR difference
    res["ci"] = _ci(d)
    # model-only parts and parameters
    for m in ("srk", "pr"):
        f = Path(out).parent / f"model_{m}.json"          # step 1 output, next to OUT
        if f.exists():
            mm = json.loads(f.read_text())
            pwm = {k: v for k, v in mm["pure_water"].items() if k != "per_T"}
            pt = mm["pure_water"]["per_T"]
            for lo, hi, lab in ((275, 475, "275-475"), (485, 625, "485-625")):
                s = [r for r in pt if lo <= r["T"] <= hi]
                pwm[f"psat_{lab}"] = 100 * float(np.nanmean([abs(r["psat_dev"]) for r in s]))
                pwm[f"rho_{lab}"] = 100 * float(np.nanmean([abs(r["rho_dev"]) for r in s]))
            pwm["n"] = len(pt)
            res.setdefault("pure_water", {})[m] = pwm
            res.setdefault("verify", {})[m] = mm.get("verify")
            res.setdefault("param_brackets", {})[m] = mm.get("params")
            res.setdefault("crit", {})[m] = {k: mm["crit"][k] for k in ("T_min_K", "P_at_T_min_bar", "note")}
            ft = mm["fit_targets"]
            res.setdefault("fit_targets", {})[m] = {
                src: float(np.nanmean([abs(r["pred"] - r["value"]) for r in ft if r["source"] == src]))
                for src in sorted({r["source"] for r in ft})}
            res.setdefault("provenance", {})[m] = mm["provenance"]
            res.setdefault("t2", {})[m] = mm.get("t2", {})
        c = fits.record(m)
        if c:
            res.setdefault("params", {})[m] = dict(total=len(c["param_names"]),
                                                   born=sum(n.startswith("born_") for n in c["param_names"]),
                                                   cost=c["cost"], done=c["done"])
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out)


def _boot(diff, groups, B=4000, seed=0):
    """Mean of diff and its 95 % interval from resampling whole laboratories (as bench
    cv_paired.paired)."""
    d = np.asarray(diff, float)
    g = np.unique(groups, return_inverse=True)[1]
    n_g, s_g = np.bincount(g), np.bincount(g, weights=d)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(n_g), np.ones(len(n_g)) / len(n_g), size=B)
    boot = (w @ s_g) / (w @ n_g)
    return dict(mean=float(d.mean()), lo=float(np.percentile(boot, 2.5)),
                hi=float(np.percentile(boot, 97.5)), n=int(len(d)), labs=int(len(n_g)))


def _ci(d):
    """|dev_SRK| - |dev_PR| per data point (positive: PR better), on the common reliable rows
    of the fit to all data, and on the held-out rows of the ten folds."""
    sys.path.insert(0, str(HERE))
    import cvlib as CP
    import fits
    gmap = CP.cv.source_group_map()
    ok = d.ok.to_numpy()
    grp = np.array([gmap.get(s, s) for s in d.source])
    sf = (d.salt == "salt-free").to_numpy()
    P, G = d.property.to_numpy(), d.gas.to_numpy()
    T, Pb = d.T_K.to_numpy(float), d.P_bar.to_numpy(float)
    crit = (G == "co2") & (T >= 520) & (Pb >= 435)
    rel = lambda k: np.abs(d[f"p_{k}"].to_numpy(float) - d.value.to_numpy(float)) / np.abs(d.value.to_numpy(float)) * 100
    ab = lambda k: np.abs(d[f"p_{k}"].to_numpy(float) - d.value.to_numpy(float))
    cells = {
        "CO2 in brine": ((P == "solubility_molality") & (G == "co2") & ~sf, rel),
        "CH4 in brine": ((P == "solubility_molality") & (G == "ch4") & ~sf, rel),
        "CO2 x, salt-free": ((P == "xc_saltfree") & (G == "co2") & sf & ~crit, rel),
        "CO2 y_H2O, salt-free": ((P == "y_h2o") & (G == "co2") & sf & ~crit, rel),
        "CH4 x, salt-free": ((P == "xc_saltfree") & (G == "ch4") & sf, rel),
        "CH4 y_H2O, salt-free": ((P == "y_h2o") & (G == "ch4") & sf, rel),
        "CO2 mixed brines": ((P == "solubility_molality") & (G == "co2") & (d.salt == "mixed").to_numpy(), rel),
        "density": ((P == "rho"), rel),
        "osmotic coefficient (abs)": ((P == "phi_osm"), ab),
        "vapor-pressure ratio (abs)": ((P == "psat_ratio"), ab),
        "dissolution enthalpy (abs)": ((P == "dh_sol") & (G == "co2"), ab),
    }
    for g in ("n2", "h2", "c2h6", "c3h8"):
        cells[f"{g.upper()} solubility"] = ((P == "solubility_molality") & (G == g), rel)
    out = {}
    for name, (m, f) in cells.items():
        m = m & ok
        if m.sum() >= 5:
            out[name] = _boot(f("srk")[m] - f("pr")[m], grp[m])
            # the two deviations on the same points (revision 1: shown with the interval)
            out[name].update(srk=float(f("srk")[m].mean()), pr=float(f("pr")[m].mean()))
    # held-out: pair SRK and PR on the same held-out data rows
    import pandas as pd
    h = {}
    A, cvm = CP.A, CP.cv
    fmap = cvm.fold_map()
    for mdl in ("srk", "pr"):
        parts, cvc = [], None
        for fo in range(10):
            df = A._prep(fits.score_frame(mdl, fo), gmap)
            if cvc is None:
                cg = df.groupby(["cell_fam", "gas"]).group.nunique()
                cvc = {c for c, n in cg.items() if n >= cvm.MIN_GROUPS}
            df = df[A.heldout_mask(df, fo, fmap, cvc) & (df.status == "ok") & df.dev.notna()]
            if "reliable" in df.columns:
                df = df[df["reliable"].astype(str).str.lower() == "true"]
            parts.append(df[["row_id", "gas", "property", "group", "dev"]])
        # paired on the data-row position: two measurements appear twice in GasBrineBench
        # with the same row_id, and a join on row_id would count each such pair four times
        h[mdl] = pd.concat(parts)
    j = h["srk"].join(h["pr"][["dev"]], rsuffix="_pr", how="inner")
    for gas in ("co2", "ch4", "h2"):
        for prop in ("solubility_molality", "y_h2o"):
            s = j[(j.gas == gas) & (j.property == prop)]
            if len(s) >= 5:
                out[f"held out {gas.upper()} {prop}"] = _boot(s.dev.abs() - s.dev_pr.abs(), s.group.to_numpy())
                out[f"held out {gas.upper()} {prop}"].update(srk=float(s.dev.abs().mean()),
                                                            pr=float(s.dev_pr.abs().mean()))
    return out


def _cv():
    """Held-out AAD per gas cell, reliable rows only: every point scored by the fit that held
    its laboratory out.  The fold logic is that of the fits (cvlib: A._prep,
    A.heldout_mask, cv.cv_cells on the first fold's full score file), with row_id kept."""
    sys.path.insert(0, str(HERE))
    import pandas as pd
    import cvlib as CP
    import fits
    A, cvm = CP.A, CP.cv
    gmap, fmap = cvm.source_group_map(), cvm.fold_map()
    out = {}
    for m in ("srk", "pr"):
        parts, cvc = [], None
        for f in range(10):
            df = A._prep(fits.score_frame(m, f), gmap)
            if cvc is None:
                cg = df.groupby(["cell_fam", "gas"]).group.nunique()
                cvc = {c for c, n in cg.items() if n >= cvm.MIN_GROUPS}
            df = df[A.heldout_mask(df, f, fmap, cvc)]
            df = df[(df.status == "ok") & df.dev.notna()]
            if "reliable" in df.columns:
                df = df[df["reliable"].astype(str).str.lower() == "true"]
            parts.append(df)
        hh = pd.concat(parts)
        for gas in ("co2", "ch4", "h2"):
            for prop in ("solubility_molality", "y_h2o"):
                s = hh[(hh.gas == gas) & (hh.property == prop)]
                if len(s):
                    out.setdefault(m, {}).setdefault(gas, {})[prop] = dict(
                        pooled=float(s.dev.abs().mean()), n=int(len(s)), labs=int(s.group.nunique()))
    return out


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "model":
        model_step(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)
