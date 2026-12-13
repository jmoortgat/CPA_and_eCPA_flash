#!/usr/bin/env python3
"""Tables and number macros of the PR paper.

Inputs (read only, all produced by run_final.sh):
  ../results_cache/compare.json      make_compare.py summarize (all-data and held-out
                                     deviations, pure water, critical locus, fit-only
                                     targets, test 2, Fortran-vs-Python check)
  ../results_cache/controls.json     controls_compare.py
  ../results_cache/{pure_co2,infdil,twophase}_{srk,pr}.json
  ../results_cache/cv2_compare_{srk,pr}.json   the fits repeated with solver restarts
                                     (stored results of the revision; not recomputed here)
  ../fits/{srk,pr}.json              the final all-data fits (parameter values)
  water parameters: ms_ecpa.parameters (SRK) and ms_ecpa_plus/pr/params/pr_water_epsSRK.json (PR)
Outputs: ../tables/*.tex, ../tables/numbers.tex
usage: python3 make_tables.py [--out DIR] [--pct-nd N]
  --out DIR     write the tables to DIR instead of ../tables
  --pct-nd N    decimals of percentage deviations (default 1, as published; the first
                submission used 2). Absolute deviations keep their decimals.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAP = HERE.parent
RESD = PAP / "results_cache"
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=str(PAP / "tables"))
_ap.add_argument("--pct-nd", type=int, default=1)
_args = _ap.parse_args()
OUT = Path(_args.out).resolve()
OUT.mkdir(exist_ok=True)
PCT = _args.pct_nd          # decimals of every percentage deviation
C = json.loads((RESD / "compare.json").read_text())
S, E = "srk", "pr"
sys.path.insert(0, str(HERE))
import fits  # noqa: E402
import model_bind as MB  # noqa: E402  (paths only; nothing is bound)


def row(sec, label):
    for r in C[sec]:
        if r["label"] == label:
            return r
    raise KeyError(f"{sec}: {label}")


def f(v, nd=None):
    nd = PCT if nd is None else nd
    if v is None:
        return "--"
    t = f"{v:.{nd}f}"
    return t[1:] if t.startswith("-") and float(t) == 0 else t   # no "-0.0"


def bestn(vals, nd=None, fmt=None, dist=abs):
    """Format values; bold the best (smallest dist(v) after rounding; ties all bold)."""
    nd = PCT if nd is None else nd
    fmt = fmt or (lambda v: f(v, nd))
    out = [fmt(v) for v in vals]
    ok = [(i, round(dist(v), nd)) for i, v in enumerate(vals) if v is not None]
    if len(ok) >= 2:
        m = min(d for _, d in ok)
        for i, d in ok:
            if d == m:
                out[i] = r"\textbf{%s}" % out[i]
    return out


def lines(rows, nd=None):
    """rows: (label, row) or (label, row, decimals of that row)."""
    return "\n".join(f"{it[0]} & {it[1]['n']} & " + " & ".join(bestn([it[1].get(S), it[1].get(E)],
                                                                    it[2] if len(it) > 2 else nd)) + r" \\"
                     for it in rows)


def write(name, s):
    (OUT / name).write_text(s + "\n")


def sci(v):
    e = int(math.floor(math.log10(v)))
    return f"{v / 10**e:.1f}" + r"\times10^{" + str(e) + "}"


def sci_up(v):
    if v == 0:
        return "0"
    e = math.floor(math.log10(v)); m = math.ceil(v / 10 ** e - 1e-9)
    if m == 10:
        m, e = 1, e + 1
    return f"{m}\\times10^{{{e}}}"


N = {}


def put(name, v, nd=None):
    N[name] = f(v, nd) if isinstance(v, float) else str(v)


# ---------- final parameter vectors ----------
X = {m: fits.record(m) for m in (S, E)}
XB = {m: X[m]["x_best"] for m in (S, E)}
for m, t in ((S, "S"), (E, "E")):
    assert X[m]["done"], m
    put(f"npar{t}", len(X[m]["param_names"]), 0)
    put(f"nFitRows{t}", X[m]["n_rows_fit"], 0)
put("nparBorn", sum(n.startswith("born_") for n in X[E]["param_names"]), 0)
put("nparTransfer", sum(n.startswith("tr_") for n in X[E]["param_names"]), 0)
put("nparJoint", len(X[E]["param_names"]) - sum(n.startswith("tr_") for n in X[E]["param_names"]), 0)

# ---------- water parameter table ----------
KER = MB.KERNEL
sys.path.insert(0, str(KER))
import ms_ecpa.parameters as SP  # noqa: E402
we = json.loads((KER / "ms_ecpa_plus/pr/params/pr_water_epsSRK.json").read_text())
pw = C["pure_water"]
cols = [dict(a0=SP.a01, b=SP.b1, c1=SP.c11, eps=SP.epsW, beta=SP.bettaW, pw=pw[S]),
        dict(a0=we["a01"], b=we["b1"], c1=we["c11"], eps=we["epsW"], beta=we["bettaW"], pw=pw[E])]
write("tab_water_rows.tex", "\n".join([
    r"$a_0$ [Pa\,m$^6$\,mol$^{-2}$] & " + " & ".join(f"{c['a0']:.4f}" for c in cols) + r" \\",
    r"$b$ [cm$^3$\,mol$^{-1}$] & " + " & ".join(f"{1e6*c['b']:.3f}" for c in cols) + r" \\",
    r"$c_1$ & " + " & ".join(f"{c['c1']:.4f}" for c in cols) + r" \\",
    r"$\varepsilon_w/R$ [K] & " + " & ".join(f"{c['eps']:.1f}" for c in cols) + r" \\",
    r"$\beta_w$ & " + " & ".join(f"{c['beta']:.4f}" for c in cols) + r" \\",
    r"\midrule",
    r"AAD $P^\text{sat}$ [\%], 275--625\,K & " + " & ".join(bestn([c["pw"]["psat_AAD_pct"] for c in cols])) + r" \\",
    r"max.\ $|\Delta P^\text{sat}|/P^\text{sat}$ [\%] & " + " & ".join(bestn([c["pw"]["psat_max_pct"] for c in cols])) + r" \\",
    r"AAD $\rho^\text{sat}_\text{liq}$ [\%], 275--625\,K & " + " & ".join(bestn([c["pw"]["rho_AAD_pct"] for c in cols])) + r" \\",
    r"max.\ $|\Delta \rho^\text{sat}_\text{liq}|/\rho^\text{sat}_\text{liq}$ [\%] & " + " & ".join(bestn([c["pw"]["rho_max_pct"] for c in cols])) + r" \\"]))

# ---------- gas-free brine properties ----------
FT = C["fit_targets"]
ft = {k: {"label": k, "n": None, S: FT[S][k], E: FT[E][k]} for k in FT[S]}
nft = {}
for r in json.loads((RESD / "model_srk.json").read_text())["fit_targets"]:
    nft[r["source"]] = nft.get(r["source"], 0) + 1
for k in ft:
    ft[k]["n"] = nft[k]
write("tab_brine_rows.tex", lines([
    (r"$\phi_\text{osm}$, 298.15\,K (fit target, Pitzer equation)", ft["PitzerMayorga1973_TI_TVI"], 3),
    (r"$\phi_\text{osm}$, 373.15\,K (fit target, model curves)", ft["Schlaikjer2018_Fig3_digitized"], 3),
    (r"$\phi_\text{osm}$, measured, all salts", row("brine", "osmotic coefficient (measured), all salts"), 3),
    (r"$\rho$, all salts [\%]", row("brine", "density, all salts"), 3 if PCT == 2 else PCT),
    (r"$P^\text{sat}$ ratio, \ce{NaCl} (fit target, correlation)", ft["Haas1976_USGS1421A_T1_4_9_18"], 3),
    (r"$P^\text{sat}$ ratio, measured, all salts", row("brine", "vapor-pressure ratio, all salts"), 3)]))

# ---------- salt-free binaries ----------
BANDS = (("all T", "all"), ("273-323 K", "273--323\\,K"), ("323-373 K", "323--373\\,K"),
         ("373-473 K", "373--473\\,K"), (">473 K", "$>$473\\,K"))
for gas in ("CO2", "CH4"):
    bl = []
    for band, lab in BANDS:
        rx, ry = row("binary", f"{gas} x, {band}"), row("binary", f"{gas} y_H2O, {band}")
        bl.append(f"{lab} & {rx['n']} & " + " & ".join(bestn([rx[S], rx[E]])) +
                  f" & {ry['n']} & " + " & ".join(bestn([ry[S], ry[E]])) + r" \\")
        if band == "all T":
            bl.append(r"\midrule")
    write(f"tab_binary_{gas.lower()}_rows.tex", "\n".join(bl))

# ---------- gases in brine, with the 10-fold held-out AAD ----------
CV = C["cv"]
for gas in ("CO2", "CH4"):
    g = gas.lower()
    sl = []
    for sname in ("all salts", "NaCl", "KCl", "CaCl2", "MgCl2", "Na2SO4"):
        try:
            r = row("brine_gas", f"{gas} in brine, {sname}")
        except KeyError:
            continue
        lab = "All salts" if sname == "all salts" else r"\ce{" + sname + "}"
        sl.append(f"{lab} & {r['n']} & " + " & ".join(bestn([r[S], r[E]])) + r" \\")
        if sname == "all salts":
            sl.append(r"\midrule")
    sl.append(r"\midrule")
    a, b = CV[S][g]["solubility_molality"], CV[E][g]["solubility_molality"]
    sl.append(f"Held out (10 folds, by laboratory) & {b['n']} & " + " & ".join(bestn([a["pooled"], b["pooled"]])) + r" \\")
    write(f"tab_sol_{g}_rows.tex", "\n".join(sl))

# ---------- validation ----------
vr = [(r"\ce{CO2}, mixed brines", row("validation", "CO2 in mixed brines")),
      (r"\ce{CO2}, test-only data", row("validation", "CO2 test-only rows")),
      (r"\ce{CH4}, test-only data", row("validation", "CH4 test-only rows")),
      (r"Brine $y_\text{H2O}$ (\ce{CO2}), all sources", row("validation", "brine y_H2O (CO2), all sources"))]
vl = [f"{lab} & {r['n']} & " + " & ".join(bestn([r[S], r[E]])) + r" \\" for lab, r in vr]
vl.append(r"\addlinespace")
for gas, lab in (("N2", r"\ce{N2}"), ("H2", r"\ce{H2}"), ("C2H6", r"\ce{C2H6}"), ("C3H8", r"\ce{C3H8}")):
    r = row("validation", f"{gas} solubility (transfer gas)")
    vl.append(f"{lab} solubility & {r['n']} & " + " & ".join(bestn([r[S], r[E]])) + r" \\")
write("tab_val_rows.tex", "\n".join(vl))

# ---------- caloric and derivative properties (unchanged definitions) ----------
_PC = {m: [r for r in json.loads((RESD / f"pure_co2_{m}.json").read_text())["rows"]
           if "fail" not in r and r["same_phase"]] for m in (S, E)}


def _pc(m, q, dense):
    s = [r for r in _PC[m] if r["dense"] == dense]
    if q == "mu":
        return len(s), sum(abs(r["mu"] - r["mu_sw"]) for r in s) / len(s)
    return len(s), 100 * sum(abs(r[q] / r[q + "_sw"] - 1) for r in s) / len(s)


PURE_CO2_ROWS = []
for _q, _lab, _nd in (("rho", r"$\rho$, AAD [\%]", PCT), ("cp", r"$C_p$, AAD [\%]", PCT),
                      ("mu", r"$\mu_\text{JT}$, MAD [K\,MPa$^{-1}$]", 3)):
    for _d, _dl in ((False, r"$\rho<\rho_c$"), (True, r"$\rho>\rho_c$")):
        _n, _a = _pc(S, _q, _d)
        PURE_CO2_ROWS.append(f"{_lab}, {_dl} & {_n} & " + " & ".join(bestn([_a, _pc(E, _q, _d)[1]], _nd)) + r" \\")
_ID = {m: json.loads((RESD / f"infdil_{m}.json").read_text()) for m in (S, E)}


def _id(m, kind, gas):
    s = [r for r in _ID[m]["rows"] if r["kind"] == kind and r["gas"] == gas]
    return len(s), 100 * sum(abs(r["model"] / r["exp"] - 1) for r in s) / len(s)


INFDIL_ROWS = []
for _k, _kl in (("V", r"$\bar v^\infty$"), ("Cp", r"$\bar C_p^\infty$")):
    for _g, _gl in (("CO2", r"\ce{CO2}"), ("CH4", r"\ce{CH4}")):
        _n, _a = _id(S, _k, _g)
        INFDIL_ROWS.append(f"{_gl} {_kl}, AAD [\\%] & {_n} & " + " & ".join(bestn([_a, _id(E, _k, _g)[1]])) + r" \\")
k, c = C["koschel"], C["crit"]


def _grp(title):
    return r"\multicolumn{4}{@{}l}{\textit{" + title + r"}} \\"


write("tab_cal_rows.tex", "\n".join(
    [_grp(r"Pure \ce{CO2}, Span--Wagner EoS")] + PURE_CO2_ROWS
    + [r"\addlinespace", _grp(r"Infinite dilution in water, Hn{\v{e}}dkovsk{\'y} et al.")] + INFDIL_ROWS
    + [r"\addlinespace", _grp(r"\ce{CO2} dissolution, Koschel et al."),
       r"$\Delta_\text{sol}H$, MAD [kJ\,mol$^{-1}$] & " + f"{k['n']} & " + " & ".join(bestn([k[S], k[E]], 2)) + r" \\",
       r"$\Delta_\text{sol}H$, mean bias [kJ\,mol$^{-1}$] & " + f"{k['n']} & " + " & ".join(bestn([k[S + '_bias'], k[E + '_bias']], 2)) + r" \\"]))

# ---------- test 2: brine error = salt-free x salting-out ----------
T2 = C["t2"]
t2l = []
for g, gl in (("ch4", r"\ce{CH4}"), ("n2", r"\ce{N2}"), ("h2", r"\ce{H2}"), ("c3h8", r"\ce{C3H8}")):
    if g not in T2[S] or g not in T2[E]:
        continue
    a, b = T2[S][g], T2[E][g]
    cells = []
    for kk in ("brine_aad", "saltfree_aad", "saltingout_aad"):
        cells += bestn([a[kk], b[kk]])
    t2l.append(f"{gl} & {a['n']} & " + " & ".join(cells) + r" \\")
write("tab_t2_rows.tex", "\n".join(t2l))
for g, gt in (("ch4", "CHfour"), ("n2", "Ntwo"), ("c3h8", "Cthree"), ("h2", "Htwo")):
    for m, t in ((S, "S"), (E, "E")):
        if g in T2[m]:
            r = T2[m][g]
            put(f"tTwo{gt}n", r["n"], 0)
            put(f"tTwo{gt}b{t}", r["brine_aad"]); put(f"tTwo{gt}f{t}", r["saltfree_aad"])
            put(f"tTwo{gt}o{t}", r["saltingout_aad"])
            put(f"tTwo{gt}fb{t}", r["saltfree_bias_ln"], 2); put(f"tTwo{gt}ob{t}", r["saltingout_bias_ln"], 2)

# ---------- binary interaction coefficients and transfer kij (tab:kij) ----------
def lam(d1, d2):
    return math.log((1 + d1) / (1 + d2)) / (d1 - d2)


LS, LP = lam(1.0, 0.0), lam(1 + math.sqrt(2), 1 - math.sqrt(2))


def g3(v):
    return f"${v:.3f}$"


kt = []
for lab, ks in ((r"\ce{CO2}--water $k_{13}$", ("Ak13", "Bk13", "Ck13")),
                (r"\ce{CO2}--water $\beta_{13}$", ("CO2X_B0", "CO2X_B1", "CO2X_B2")),
                (r"\ce{CH4}--water $k_{12}$", ("Ak12", "Bk12", "Ck12"))):
    kt.append(lab + " & " + " & ".join(g3(XB[S][q]) for q in ks) + " & " + " & ".join(g3(XB[E][q]) for q in ks) + r" \\")
for g, lab in (("n2", r"\ce{N2}"), ("h2", r"\ce{H2}"), ("c2h6", r"\ce{C2H6}"), ("c3h8", r"\ce{C3H8}")):
    ks = [f"tr_{g}_k{i}" for i in range(3)]
    kt.append(lab + r"--water $k_{ij}$ & " + " & ".join(g3(XB[S][q]) for q in ks) + " & " + " & ".join(g3(XB[E][q]) for q in ks) + r" \\")
kt.append(r"\midrule")
kt.append(r"$\Lambda$ & \multicolumn{3}{c}{" + f"{LS:.4f}" + r"} & \multicolumn{3}{c}{" + f"{LP:.4f}" + r"} \\")
write("tab_kij_rows.tex", "\n".join(kt))
for q, t in (("Ak13", "Ak"), ("Bk13", "Bk"), ("Ck13", "Ck"), ("CO2X_B0", "Bz"), ("CO2X_B1", "Bo"), ("CO2X_B2", "Bt"),
             ("Ak12", "Akf"), ("Bk12", "Bkf"), ("Ck12", "Ckf")):
    put(f"b{t}S", XB[S][q], 3); put(f"b{t}E", XB[E][q], 3)

# ---------- Born(T) law of Ca2+ and Mg2+ (tab:divalent) ----------
bl = []
for m, lab in ((S, "ms-eCPA+ (SRK)"), (E, "ms-eCPA+(PR)")):
    for ion, il in (("Ca", r"\ce{Ca^{2+}}"), ("Mg", r"\ce{Mg^{2+}}")):
        v = [XB[m][f"born_{q}_{ion}"] for q in ("b1", "b2", "dA", "dC")]
        bl.append(f"{lab if ion == 'Ca' else ''} & {il} & " + f"{v[0]:.4f} & {v[1]:.4f} & ${v[2]:.2f}$ & ${v[3]:.2f}$" + r" \\")
write("tab_divalent_rows.tex", "\n".join(bl))

# ---------- parameter changes SRK -> PR (relative to the bracket widths) ----------
BR = {r["name"]: (r["lo"], r["hi"]) for r in C["param_brackets"][E]}
common = [n for n in XB[E] if n in XB[S] and n in BR and BR[n][1] > BR[n][0]]
dfr = {n: (XB[E][n] - XB[S][n]) / (BR[n][1] - BR[n][0]) for n in common}


def grp(prefix):
    v = [abs(x) for kk, x in dfr.items() if kk.startswith(prefix)]
    return max(v) if v else 0.0


put("pfSig", 100 * grp("sig_"), 0); put("pfRb", 100 * grp("Rb_"), 0)
put("pfGasIon", 100 * max(grp("A_co2"), grp("B_co2"), grp("A_ch4"), grp("B_ch4")), 0)
for q, t in (("sig_SO4", "SigSO"), ("sig_Ca", "SigCa"), ("Rb_Na", "RbNa"), ("Rb_Ca", "RbCa")):
    put(f"p{t}S", XB[S][q], 3); put(f"p{t}E", XB[E][q], 3)

# ---------- number macros for the prose ----------
for key, tag in ((S, "S"), (E, "E")):
    p = pw[key]
    put(f"psat{tag}", p["psat_AAD_pct"]); put(f"rhoW{tag}", p["rho_AAD_pct"])
    put(f"psatHi{tag}", p["psat_485-625"]); put(f"psatLo{tag}", p["psat_275-475"])
    put(f"rhoWHi{tag}", p["rho_485-625"]); put(f"rhoWLo{tag}", p["rho_275-475"])
    put(f"psatMax{tag}", p["psat_max_pct"]); put(f"rhoWMax{tag}", p["rho_max_pct"])
    put(f"phiA{tag}", ft["PitzerMayorga1973_TI_TVI"][key], 3)
    put(f"phiB{tag}", ft["Schlaikjer2018_Fig3_digitized"][key], 3)
    put(f"phiMeas{tag}", row("brine", "osmotic coefficient (measured), all salts")[key], 3)
    for salt, st in (("CaCl2", "Ca"), ("MgCl2", "Mg")):
        put(f"phiMeas{st}{tag}", row("brine", f"osmotic coefficient (measured), {salt}")[key], 3)
    put(f"rhoAll{tag}", row("brine", "density, all salts")[key])
    put(f"vpr{tag}", row("brine", "vapor-pressure ratio, all salts")[key], 4)
    for gas in ("CO2", "CH4"):
        g = gas.replace("2", "Two").replace("4", "Four")
        put(f"{g}x{tag}", row("binary", f"{gas} x, all T")[key])
        put(f"{g}y{tag}", row("binary", f"{gas} y_H2O, all T")[key])
        for band, bt in (("273-323 K", "One"), ("323-373 K", "Two"), ("373-473 K", "Three"), (">473 K", "Four")):
            put(f"{g}x{bt}{tag}", row("binary", f"{gas} x, {band}")[key])
            put(f"{g}y{bt}{tag}", row("binary", f"{gas} y_H2O, {band}")[key])
        put(f"{g}sol{tag}", row("brine_gas", f"{gas} in brine, all salts")[key])
        put(f"{g}solNaCl{tag}", row("brine_gas", f"{gas} in brine, NaCl")[key])
        for _salt in ("KCl", "CaCl2", "MgCl2", "Na2SO4"):       # revision 1
            try:
                put(f"{g}sol{_salt.replace('2', 'Two').replace('4', 'Four')}{tag}",
                    row("brine_gas", f"{gas} in brine, {_salt}")[key])
            except KeyError:
                pass
        put(f"{g}cv{tag}", CV[key][gas.lower()]["solubility_molality"]["pooled"])
        if "y_h2o" in CV[key][gas.lower()]:
            put(f"{g}cvy{tag}", CV[key][gas.lower()]["y_h2o"]["pooled"])
    put(f"mixed{tag}", row("validation", "CO2 in mixed brines")[key])
    put(f"tCOtwo{tag}", row("validation", "CO2 test-only rows")[key])
    put(f"tCHfour{tag}", row("validation", "CH4 test-only rows")[key])
    put(f"yBrine{tag}", row("validation", "brine y_H2O (CO2), all sources")[key])
    for gas, g in (("N2", "Ntwo"), ("H2", "Htwo"), ("C2H6", "Ctwo"), ("C3H8", "Cthree")):
        put(f"tr{g}{tag}", row("validation", f"{gas} solubility (transfer gas)")[key])
    put(f"kosch{tag}", k[key], 2); put(f"koschBias{tag}", k[key + "_bias"], 2)
    put(f"critT{tag}", c[key]["T_min_K"], 0); put(f"critP{tag}", c[key]["P_at_T_min_bar"], 0)
for lab, nm in (("CO2 x, all T", "nCOtwox"), ("CO2 y_H2O, all T", "nCOtwoy"),
                ("CH4 x, all T", "nCHfourx"), ("CH4 y_H2O, all T", "nCHfoury")):
    put(nm, row("binary", lab)["n"])
put("nCOtwosol", row("brine_gas", "CO2 in brine, all salts")["n"])
put("nCHfoursol", row("brine_gas", "CH4 in brine, all salts")["n"])
put("nMixed", row("validation", "CO2 in mixed brines")["n"])
put("nKosch", k["n"])
for g, gt in (("co2", "COtwo"), ("ch4", "CHfour")):
    put(f"cvN{gt}", CV[E][g]["solubility_molality"]["n"], 0)
    put(f"cvLabs{gt}", CV[E][g]["solubility_molality"]["labs"], 0)

# Fortran vs Python check of both final models (make_compare.py _verify)
VF = C["verify"]
put("vfAq", sci_up(max(VF[m]["lnphi_aq"] for m in (S, E))))
put("vfGas", sci_up(max(VF[m]["lnphi_gas"] for m in (S, E))))
put("vfN", VF[E]["n_states"], 0)

# ---------- two-phase, caloric, pure CO2, infinite dilution (unchanged definitions) ----------
import twophase_stats as TPS  # noqa: E402
_tp = TPS.stats()
N["tpVerif"], N["tpVerifIon"] = sci(_tp["verif"]), sci(_tp["verif_ion"])
N["tpCons"], N["tpEuler"] = sci(_tp["cons"]), sci(_tp["euler"])
N["tpSym"] = sci(_tp["sym"])
put("tpNfd", str(_tp["nfd"]))
for _m, _t in ((S, "S"), (E, "E")):
    for _q, _u, _nd in (("rho", "rho", PCT), ("cp", "cp", PCT), ("mu", "mu", 3)):
        put(f"pc{_u}{_t}g", _pc(_m, _q, False)[1], _nd)
        put(f"pc{_u}{_t}d", _pc(_m, _q, True)[1], _nd)
put("pcNg", str(_pc(S, "rho", False)[0])); put("pcNd", str(_pc(S, "rho", True)[0]))
N["pcStep"] = sci(max(cc["rel"] for m in (S, E) for cc in json.loads(
    (RESD / f"pure_co2_{m}.json").read_text())["step_check"]))
for _m, _t in ((S, "S"), (E, "E")):
    for _k in ("V", "Cp"):
        for _g, _gg in (("CO2", "C"), ("CH4", "M")):
            put(f"id{_k}{_gg}{_t}", _id(_m, _k, _g)[1], 1)
for _k in ("V", "Cp"):
    for _g, _gg in (("CO2", "C"), ("CH4", "M")):
        put(f"id{_k}{_gg}N", str(_id(S, _k, _g)[0]))
_IDC = _ID[S]["checks"] + _ID[E]["checks"]
N["idXg"] = sci(max(cc["v_xg"] for cc in _IDC)); N["idStep"] = sci(max(cc["cp_step"] for cc in _IDC))
for _g, _t in (("co2", "C"), ("ch4", "M")):
    for _q, _u in (("cf", "cf"), ("aT", "aT"), ("v", "v"), ("VT", "VT")):
        put(f"tp{_t}{_u}", _tp[f"{_g}_{_q}"], 1)
    for _T, _tt in (("298", "A"), ("348", "B"), ("423", "C")):
        put(f"tp{_t}cf{_tt}", _tp[f"{_g}_cf_{_T}"], 1)
        put(f"tp{_t}aT{_tt}", _tp[f"{_g}_aT_{_T}"], 1)
        put(f"tp{_t}cfP{_tt}", f"{_tp[f'{_g}_cfp_{_T}']:.0f}")
put("tpLiqcf", _tp["liq_cf"], 1); put("tpLiqaT", _tp["liq_aT"], 1)
put("tpCcfP", f"{_tp['co2_cf_p']:.0f}")
put("tpCcfT", f"{_tp['co2_cf_T']:.0f}")
put("tpNunstPR", str(_tp["n_unstable_pr"])); put("tpNunstSRK", str(_tp["n_unstable_srk"]))
put("tpJumpLo", _tp["jump_cf_lo"], 1); put("tpJumpHi", _tp["jump_cf_hi"], 0)
put("tpCsalLo", _tp["co2_cf_sal_lo"], 1); put("tpCsalHi", _tp["co2_cf_sal_hi"], 1)

# laboratory-clustered bootstrap of |dev SRK| - |dev PR| (make_compare.py _ci); positive: PR closer
_CI = C["ci"]
_cil = []
for _lab, _r in _CI.items():
    if _r["labs"] < 2:
        continue  # one laboratory: no interval
    _abs = "(abs)" in _lab
    _sc = 1.0
    _txt = _lab.replace(" (abs)", "").replace("y_H2O", r"$y_{\mathrm{H_2O}}$").replace("y_h2o", r"$y_{\mathrm{H_2O}}$")
    _txt = _txt.replace(" x, ", " $x$, ").replace("held out", "held-out").replace("solubility_molality", "solubility").replace("CO2", r"CO$_2$").replace("CH4", r"CH$_4$")
    _txt = _txt.replace("N2", r"N$_2$").replace("H2 ", r"H$_2$ ").replace("C2H6", r"C$_2$H$_6$").replace("C3H8", r"C$_3$H$_8$")
    _nd = 4 if _abs else PCT
    _sig = _r["lo"] > 0 or _r["hi"] < 0
    _m = f(_r["mean"] * _sc, _nd)
    _cil.append(f"{_txt} & {_r['n']} & {_r['labs']} & " + (r"\textbf{%s}" % _m if _sig else _m)
                + f" & [{f(_r['lo'] * _sc, _nd)}, {f(_r['hi'] * _sc, _nd)}]" + (" (abs.)" if _abs else "") + r" \\")
write("tab_ci_rows.tex", "\n".join(_cil))
put("ciNsig", str(sum(1 for _r in _CI.values() if _r["labs"] >= 2 and (_r["lo"] > 0 or _r["hi"] < 0))))
put("ciNtot", str(sum(1 for _r in _CI.values() if _r["labs"] >= 2)))

# controls (controls_compare.py): Born(T) ablation, the symmetric pure-component control and
# (revision 1) the temperature-independent water-gas coefficients
_CT = json.loads((RESD / "controls.json").read_text())
# the table keeps the two controls of the original text; the temperature-independent control is
# given in the text as ranges only (macros ctKc* below)
_ck = ["srk", "srk_noborn", "srk_sym", "pr", "pr_noborn"]
_TR = ("N2", "H2", "C2H6", "C3H8")   # transfer gases: only for the ranges, not table rows
_ctl = []
for _lab, _r in _CT["all_data"].items():
    if _lab.split(" ")[0] in _TR:
        continue
    _nd = 3 if _r["absolute"] else PCT
    _t = (_lab.replace("CO2", r"\ce{CO2}").replace("CH4", r"\ce{CH4}").replace("CaCl2", r"\ce{CaCl2}")
          .replace("MgCl2", r"\ce{MgCl2}").replace("y_H2O", r"$y_{\mathrm{H_2O}}$").replace(" x,", " $x$,"))
    _ctl.append(f"{_t} & {_r['n']} & " + " & ".join(f(_r[k], _nd) for k in _ck)
                + r" \\")
_ctl.append(r"\midrule")
for _lab, _h in _CT["held_out"].items():
    _t = _lab.replace("CO2", r"\ce{CO2}").replace("CH4", r"\ce{CH4}").replace(" solubility_molality", " solubility").replace(" y_h2o", r" $y_{\mathrm{H_2O}}$")
    _ctl.append(f"held-out {_t} & {_h['srk']['n']} & " + " & ".join(f(_h[k]['aad']) for k in _ck) + r" \\")
_ctl.append(f"objective of the fit & & " + " & ".join(f(_CT['objective'][k], 1) for k in _ck) + r" \\")
write("tab_controls_rows.tex", "\n".join(_ctl))
_A = _CT["all_data"]
for _k, _t in (("srk", "S"), ("pr", "E"), ("srk_noborn", "SnB"), ("pr_noborn", "EnB"), ("srk_sym", "Ssym"),
               ("srk_kconst", "Skc"), ("pr_kconst", "Ekc")):
    _tt = _t.replace("nB", "noB")
    put(f"ctPhi{_tt}", _A["osmotic coefficient"][_k], 3)
    put(f"ctPhiDiv{_tt}", _A["osmotic coefficient, CaCl2 and MgCl2"][_k], 3)
    put(f"ctCOx{_tt}", _A["CO2 x, salt-free"][_k], 1)
    put(f"ctCObr{_tt}", _A["CO2 in brine"][_k], 1)
    put(f"ctCOdiv{_tt}", _A["CO2 in CaCl2 and MgCl2 brines"][_k], 1)
    put(f"ctCHy{_tt}", _A["CH4 y_H2O, salt-free"][_k], 1)
    put(f"ctCOcv{_tt}", _CT["held_out"]["CO2 solubility_molality"][_k]["aad"], 1)
    put(f"ctObj{_tt}", _CT["objective"][_k], 1)
    put(f"ctCHx{_tt}", _A["CH4 x, salt-free"][_k], 1)
    put(f"ctCHbr{_tt}", _A["CH4 in brine"][_k], 1)
    put(f"ctCOy{_tt}", _A["CO2 y_H2O, salt-free"][_k], 1)
    put(f"ctCHcv{_tt}", _CT["held_out"]["CH4 solubility_molality"][_k]["aad"], 1)
# temperature-independent control as ranges over both models (and the final models alike)
_HO = _CT["held_out"]


def _rng(name, labels, keys):
    v = [(_HO[l][k]["aad"] if l in _HO else _A[l][k]) for l in labels for k in keys]
    put(f"{name}Lo", min(v), 1); put(f"{name}Hi", max(v), 1)


_KC, _FIN = ("srk_kconst", "pr_kconst"), ("srk", "pr")
for _nm, _ls in (("COx", ["CO2 x, salt-free"]), ("CHx", ["CH4 x, salt-free"]),
                 ("Tr", [f"{g} solubility" for g in _TR]), ("CObr", ["CO2 in brine"]),
                 ("CHbr", ["CH4 in brine"]), ("COy", ["CO2 y_H2O, salt-free"]),
                 ("COcv", ["CO2 solubility_molality"])):
    _rng(f"ctKc{_nm}", _ls, _KC)
    _rng(f"ctFin{_nm}", _ls, _FIN)
# the eleven fits of each model repeated from the same start with up to 20 solver restarts
# (stored results of the revision; arms "paper" and "conv")
_RS = {m: json.loads((RESD / f"cv2_compare_{m}.json").read_text())
       for m in ("srk", "pr")}
for _m, _t in (("srk", "S"), ("pr", "E")):
    put(f"rsObj{_t}", _RS[_m]["conv"][_m]["cost_all"], 1)
put("rsMaxD", max(abs(_RS[m]["conv"][m]["held_out"][p]["aad"] - _RS[m]["paper"][m]["held_out"][p]["aad"])
                  for m in _RS for p in _RS[m]["paper"][m]["held_out"]), 1)
_pd = _CT["paired"]["CO2 in CaCl2 and MgCl2 brines"]
put("ctDivBornS", _pd["srk_noborn"]["mean"]); put("ctDivBornE", _pd["pr_noborn"]["mean"])

# ---------- main-text summary (revision 1, Reviewer 1): deviations of both models on the same
# points, the laboratory-resampled 95 % interval of their difference, and the scatter between
# laboratories (GasBrineBench consensus: robust standard deviation, 1.4826 MAD, of the deviation
# of each source from the other sources at about the same state; per gas and property)
import data_band as DB  # noqa: E402
_cons = DB._consensus()


def _spread(prop, gas=None, absolute=False):
    a = _cons[_cons.property == prop]
    if gas:
        a = a[a.gas.fillna("") == gas]
    if len(a) < 8:
        return None
    if absolute:   # deviation in the property's own units: rel_dev x value of the other sources
        return DB._robust(a.dev * a.value / (1 + a.dev))
    return 100 * DB._robust(a.dev)


SUMMARY = (  # (CI key, label, consensus property, gas, absolute)
    ("CO2 x, salt-free", r"\ce{CO2} in water, $x$", "solubility_molality", "co2", False),
    ("CO2 y_H2O, salt-free", r"\ce{CO2}-rich phase, $y_\mathrm{H_2O}$", "y_h2o", "co2", False),
    ("CO2 in brine", r"\ce{CO2} in brines", "solubility_molality", "co2", False),
    ("CO2 mixed brines", r"\ce{CO2} in mixed brines", "solubility_molality", "co2", False),
    ("held out CO2 solubility_molality", r"\ce{CO2} solubility, held out", "solubility_molality", "co2", False),
    ("held out CO2 y_h2o", r"\ce{CO2}-rich phase, $y_\mathrm{H_2O}$, held out", "y_h2o", "co2", False),
    ("CH4 x, salt-free", r"\ce{CH4} in water, $x$", "solubility_molality", "ch4", False),
    ("CH4 y_H2O, salt-free", r"\ce{CH4}-rich phase, $y_\mathrm{H_2O}$", "y_h2o", "ch4", False),
    ("CH4 in brine", r"\ce{CH4} in brines", "solubility_molality", "ch4", False),
    ("held out CH4 solubility_molality", r"\ce{CH4} solubility, held out", "solubility_molality", "ch4", False),
    ("held out CH4 y_h2o", r"\ce{CH4}-rich phase, $y_\mathrm{H_2O}$, held out", "y_h2o", "ch4", False),
    ("N2 solubility", r"\ce{N2} solubility", "solubility_molality", "n2", False),
    ("H2 solubility", r"\ce{H2} solubility", "solubility_molality", "h2", False),
    ("held out H2 solubility_molality", r"\ce{H2} solubility, held out", "solubility_molality", "h2", False),
    ("C2H6 solubility", r"\ce{C2H6} solubility", "solubility_molality", "c2h6", False),
    ("C3H8 solubility", r"\ce{C3H8} solubility", "solubility_molality", "c3h8", False),
    ("density", r"Brine density", "rho", None, False),
    ("osmotic coefficient (abs)", r"Osmotic coefficient (absolute)", "phi_osm", None, True),
    ("vapor-pressure ratio (abs)", r"Vapor-pressure ratio (absolute)", "psat_ratio", None, True),
)
def _m(t):   # typeset minus sign
    return "$-$" + t[1:] if t.startswith("-") else t


_sl = []
for _key, _lab, _prop, _gas, _absq in SUMMARY:
    _r = _CI[_key]
    _nd = 3 if _absq else PCT
    _sig = _r["lo"] > 0 or _r["hi"] < 0
    _d = _m(f(_r["mean"], _nd))
    _sp = _spread(_prop, _gas, _absq)
    _sl.append(f"{_lab} & {_r['n']} & {_r['labs']} & " + " & ".join(bestn([_r[S], _r[E]], _nd))
               + " & " + (r"\textbf{%s}" % _d if _sig else _d)
               + f" & [{_m(f(_r['lo'], _nd))}, {_m(f(_r['hi'], _nd))}]"
               + " & " + ("--" if _sp is None else f(_sp, _nd)) + r" \\")
    if _key in ("held out CO2 y_h2o", "held out CH4 y_h2o", "C3H8 solubility"):
        _sl.append(r"\addlinespace")
write("tab_summary_rows.tex", "\n".join(_sl))
for _key, _t in (("CO2 y_H2O, salt-free", "COtwoy"), ("CH4 y_H2O, salt-free", "CHfoury"),
                 ("CO2 in brine", "COtwosol"), ("CO2 x, salt-free", "COtwox")):
    _p, _g = ("y_h2o" if "y_H2O" in _key else "solubility_molality"), _key[:3].lower()
    put(f"spread{_t}", _spread(_p, _g), 1)
    _r = _CI[_key]
    put(f"ci{_t}", _r["mean"]); put(f"ci{_t}lo", _r["lo"]); put(f"ci{_t}hi", _r["hi"])

write("numbers.tex", "%% generated by scripts/make_tables.py from the FINAL run; do not edit\n"
      + "\n".join(r"\newcommand{\N" + kk + "}{" + v + "}" for kk, v in N.items()))
print(f"wrote {len(N)} macros and tables to {OUT}")
