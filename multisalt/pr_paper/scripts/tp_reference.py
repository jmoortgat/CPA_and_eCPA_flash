"""R2.10: independent reference for the two-phase compressibility c_f of CO2-brine.

For each model (separate process) and each state of the paper's grid at 298.15 K
(60-100 bar) and 348.15 K (80-250 bar), feed 0.90 mol water + 0.10 mol CO2 in
1 mol/kg NaCl (as Section 4.6 / twophase_worker.py):
  dV_T/dp = (dV_a/dp)_n + (dV_g/dp)_n + sum_l (v_lg - v_la) dn_lg/dp
            [aqueous]      [CO2-rich]     [phase transfer]
Every term from twophase_exact.exact_derivs (exact).
Reference: the CO2-rich-phase term replaced by pure CO2 from Span-Wagner
(CoolProp), V_g -> n_g v_SW(T,p), (dV_g/dp) -> -n_g v_SW kappa_SW; v_CO2,g in the
transfer term replaced by v_SW. The aqueous term and dn_g/dp are the model's.
Also: Le Chatelier-Braun check c_f >= c_frozen = sum_a V_a kappa_a / V_T, and the
eigenvalues of G = L_a + L_g (positive for stable phases), at every state.
Usage: python tp_reference.py {srk|pr} OUT.json
"""
import json, sys
from pathlib import Path
import numpy as np
M, OUT = sys.argv[1], Path(sys.argv[2])
sys.argv = [sys.argv[0], M, "/dev/null"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twophase_exact as X  # noqa
import CoolProp.CoolProp as CP
W = X.W
RG, MW = W.RG, W.MW
Y = np.array([0.0, 0.0, 1.0])
PG = np.unique(np.r_[np.geomspace(10, 600, 60), [100.0, 300.0]])


def pure_model(T, p):
    """molar volume and kappa_T [1/MPa] of pure CO2, lowest-G stable root."""
    cands = []
    for zi in (1.0, 1.5 * X.L.b3 * p * 1e5 / (X.L.R * T), 0.3):
        try:
            lp, v = W.E.lnphi_gas(Y, T, p * 1e5, Z_init=zi, chi_init=0.99)
        except Exception:
            continue
        if np.all(np.isfinite(lp)) and X.L._gas_mech_stable(np.asarray(v, float), Y, T, p * 1e5):
            cands.append((lp[2], np.asarray(v, float)))
    v = min(cands, key=lambda c: c[0])[1]
    D = X.exact_derivs("gas", Y.copy(), None, T, p, v, [2])
    return float(D["Vn"][0]), float(-D["Vp"] / D["Vn"][0] * 10.0)


def sw(T, p):
    d = CP.PropsSI("Dmolar", "T", T, "P", p * 1e5, "CO2")
    k = CP.PropsSI("isothermal_compressibility", "T", T, "P", p * 1e5, "CO2")
    return 1.0 / d, k * 1e6     # m3/mol, 1/MPa


def state(T, p, m=1.0, zg=0.10, gas="co2", salt="NaCl"):
    N = np.zeros(3); N[0] = 1 - zg; N[W.SLOT[gas]] = zg
    nion = W.SALT[salt] * m * MW * N[0]
    fl = W.flash(T, p, N, nion)
    if fl["nphase"] != 2:
        return None
    comps = [0, 2]
    A = X.exact_derivs("aq", fl["nA"], nion, T, p, fl["warmA"], comps)
    G = X.exact_derivs("gas", fl["nG"], None, T, p, fl["warmG"], comps)
    Gm = A["L"] + G["L"]
    dV = G["Vn"] - A["Vn"]
    dn = np.linalg.solve(Gm, A["Lp"] - G["Lp"])            # per bar
    VA, VG = fl["VA"], fl["VG"]
    VT = VA + VG
    t_aq, t_g, t_tr = A["Vp"], G["Vp"], float(dV @ dn)     # m3/bar
    cf = -(t_aq + t_g + t_tr) / VT * 10
    cfroz = -(t_aq + t_g) / VT * 10
    # identity: transfer = -dV^T G^-1 dV / RT (per Pa) -> check
    tr_id = float(-dV @ np.linalg.solve(Gm, dV) / (RG * T) * 1e5)
    nG = fl["nG"].sum()
    y = fl["nG"] / nG
    vsw, ksw = sw(T, p)
    vpm, kpm = pure_model(T, p)
    kG = -G["Vp"] / VG * 10
    # reference: CO2-rich phase = pure CO2 (Span-Wagner)
    VGr = nG * vsw
    dVr = dV.copy(); dVr[1] = vsw - A["Vn"][1]
    t_tr_r = float(dVr @ dn)
    VTr = VA + VGr
    cf_ref = -(t_aq - VGr * ksw / 10 + t_tr_r) / VTr * 10
    return dict(T=T, p=p, VT=VT, VA=VA, VG=VG, nG=fl["nG"].tolist(), yw=float(y[0]),
                cf=cf, cf_frozen=cfroz, kA=-A["Vp"] / VA * 10, kG=kG,
                frac_aq=t_aq / (t_aq + t_g + t_tr), frac_g=t_g / (t_aq + t_g + t_tr),
                frac_tr=t_tr / (t_aq + t_g + t_tr), tr_identity_rel=abs(tr_id - t_tr) / abs(t_tr),
                eigG=np.linalg.eigvalsh(0.5 * (Gm + Gm.T)).tolist(),
                vG_molar=VG / nG, v_pure_model=vpm, k_pure_model=kpm, v_sw=vsw, k_sw=ksw,
                vco2_aq=float(A["Vn"][1]), vco2_g=float(G["Vn"][1]), dnco2_dp=float(dn[1]),
                cf_ref=cf_ref)


rows = []
for T, lo, hi in ((298.15, 59, 101), (348.15, 79, 251), (423.15, 100, 400)):
    for p in PG:
        if lo <= p <= hi:
            try:
                r = state(T, float(p))
            except Exception as e:
                r = dict(T=T, p=float(p), fail=str(e))
            if r:
                rows.append(r)
                print(M, T, round(p, 2), {k: (round(v, 5) if isinstance(v, float) else None) for k, v in r.items() if k in ("cf", "cf_ref", "cf_frozen", "frac_g", "frac_tr", "kG", "k_sw", "k_pure_model")}, flush=True)
# Le Chatelier-Braun and positivity over the whole paper set (all brines, both gases)
lcb = []
for gas, zg in (("co2", 0.10), ("ch4", 0.05)):
    for salt, m in (("NaCl", 0.0), ("NaCl", 1.0), ("NaCl", 4.0), ("CaCl2", 2.0)):
        for T in (298.15, 348.15, 423.15):
            for p in PG[PG >= 20]:
                N = np.zeros(3); N[0] = 1 - zg; N[W.SLOT[gas]] = zg
                nion = W.SALT[salt] * m * MW * N[0]
                try:
                    fl = W.flash(T, float(p), N, nion)
                    if fl["nphase"] != 2:
                        continue
                    comps = [0, W.SLOT[gas]]
                    A = X.exact_derivs("aq", fl["nA"], nion, T, float(p), fl["warmA"], comps)
                    G = X.exact_derivs("gas", fl["nG"], None, T, float(p), fl["warmG"], comps)
                except Exception:
                    continue
                Gm = A["L"] + G["L"]
                dV = G["Vn"] - A["Vn"]
                tr = float(dV @ np.linalg.solve(Gm, A["Lp"] - G["Lp"]))
                lcb.append(dict(gas=gas, salt=salt, m=m, T=T, p=float(p),
                                stab=bool(A["Vp"] < 0 and G["Vp"] < 0),
                                eigmin=float(np.linalg.eigvalsh(0.5 * (Gm + Gm.T)).min()),
                                tr=tr, ratio=(A["Vp"] + G["Vp"] + tr) / (A["Vp"] + G["Vp"])))
OUT.write_text(json.dumps(dict(model=M, rows=rows, lcb=lcb, provenance=W.MB.provenance())))
print("done")
