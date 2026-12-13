"""R2.10/R2.11: Span-Wagner reference for c_f at 298.15 K on the STABLE two-phase solution
(the branches and tangent-plane test of vl_branches.py), 1 mol/kg NaCl, 57-73 bar, and the
decomposition of dV_T/dp into aqueous, CO2-rich and transfer terms (as tp_reference.py).
Reference: CO2-rich phase = pure CO2 from Span-Wagner on its own stable side (vapor below
64.34 bar, liquid above); aqueous term and dn_g/dp from the model.
Usage: python tp_ref_stable.py {srk|pr} OUT.json
"""
import sys, json
from pathlib import Path
M, OUT = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vl_branches import (T, X, W, MW, PF_FINE, np, CP,  # noqa: E402  (binds the model)
                         solve_branch, other_root_tm)


def sw(p):
    d = CP.PropsSI("Dmolar", "T", T, "P", p * 1e5, "CO2")
    k = CP.PropsSI("isothermal_compressibility", "T", T, "P", p * 1e5, "CO2")
    return 1.0 / d, k * 1e6


def decompose(p, N, nion, fl):
    comps = [0, 2]
    A = X.exact_derivs("aq", fl["nA"], nion, T, p, fl["warmA"], comps)
    G = X.exact_derivs("gas", fl["nG"], None, T, p, fl["warmG"], comps)
    Gm = A["L"] + G["L"]
    dV = G["Vn"] - A["Vn"]
    dn = np.linalg.solve(Gm, A["Lp"] - G["Lp"])
    VA, VG = fl["VA"], fl["VG"]
    t_aq, t_g, t_tr = A["Vp"], G["Vp"], float(dV @ dn)
    cf = -(t_aq + t_g + t_tr) / (VA + VG) * 10
    nG = fl["nG"].sum()
    vsw, ksw = sw(p)
    dVr = dV.copy(); dVr[1] = vsw - A["Vn"][1]
    VGr = nG * vsw
    cf_ref = -(t_aq - VGr * ksw / 10 + float(dVr @ dn)) / (VA + VGr) * 10
    return dict(p=p, cf=cf, cf_ref=cf_ref, frac_g=t_g / (t_aq + t_g + t_tr),
                frac_tr=t_tr / (t_aq + t_g + t_tr), kG=-G["Vp"] / VG * 10, k_sw=ksw,
                vG_molar=VG / nG, v_sw=vsw, Zg=float(fl["warmG"][0]))


salt, m = "NaCl", 1.0
N = np.zeros(3); N[0] = 0.9; N[2] = 0.1
nion = W.SALT[salt] * m * MW * N[0]
rows = []
for br, pstart, order in (("V", PF_FINE[0], PF_FINE), ("L", PF_FINE[-1], PF_FINE[::-1])):
    fl0 = W.flash(T, pstart, N, nion)
    nG, vA, vG = fl0["nG"].copy(), fl0["warmA"].copy(), fl0["warmG"].copy()
    for p in order:
        try:
            fl = solve_branch(p, N, nion, nG, vA, vG)
        except Exception:
            break
        nG, vA, vG = fl["nG"], fl["warmA"], fl["warmG"]
        tm, _ = other_root_tm(nG / nG.sum(), p, vG)
        if tm is not None and tm < 0:
            continue                       # metastable: not used
        r = decompose(p, N, nion, fl); r["branch"] = br
        rows.append(r)
# keep one entry per pressure (both branches coincide where only one root exists)
seen, out = set(), []
for r in sorted(rows, key=lambda r: r["p"]):
    k = round(r["p"], 4)
    if k not in seen:
        seen.add(k); out.append(r)
OUT.write_text(json.dumps(dict(model=M, T=T, salt=salt, m=m, rows=out, provenance=W.MB.provenance())))
for r in out:
    print(M, round(r["p"], 2), r["branch"], round(r["Zg"], 4), "cf %.5f ref %.5f dev %+.3f" % (r["cf"], r["cf_ref"], r["cf"] / r["cf_ref"] - 1))
