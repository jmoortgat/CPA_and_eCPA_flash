"""R2.11: the vapor-liquid change of the CO2-rich phase at 298.15 K.

For each brine of Section 4.6 (feed 0.90 mol water + 0.10 mol CO2; NaCl 0, 1, 4 and
CaCl2 2 mol/kg), we follow two two-phase solutions over 56-76 bar:
  V branch: aqueous phase + CO2-rich phase on its vapor root,
  L branch: aqueous phase + CO2-rich phase on its dense (liquid) root.
Each is solved by Newton on ln f_k,a = ln f_k,g (k = water, CO2) at fixed totals, with
the exact single-phase derivatives of twophase_exact.exact_derivs. Tangent-plane test of
each solution against the other root of the CO2-rich phase at the same composition y:
  tm = sum_k y_k [ln phi_k(other root, y) - ln phi_k(this root, y)]
tm < 0 => this solution is metastable (the other root lies below the tangent plane).
c_f and alpha_T of the stable solution (exact_twophase) on both sides; the omitted
paper states (65.12 bar) recomputed on the stable branch; the three-phase pressure p3
(tm = 0) compared with the model's pure-CO2 saturation pressure and Span-Wagner's.
Usage: python vl_branches.py {srk|pr} OUT.json
(tp_ref_stable.py imports the branch solver of this file.)
"""
import json, sys
from pathlib import Path
import numpy as np
M, OUT = sys.argv[1], Path(sys.argv[2])
sys.argv = [sys.argv[0], M, "/dev/null"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twophase_exact as X  # noqa
import CoolProp.CoolProp as CP
from scipy.optimize import brentq
W, L = X.W, X.L
RG, MW = W.RG, W.MW
T = 298.15
PG = np.unique(np.r_[np.geomspace(10, 600, 60), [100.0, 300.0]])
PAPER_P = [float(p) for p in PG if 56 <= p <= 76]
PF_FINE = sorted(set(np.round(np.arange(57.0, 73.01, 0.5), 2).tolist() + PAPER_P))
PF_COARSE = sorted(set([60.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0] + PAPER_P))


def gas_root(y, p, Zseed):
    lp, v = W.E.lnphi_gas(y, T, p * 1e5, Z_init=Zseed, chi_init=0.99)
    v = np.asarray(v, float)
    if not (np.all(np.isfinite(lp)) and L._gas_mech_stable(v, y, T, p * 1e5)):
        raise W.Fail("gas root")
    return np.asarray(lp, float), v


def other_root_tm(y, p, v_this):
    """tm of the other mechanically stable root at y (None if only one root)."""
    lp_this = np.asarray(L._gas_lnphi_evaluate(v_this, y, T, p * 1e5)).real
    B = (L.b1 * y[0] + L.b2 * y[1] + L.b3 * y[2]) * p * 1e5 / (RG * T)
    for zs in ((1.0, 0.8, 0.6) if v_this[0] < 0.4 else (1.3 * B, 1.6 * B, 2.0 * B)):
        try:
            lp, v = gas_root(y, p, zs)
        except Exception:
            continue
        if abs(v[0] - v_this[0]) > 1e-4 * v_this[0]:
            return float(np.dot(y, lp - lp_this)), float(v[0])
    return None, None


def solve_branch(p, N, nion, nG0, vA0, vG0):
    nG = nG0.copy(); vA = vA0.copy(); vG = vG0.copy()
    comps = [0, 2]
    for it in range(60):
        nA = N - nG
        lfa, VA, vA = W.aq_state(nA, nion, T, p, vA)
        lfg, VG, vG = W.gas_state(nG, T, p, vG)
        if not L._gas_mech_stable(vG, nG / nG.sum(), T, p * 1e5):
            raise W.Fail("unstable gas root")
        r = lfa[comps] - lfg[comps]
        A = X.exact_derivs("aq", nA, nion, T, p, vA, comps)
        G = X.exact_derivs("gas", nG, None, T, p, vG, comps)
        d = np.linalg.solve(A["L"] + G["L"], r)
        step = np.zeros(3); step[comps] = d
        lam = 1.0
        while np.any((nG + lam * step)[comps] <= 0) or np.any((N - nG - lam * step)[comps] <= 0):
            lam *= 0.5
        nG = nG + lam * step
        if np.max(np.abs(r)) < 1e-10:
            break
    else:
        raise W.Fail("newton")
    nA = N - nG
    fl = dict(nphase=2, nA=nA, nG=nG, VA=VA, VG=VG, VT=VA + VG, warmA=vA, warmG=vG)
    return fl


def run_case(salt, m, PF, zg=0.10):
    N = np.zeros(3); N[0] = 1 - zg; N[2] = zg
    nion = W.SALT[salt] * m * MW * N[0]
    out = {}
    for br, pstart, order in (("V", PF[0], PF), ("L", PF[-1], PF[::-1])):
        fl0 = W.flash(T, pstart, N, nion)
        nG, vA, vG = fl0["nG"].copy(), fl0["warmA"].copy(), fl0["warmG"].copy()
        pts = []
        for p in order:
            try:
                fl = solve_branch(p, N, nion, nG, vA, vG)
            except Exception as e:
                pts.append(dict(p=p, fail=str(e))); break
            nG, vA, vG = fl["nG"], fl["warmA"], fl["warmG"]
            y = nG / nG.sum()
            tm, Zo = other_root_tm(y, p, vG)
            ex = X.exact_twophase(T, p, N, nion, fl)
            V = fl["VT"]
            print(M, salt, m, br, p, round(float(vG[0]), 5), tm, flush=True)
            pts.append(dict(p=p, Zg=float(vG[0]), vg_molar=fl["VG"] / nG.sum(), yw=float(y[0]),
                            tm=tm, Z_other=Zo, VT=V, cf=-ex["dVdp"] / V * 10, aT=ex["dVdT"] / V,
                            flagged=bool(ex["unstable"])))
        out[br] = sorted(pts, key=lambda d: d["p"])
    # paper flash at the paper grid points: which branch, metastable?
    paper = []
    for p in PAPER_P:
        fl = W.flash(T, p, N, nion)
        y = fl["nG"] / fl["nG"].sum()
        tm, _ = other_root_tm(y, p, fl["warmG"])
        paper.append(dict(p=p, Zg=float(fl["warmG"][0]), tm=tm))
    # three-phase pressure: tm of V branch = 0 (interpolated on the fine grid)
    V = [d for d in out["V"] if "fail" not in d and d["tm"] is not None]
    p3 = None
    for a, b in zip(V[:-1], V[1:]):
        if a["tm"] > 0 >= b["tm"]:
            p3 = a["p"] + (b["p"] - a["p"]) * a["tm"] / (a["tm"] - b["tm"])
    return dict(salt=salt, m=m, branches=out, paper=paper, p3=p3)


def psat_pure():
    """pure-CO2 saturation pressure of the model at T (equal ln phi on both roots)."""
    Y = np.array([0.0, 0.0, 1.0])

    def g(p):
        lv, vv = gas_root(Y, p, 1.0)
        B = L.b3 * p * 1e5 / (RG * T)
        ll, vl = gas_root(Y, p, 1.5 * B)
        if abs(vv[0] - vl[0]) < 1e-4 * vl[0]:
            return None
        return lv[2] - ll[2]
    ps = np.arange(50.0, 80.01, 0.5)
    gs = []
    for p in ps:
        try:
            gs.append(g(p))
        except Exception:
            gs.append(None)
    for a, b, ga, gb in zip(ps[:-1], ps[1:], gs[:-1], gs[1:]):
        if ga is not None and gb is not None and ga < 0 <= gb:
            return brentq(g, a, b, xtol=1e-6)
    raise RuntimeError(str(list(zip(ps, gs))))


if __name__ == "__main__":
    res = dict(model=M, T=T, psat_model=psat_pure(),
               psat_sw=CP.PropsSI("P", "T", T, "Q", 0, "CO2") / 1e5, cases=[])
    print(M, "psat", res["psat_model"], res["psat_sw"], flush=True)
    for salt, m in (("NaCl", 0.0), ("NaCl", 1.0), ("NaCl", 4.0), ("CaCl2", 2.0)):
        c = run_case(salt, m, PF_FINE if (salt == "NaCl" and m == 1.0) else PF_COARSE)
        res["cases"].append(c)
        print(M, salt, m, "p3", c["p3"], [(d["p"], round(d["tm"], 6) if d["tm"] is not None else None) for d in c["paper"]], flush=True)
    res["provenance"] = W.MB.provenance()
    OUT.write_text(json.dumps(res))
    print("done")
