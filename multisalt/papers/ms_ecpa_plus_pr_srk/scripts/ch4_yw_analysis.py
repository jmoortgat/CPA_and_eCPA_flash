#!/usr/bin/env python3
"""Reviewer 2, point 7: why ms-eCPA+(PR) predicts a lower water content of the CH4-rich phase
than ms-eCPA+ (SRK) in the salt-free CH4-water system.

    python3 ch4_yw_analysis.py {srk|pr} OUT.json      (one model per process)
    (run_final.sh: OUT = ../results_cache/yw_<model>.json)

Part A, states on a T-P grid (salt-free, flash at z = 0.5/0.5):
    ln y_w = ln x_w + ln phi_w^aq - ln phi_w^V     (checked per state)
  * ln f_w^aq / P = ln x_w + ln phi_w^aq, and the pure-water value ln phi_w^0 against IAPWS-95
    (CoolProp HEOS);
  * ln phi_w^V in the coexisting gas, and ln phi_w^inf of water at infinite dilution in pure
    CH4, split analytically into the cross term -2 A12 I / B (the only term containing k12)
    and the rest (repulsion and the a_CH4 term); association of water is zero at infinite
    dilution (checked: engine total minus analytic sum);
  * Z of pure CH4, model vs CoolProp (Setzmann-Wagner);
  * sensitivities to a uniform shift of k12 (shift of Ck12, +-0.01): d ln y_w, d ln x_CH4,
    d ln phi_w^V, d ln phi_CH4^aq (infinite dilution in water).
Part B, every salt-free CH4 data point (GasBrineBench v1.2.0, reliable, scored 'ok' by the
all-data fit, fits.score_frame): the shift dk12 of k12 at that T that reproduces the measurement, solved
separately for y_w and for x_CH4 (secant on ln(pred) - ln(value)); then the x_CH4 AAD of each
temperature band when k12 is shifted by the median dk12 that fits y_w in that band.
Part C, CO2 (one-site cross association): Jacobian of (ln x_CO2, ln y_w) with respect to k13
and beta13 (shift of CO2X_B2) at a few states, and the shifts dk13 implied separately by
y_w and by x_CO2 for the salt-free data points.
Model, parameters and code: model_bind.py (the final all-data fits). The parameter shifts
change the binary values of the bound model (k12: Ck12; k13: Ck13; beta13: CO2X_B2) and rebind.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

MODEL, OUT = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_bind as MB  # noqa: E402
import fits  # noqa: E402
import CoolProp.CoolProp as CP  # noqa: E402

ENT, E = MB.bind(MODEL)
Z6 = np.zeros(6)
D1 = 1.0 if MODEL == "srk" else 1.0 + 2 ** 0.5
D2 = 0.0 if MODEL == "srk" else 1.0 - 2 ** 0.5
PRM = {n: float(E.get_param(n)[0]) for n in
       ("R", "a01", "c11", "b1", "Tc1", "a02", "c12", "b2", "Tc2", "S12A",
        "Ak12", "Bk12", "Ck12")}
RG = PRM["R"]
_FIT = fits.record(MODEL)["x_best"]
X0 = {n: float(_FIT[n]) for n in
      ("Ak12", "Bk12", "Ck12", "Ak13", "Bk13", "Ck13", "CO2X_B0", "CO2X_B1", "CO2X_B2")}
assert all(X0[n] == float(ENT.M._binv[n]) for n in X0), "bound binaries differ from the fit"


def k12(T):
    t = T / PRM["Tc1"]
    return X0["Ak12"] * t * t + X0["Bk12"] * t + X0["Ck12"]


def a_i(a0, c1, Tc, T):
    return a0 * (1 + c1 * (1 - (T / Tc) ** 0.5)) ** 2


def setp(**kw):
    """Shift parameters (absolute values) and re-bind the engine."""
    ENT.M._binv.update({**{k: X0[k] for k in X0}, **kw})
    ENT._bind()


def flash(T, P):
    for zg in (0.5, 0.3, 0.7, 0.9, 0.1):
        r = E.stability_flash(T, P, np.array([1 - zg, zg, 0.0]), Z6)
        if r["phases"] == 2 and r["has_flash"] and r["flash"]["converged"]:
            f = r["flash"]
            if abs(f["y_gas"][1] - f["x_aq"][1]) > 1e-3:
                return f
    return None


def infdil_w_gas(T, P):
    """ln phi of water at infinite dilution in pure CH4: engine and analytic split."""
    y = np.array([1e-12, 1 - 1e-12, 0.0])
    lp, v = E.lnphi_gas(y, T, P * 1e5)
    Z = float(v[0])
    a1 = a_i(PRM["a01"], PRM["c11"], PRM["Tc1"], T)
    a2 = a_i(PRM["a02"], PRM["c12"], PRM["Tc2"], T)
    kk = PRM_k12_engine(T)
    s = P * 1e5 / (RG * T)
    A2, B2, B1 = a2 * s / (RG * T), PRM["b2"] * s, PRM["b1"] * s
    A12 = (a1 * a2) ** 0.5 * (1 - kk) * s / (RG * T)
    I = np.log((Z + D1 * B2) / (Z + D2 * B2)) / (D1 - D2)
    cross = -2 * A12 * I / B2
    rest = -np.log(Z - B2) + B1 / B2 * (Z - 1) + A2 * B1 / B2 ** 2 * I
    dk = 2 * (a1 * a2) ** 0.5 * s / (RG * T) * I / B2     # d ln phi / d k12
    return dict(lnphi=float(lp[0]), Z=Z, cross=float(cross), rest=float(rest),
                assoc=float(lp[0] - cross - rest), dlnphi_dk12=float(dk),
                I=float(I), v_over_b=float(Z / B2), sqrt_a1a2=float((a1 * a2) ** 0.5),
                a12=float((a1 * a2) ** 0.5 * (1 - kk)))


def PRM_k12_engine(T):
    t = T / PRM["Tc1"]
    return (float(E.get_param("Ak12")[0]) * t * t + float(E.get_param("Bk12")[0]) * t
            + float(E.get_param("Ck12")[0]))


def state(T, P):
    f = flash(T, P)
    if f is None:
        return None
    x = np.asarray(f["x_aq"], float)[:3]
    y = np.asarray(f["y_gas"], float)[:3]
    la, va, _ = E.lnphi_aq(x, Z6, T, P * 1e5)
    lg, vg = E.lnphi_gas(y, T, P * 1e5)
    lw0, vw0, _ = E.lnphi_aq(np.array([1.0, 0, 0]), Z6, T, P * 1e5)
    lc, vc = E.lnphi_gas(np.array([0, 1.0, 0]), T, P * 1e5)
    lci, _, _ = E.lnphi_aq(np.array([1 - 1e-10, 1e-10, 0]), Z6, T, P * 1e5)
    W = CP.AbstractState("HEOS", "Water"); W.update(CP.PT_INPUTS, P * 1e5, T)
    M = CP.AbstractState("HEOS", "Methane"); M.update(CP.PT_INPUTS, P * 1e5, T)
    out = dict(T=T, P=P, x_w=x[0], x_ch4=x[1], y_w=y[0], Z_gas=f["Z_gas"], Z_aq=f["Z_aq"],
               lnphi_w_aq=la[0], lnphi_w_V=lg[0], lnphi_ch4_V=lg[1], lnphi_ch4_aq=la[1],
               lnfw_over_P=np.log(x[0]) + la[0],
               lnphi_w0=lw0[0], lnphi_w0_iapws=float(np.log(W.fugacity_coefficient(0))),
               Z_ch4=float(vc[0]), Z_ch4_ref=float(M.compressibility_factor()),
               lnphi_ch4_pure=lc[1], lnphi_ch4_pure_ref=float(np.log(M.fugacity_coefficient(0))),
               lnphi_ch4_inf_aq=lci[1], k12=k12(T))
    out["check_lny"] = float(np.log(y[0]) - (np.log(x[0]) + la[0] - lg[0]))
    out["infdil"] = infdil_w_gas(T, P)
    # sensitivities to a uniform shift of k12
    sens = {}
    for d in (+0.01, -0.01):
        setp(Ck12=X0["Ck12"] + d)
        g = flash(T, P)
        lci_d, _, _ = E.lnphi_aq(np.array([1 - 1e-10, 1e-10, 0]), Z6, T, P * 1e5)
        sens[d] = (np.log(g["y_gas"][0]), np.log(g["x_aq"][1]),
                   E.lnphi_gas(np.asarray(g["y_gas"][:3]), T, P * 1e5)[0][0], lci_d[1],
                   infdil_w_gas(T, P)["lnphi"])
    setp()
    dd = [(a - b) / 0.02 for a, b in zip(sens[0.01], sens[-0.01])]
    out.update(dlny_dk12=dd[0], dlnx_dk12=dd[1], dlnphiwV_dk12=dd[2],
               dlnphich4aq_dk12=dd[3], dlnphiw_inf_dk12_fd=dd[4])
    return {k: (float(v) if isinstance(v, (np.floating, float, int)) else v)
            for k, v in out.items()}


def implied(fun, T, P, value, name, dmax=0.6):
    """Shift d of parameter `name` (added to its fitted value) with ln fun(d) = ln value."""
    def g(d):
        setp(**{name: X0[name] + d})
        try:
            v = fun(T, P)
        except Exception:  # noqa: BLE001
            return float("nan")
        return np.log(v) - np.log(value) if (np.isfinite(v) and v > 0) else float("nan")
    d0, d1 = 0.0, 0.02
    g0, g1 = g(d0), g(d1)
    for _ in range(12):
        if not (np.isfinite(g0) and np.isfinite(g1)) or g1 == g0:
            setp(); return float("nan"), g0
        d2 = d1 - g1 * (d1 - d0) / (g1 - g0)
        d2 = float(np.clip(d2, -dmax, dmax))
        d0, g0 = d1, g1
        d1, g1 = d2, g(d2)
        if np.isfinite(g1) and abs(g1) < 1e-6:
            break
    setp()
    return (d1 if np.isfinite(g1) and abs(g1) < 1e-4 else float("nan")), None


def yfun(gas):
    return lambda T, P: ENT.y_h2o(gas, T, P, Z6)


def xfun(gas):
    MW = 0.01801528

    def f(T, P):
        m = ENT.solubility(gas, T, P, Z6)
        if gas == "ch4":
            return m * MW / (1 + m * MW)
        return m * MW / (1 + m * MW)   # salt-free: x_c = m Mw / (1 + m Mw)
    return f


def data(gas):
    d = fits.score_frame(MODEL)
    ions = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
    d = d[(d.gas == gas) & (d[ions].fillna(0).sum(axis=1) == 0) & d.reliable
          & (d.status == "ok") & d.property.isin(["y_h2o", "xc_saltfree"])]
    return d


def part_b(gas, pname):
    rows = []
    d = data(gas)
    for r in d.itertuples():
        fun = yfun(gas) if r.property == "y_h2o" else xfun(gas)
        setp()
        try:
            p0 = fun(r.T_K, r.P_bar)
        except Exception:  # noqa: BLE001
            p0 = float("nan")
        dk, _ = implied(fun, float(r.T_K), float(r.P_bar), float(r.value), pname)
        rows.append(dict(prop=r.property, T=float(r.T_K), P=float(r.P_bar), value=float(r.value),
                         pred_score=float(r.pred), pred_here=float(p0), source=r.source,
                         dk=float(dk)))
    return rows


def x_aad_at_shift(rows, lo, hi, shift):
    """x_CH4 AAD [%] of the band [lo, hi) with k12 shifted by `shift`."""
    xs = [r for r in rows if r["prop"] == "xc_saltfree" and lo <= r["T"] < hi]
    setp(Ck12=X0["Ck12"] + shift)
    f = xfun("ch4")
    dev = []
    for r in xs:
        try:
            dev.append(abs(f(r["T"], r["P"]) / r["value"] - 1) * 100)
        except Exception:  # noqa: BLE001
            pass
    setp()
    return float(np.mean(dev)) if dev else float("nan"), len(dev)


def main():
    t0 = time.time()
    res = dict(model=MODEL, params=PRM, x0=X0, delta=(D1, D2), provenance=MB.provenance())
    # ---- Part A
    A = []
    for T in (298.15, 311.0, 323.15, 344.26, 373.15, 423.15, 473.15):
        for P in (50.0, 100.0, 200.0, 300.0, 500.0, 700.0, 1000.0):
            s = state(T, P)
            if s is not None:
                A.append(s)
    res["A"] = A
    print("A done", len(A), time.time() - t0, flush=True)
    # ---- Part B (CH4: k12)
    rows = part_b("ch4", "Ck12")
    res["B"] = rows
    print("B done", len(rows), time.time() - t0, flush=True)
    bands = ((273.0, 323.15), (323.15, 373.15), (373.15, 473.15), (473.15, 700.0))
    summ = []
    for lo, hi in bands:
        dy = np.array([r["dk"] for r in rows if r["prop"] == "y_h2o" and lo <= r["T"] < hi])
        dx = np.array([r["dk"] for r in rows if r["prop"] == "xc_saltfree" and lo <= r["T"] < hi])
        dy, dx = dy[np.isfinite(dy)], dx[np.isfinite(dx)]
        med_y = float(np.median(dy)) if dy.size else float("nan")
        aad0 = x_aad_at_shift(rows, lo, hi, 0.0)
        aady = x_aad_at_shift(rows, lo, hi, med_y) if np.isfinite(med_y) else (float("nan"), 0)
        summ.append(dict(lo=lo, hi=hi, n_y=int(dy.size), n_x=int(dx.size),
                         med_dk_y=med_y, med_dk_x=float(np.median(dx)) if dx.size else None,
                         q25_dk_y=float(np.percentile(dy, 25)) if dy.size else None,
                         q75_dk_y=float(np.percentile(dy, 75)) if dy.size else None,
                         q25_dk_x=float(np.percentile(dx, 25)) if dx.size else None,
                         q75_dk_x=float(np.percentile(dx, 75)) if dx.size else None,
                         x_aad_fit=aad0[0], x_aad_at_y_shift=aady[0], n_x_aad=aad0[1]))
    res["B_summary"] = summ
    print("B summary", time.time() - t0, flush=True)
    # ---- Part C (CO2)
    J = []
    for T in (298.15, 323.15, 373.15, 423.15):
        for P in (100.0, 300.0):
            out = {}
            for name, h in (("Ck13", 0.01), ("CO2X_B2", 0.1)):
                v = []
                for s in (+h, -h):
                    setp(**{name: X0[name] + s})
                    try:
                        v.append((np.log(ENT.y_h2o("co2", T, P, Z6)),
                                  np.log(xfun("co2")(T, P))))
                    except Exception:  # noqa: BLE001
                        v.append((np.nan, np.nan))
                setp()
                out[name] = [(a - b) / (2 * h) for a, b in zip(v[0], v[1])]
            J.append(dict(T=T, P=P, dlny_dk13=out["Ck13"][0], dlnx_dk13=out["Ck13"][1],
                          dlny_db13=out["CO2X_B2"][0], dlnx_db13=out["CO2X_B2"][1]))
    res["C_jac"] = J
    res["C_B"] = part_b("co2", "Ck13")
    print("C done", time.time() - t0, flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT, time.time() - t0)


if __name__ == "__main__":
    main()
