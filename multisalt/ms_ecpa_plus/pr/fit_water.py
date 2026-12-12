"""Pure-water CPA parameters for the PR fork.

Fits (a0, b, c1, eps/k, beta) of the 4C water model on the PR cubic to
IAPWS-95 saturated vapour pressure and saturated-liquid density (CoolProp
'Water' = IAPWS-95), T = 275-625 K every 10 K (36 points, Tr 0.42-0.97).
Objective = AAD per block (psat, rho_liq), equal block weights, the same
exact-AAD residual form as the refits: r_i = sqrt(|rel_i| / n_block).

The SRK water of ms-eCPA (b = 14.515 cm3/mol, c1 = 0.6736, a0/(R b) =
1017.3 K, eps/k = 2003.25 K, beta = 0.0692; cited from Coelho 2025 in
Paper I, no fitting script exists) is evaluated on the same 36 points for
comparison.

Usage:  python -m ms_ecpa_plus.pr.fit_water [--write]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares

from . import load, set_params
from .verify_pr import kernel_aq, kernel_gas

OUT = Path(__file__).resolve().parent / "params" / "pr_water.json"
T_GRID = np.arange(275.0, 626.0, 10.0)
MW = 0.01801528


def iapws(T):
    import CoolProp.CoolProp as CP
    return (CP.PropsSI("P", "T", T, "Q", 0, "Water"),
            CP.PropsSI("D", "T", T, "Q", 0, "Water"))


def sat_point(mod, T, p0):
    """(psat [Pa], rho_liq [kg/m3]) of the model at T; NaN if it fails."""
    def f(lnP):
        Pa = np.exp(lnP)
        la = kernel_aq(mod, (1.0, 0.0, 0.0), T, Pa)[1][0]
        lg = kernel_gas(mod, (1.0, 0.0, 0.0), T, Pa)[1][0]
        return la - lg
    # Near the critical point the liquid and gas solves can converge to the SAME root at
    # one end of a wide bracket, where f = 0 trivially; such a root is rejected (the two
    # phases must differ in Z), and a narrow bracket around the reference is tried first.
    lnP = None
    for flo_, fhi_ in ((0.8, 1.25), (0.5, 1.6)):
        lo, hi = np.log(flo_ * p0), np.log(fhi_ * p0)
        try:
            flo, fhi = f(lo), f(hi)
            k = 0
            while flo * fhi > 0 and k < 6:
                lo, hi = lo - 0.7, hi + 0.5
                flo, fhi = f(lo), f(hi)
                k += 1
            if flo * fhi > 0:
                continue
            cand = brentq(f, lo, hi, xtol=1e-13, rtol=1e-13)
        except Exception:
            continue
        Pc = np.exp(cand)
        Za = kernel_aq(mod, (1.0, 0.0, 0.0), T, Pc)[0]
        Zg = kernel_gas(mod, (1.0, 0.0, 0.0), T, Pc)[0]
        if abs(Zg - Za) > 1e-3 * abs(Zg):
            lnP = cand
            break
    if lnP is None:
        return np.nan, np.nan
    Pa = np.exp(lnP)
    Z = kernel_aq(mod, (1.0, 0.0, 0.0), T, Pa)[0]
    return Pa, Pa / (Z * mod.parameters.R * T) * MW


def evaluate(mod, data):
    ps, rs = [], []
    for T, (p0, r0) in zip(T_GRID, data):
        p, r = sat_point(mod, T, p0)
        ps.append(p); rs.append(r)
    ps, rs = np.array(ps), np.array(rs)
    p0 = np.array([d[0] for d in data]); r0 = np.array([d[1] for d in data])
    return (ps / p0 - 1, rs / r0 - 1)


def _theta_to_params(th):
    from ms_ecpa.parameters import R
    b1 = th[0] * 1e-5
    return dict(b1=b1, a01=th[1] * 1000 * R * b1, c11=th[2],
                epsW=th[3] * 1000.0, bettaW=th[4] * 1e-2)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    import ms_ecpa
    import ms_ecpa.newton  # noqa: F401
    data = [iapws(T) for T in T_GRID]
    pkg = load()
    ep, er = evaluate(ms_ecpa, data)
    srk = dict(psat=100 * np.nanmean(np.abs(ep)), rho=100 * np.nanmean(np.abs(er)),
               nfail=int(np.isnan(ep).sum()))
    print(f"SRK (ms-eCPA production water): psat AAD {srk['psat']:.3f} %  "
          f"rho_liq AAD {srk['rho']:.3f} %  failures {srk['nfail']}")
    P = pkg.parameters
    th0 = np.array([P.b1 / 1e-5, P.a01 / (P.R * P.b1) / 1000, P.c11,
                    P.epsW / 1000, P.bettaW / 1e-2])
    ep, er = evaluate(pkg, data)
    print(f"PR start ({P.WATER_SOURCE}): psat {100*np.nanmean(np.abs(ep)):.3f} %  "
          f"rho {100*np.nanmean(np.abs(er)):.3f} %  failures {int(np.isnan(ep).sum())}")
    n = len(T_GRID)
    hist = []

    fix_eps = "--fix-eps" in argv          # eps/k held at the SRK 2003.25 K

    def full(th):
        th = np.asarray(th, float)
        return np.insert(th, 3, 2.00325) if fix_eps else th

    def resid(th):
        set_params(pkg, **_theta_to_params(full(th)))
        ep, er = evaluate(pkg, data)
        r = np.concatenate([ep, er])
        r = np.where(np.isfinite(r), np.abs(r), 1.0)
        hist.append((100 * np.mean(r[:n]), 100 * np.mean(r[n:])))
        return np.sqrt(np.maximum(r, 1e-12) / n)

    lb = [1.2, 0.5, 0.2, 1.0, 0.5]
    ub = [2.0, 2.5, 1.5, 3.5, 30.0]
    best = None
    for start in (th0, np.array([1.45, 1.0, 0.67, 2.0, 6.9]),
                  np.array([1.60, 1.05, 0.60, 1.9, 4.0])):
        st, l_, u_ = start, lb, ub
        if fix_eps:
            st, l_, u_ = (np.delete(np.asarray(v, float), 3) for v in (start, lb, ub))
        s = least_squares(resid, np.clip(st, l_, u_), bounds=(l_, u_),
                          x_scale="jac", diff_step=1e-6, max_nfev=400)
        c = float(np.sum(s.fun ** 2))
        print(f"  start {np.round(start, 4)} -> cost {c:.6f}  x {s.x}")
        if best is None or c < best[0]:
            best = (c, full(s.x))
    th = best[1]
    set_params(pkg, **_theta_to_params(th))
    ep, er = evaluate(pkg, data)
    res = dict(_theta_to_params(th))
    res.update(a0_over_Rb_K=th[1] * 1000,
               psat_AAD_pct=100 * float(np.mean(np.abs(ep))),
               rho_AAD_pct=100 * float(np.mean(np.abs(er))),
               psat_max_pct=100 * float(np.max(np.abs(ep))),
               rho_max_pct=100 * float(np.max(np.abs(er))),
               T_grid=[float(T_GRID[0]), float(T_GRID[-1]), 10.0],
               data="CoolProp 8.0.0 'Water' (IAPWS-95) saturation",
               objective="AAD per block (psat, rho_liq), equal weights",
               srk_reference=srk,
               per_T=[dict(T=float(T), psat_dev=float(a), rho_dev=float(b))
                      for T, a, b in zip(T_GRID, ep, er)])
    print(json.dumps({k: v for k, v in res.items() if k != "per_T"}, indent=1))
    if "--write" in argv:
        out = OUT.with_name("pr_water_epsSRK.json") if fix_eps else OUT
        res["eps_fixed"] = bool(fix_eps)
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        print("wrote", out)


if __name__ == "__main__":
    main()
