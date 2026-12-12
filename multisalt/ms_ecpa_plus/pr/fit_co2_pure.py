"""PR pure-CO2 parameters (a0, b, c1) fitted to CoolProp (Span-Wagner) saturation.

CO2 carries no self-association in either scheme (four-site: 2A+2D cross only;
one-site: one acceptor site), so pure CO2 is the plain cubic
    a(T) = a0 (1 + c1 (1 - sqrt(T/Tc3)))^2,
the same alpha form as the kernel. Objective = AAD per block (psat, rho_liq),
equal weights, 217-303 K, as fit_water.py does for water. Also scores the
SRK production CO2 values and the PR critical-property values on the same
points. Writes params/pr_co2.json, read by core/parameters.py when
$PR_CO2 names it.

    python -m ms_ecpa_plus.pr.fit_co2_pure
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares

R = 8.314462618
TC, PC = 304.4, 7.38e6
TS = np.linspace(217.0, 303.0, 44)


def coolprop():
    import CoolProp.CoolProp as CP
    ps = np.array([CP.PropsSI("P", "T", T, "Q", 0, "CO2") for T in TS])
    rl = np.array([CP.PropsSI("Dmolar", "T", T, "Q", 0, "CO2") for T in TS])
    return ps, rl


def zroots(A, B, d1, d2):
    # Z^3 + c2 Z^2 + c1 Z + c0 for P = RT/(v-b) - a/((v+d1 b)(v+d2 b))
    s, p = d1 + d2, d1 * d2
    c2 = (s - 1) * B - 1
    c1 = A + p * B * B - s * B * (B + 1)
    c0 = -(A * B + p * B * B * (B + 1))
    r = np.roots([1, c2, c1, c0])
    r = np.real(r[np.abs(np.imag(r)) < 1e-10])
    return np.sort(r[r > B])


def lnphi(Z, A, B, d1, d2):
    return Z - 1 - np.log(Z - B) - A / (B * (d1 - d2)) * np.log((Z + d1 * B) / (Z + d2 * B))


def sat(a0, b, c1, T, d1, d2, p0):
    a = a0 * (1 + c1 * (1 - np.sqrt(T / TC))) ** 2

    def f(lnP):
        P = np.exp(lnP)
        A, B = a * P / (R * T) ** 2, b * P / (R * T)
        z = zroots(A, B, d1, d2)
        if len(z) < 2:
            raise ValueError
        return lnphi(z[0], A, B, d1, d2) - lnphi(z[-1], A, B, d1, d2)

    lp = np.log(p0)
    for w in (0.05, 0.15, 0.4):
        try:
            P = np.exp(brentq(f, lp - w, lp + w, xtol=1e-12))
            A, B = a * P / (R * T) ** 2, b * P / (R * T)
            return P, P / (zroots(A, B, d1, d2)[0] * R * T)
        except Exception:
            continue
    return np.nan, np.nan


def score(v, d1, d2, ps, rl):
    out = np.array([sat(*v, T, d1, d2, p) for T, p in zip(TS, ps)])
    ep = np.abs(out[:, 0] / ps - 1)
    er = np.abs(out[:, 1] / rl - 1)
    return ep, er


def main():
    ps, rl = coolprop()
    s2 = np.sqrt(2.0)
    d1, d2 = 1 + s2, 1 - s2
    w3 = 0.22394
    m = 0.37464 + 1.54226 * w3 - 0.26992 * w3 ** 2
    crit = np.array([0.45723553 * R ** 2 * TC ** 2 / PC, 0.07779607 * R * TC / PC, m])
    srk = np.array([1551.2 * R * 27.2e-6, 27.2e-6, 0.7602])
    res = {}
    for name, v, dd in (("srk_production", srk, (1.0, 0.0)), ("pr_critical", crit, (d1, d2))):
        ep, er = score(v, *dd, ps, rl)
        res[name] = dict(a03=v[0], b3=v[1], c13=v[2], psat_AAD_pct=100 * np.nanmean(ep),
                         rho_AAD_pct=100 * np.nanmean(er), nfail=int(np.isnan(ep).sum()))

    def resid(u):
        v = crit * u
        ep, er = score(v, d1, d2, ps, rl)
        ep = np.where(np.isfinite(ep), ep, 1.0)
        er = np.where(np.isfinite(er), er, 1.0)
        return np.sqrt(np.r_[ep / len(ep), er / len(er)] + 1e-16)

    r = least_squares(resid, np.ones(3), diff_step=1e-6, xtol=1e-12, ftol=1e-12)
    v = crit * r.x
    ep, er = score(v, d1, d2, ps, rl)
    res["pr_fitted"] = dict(a03=v[0], b3=v[1], c13=v[2], psat_AAD_pct=100 * np.nanmean(ep),
                            rho_AAD_pct=100 * np.nanmean(er), nfail=int(np.isnan(ep).sum()),
                            status=int(r.status), nfev=int(r.nfev))
    res["data"] = "CoolProp 'CO2' (Span-Wagner) saturation, 217-303 K, 44 points"
    res["objective"] = "AAD per block (psat, rho_liq), equal weights"
    out = Path(__file__).resolve().parent / "params" / "pr_co2.json"
    out.write_text(json.dumps(dict(a03=v[0], b3=v[1], c13=v[2], report=res), indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
