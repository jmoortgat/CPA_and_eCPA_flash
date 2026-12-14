#!/usr/bin/env python3
"""Thermodynamic consistency checks of ms-eCPA+ at the final parameter set
(Paper IV SI, verification protocol).

1. Two routes: osmotic coefficient from the Fortran kernel (analytic
   fugacity coefficients) against the Python total-mole route (central
   differences of the total residual Helmholtz energy A^r).
2. Euler homogeneity of A^r(T, V, n): A^r(lambda V, lambda n) = lambda A^r.
3. Gibbs-Duhem at fixed T and P: sum_k n_k d ln f_k = 0 for a change of
   the salt amount (all species, ions included, from A^r by differences).
4. Dilute limit: phi_osm(0.001 mol/kg) against the Debye-Hueckel limit.
5. Salt-free reduction: ms-eCPA+ and ms-eCPA give the same water
   fugacity for pure water.

usage: checks.py [OUT.json]   (default: results_cache/checks.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import paths                                          # noqa: E402  (sys.path, ECPA_GBB)
import refit_iv as R                                  # noqa: E402
from ms_ecpa_plus import colligative as C             # noqa: E402

FINAL = paths.FINAL_X                                 # the published ms-eCPA+ parameters
BIN = paths.FINAL_BIN
SALTS = ("NaCl", "KCl", "CaCl2", "MgCl2", "Na2SO4")


def lnf_all(t, n, T, P):
    """ln f_k of every species at (T, P, n) from A^r by central differences."""
    V = C.solve_V(n, T, P)
    out = np.zeros(len(n))
    for k in range(len(n)):
        if n[k] <= 0:
            out[k] = np.nan
            continue
        h = max(n[k] * 1e-6, 1e-12)
        a, b = n.copy(), n.copy()
        a[k] += h
        b[k] -= h
        dA = (t.A_r(a, V, T, "total") - t.A_r(b, V, T, "total")) / (2 * h)
        out[k] = np.log(n[k] * R.P.R * T / V) + dA
    return out, V


def main():
    out = {}
    R.VARIANT = "final"
    R.NO_VANTHOFF = True          # ms-eCPA+ round 5: Delta_wj = s/rho_w,sat(T)
    x = R.load_x(str(FINAL))
    R.bind(x, R.load_bin(str(BIN)))
    eng = R._engine()
    t = C.tmb()
    # 1. two routes
    rows = []
    for salt in SALTS:
        for T in (298.15, 373.15):
            for m in (0.1, 1.0, 2.0):
                pf = eng.phi_osm(salt, m, T, 1.01325e5)
                pp = C.phi_curve(salt, np.array([m]), T, 1.01325e5, warm=False)[0]
                rows.append(dict(salt=salt, T=T, m=m, fortran=pf, python=pp,
                                 diff=abs(pf - pp)))
    out["routes"] = {"rows": rows, "max_abs_diff": max(r["diff"] for r in rows)}
    # 2. Euler homogeneity
    eu = []
    for salt in SALTS:
        n = t.n_vec(salt, 2.0)
        T = 323.15
        V = C.solve_V(n, T, 1e5)
        a1 = t.A_r(n, V, T, "total")
        a2 = t.A_r(2.5 * n, 2.5 * V, T, "total")
        eu.append(abs(a2 / (2.5 * a1) - 1))
    out["euler_max_rel"] = max(eu)
    # 3. Gibbs-Duhem at fixed T, P
    gd = []
    for salt in SALTS:
        for T in (298.15, 373.15):
            n0 = t.n_vec(salt, 1.0)
            d = t.n_vec(salt, 1.0) - t.n_vec(salt, 0.0)
            d[0] = 0.0
            eps = float(__import__("os").environ.get("GD_EPS", "1e-2"))
            fa, _ = lnf_all(t, n0 + eps * d, T, 1e5)
            fb, _ = lnf_all(t, n0 - eps * d, T, 1e5)
            dl = (fa - fb)
            ok = n0 > 0
            s = np.sum(n0[ok] * dl[ok])
            scale = np.sum(np.abs(n0[ok] * dl[ok]))
            gd.append(dict(salt=salt, T=T, rel=abs(s) / scale))
    out["gibbs_duhem"] = {"rows": gd, "max_rel": max(r["rel"] for r in gd)}
    # 4. dilute limit
    dil = {s: eng.phi_osm(s, 0.001, 298.15, 1e5) for s in SALTS}
    dh = {"NaCl": 0.988, "KCl": 0.988, "CaCl2": 0.962, "MgCl2": 0.962,
          "Na2SO4": 0.961}
    out["dilute"] = {s: {"phi": dil[s], "dh": dh[s], "dev": dil[s] - dh[s]}
                     for s in SALTS}
    out["dilute_max_abs_dev"] = max(abs(v["dev"]) for v in out["dilute"].values())
    # 5. salt-free reduction
    n = t.n_vec("NaCl", 0.0)
    lp = C.ln_f_w(n, 323.15, 1e7)[0]
    R.VARIANT = "msecpa"
    R.NO_VANTHOFF = False
    R._BOUND = None
    R.bind(x)
    lm = C.ln_f_w(n, 323.15, 1e7)[0]
    out["saltfree_lnfw_diff"] = abs(lp - lm)
    (Path(sys.argv[1]) if len(sys.argv) > 1 else paths.CACHE / "checks.json").write_text(
        json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("routes", "gibbs_duhem", "dilute")}, indent=1))
    print("routes max", out["routes"]["max_abs_diff"],
          "GD max", out["gibbs_duhem"]["max_rel"])
    print(out["dilute"])


if __name__ == "__main__":
    main()
