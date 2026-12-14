#!/usr/bin/env python3
"""Curve data for the Paper IV figures, computed on the ms-eCPA+ layer.

Every curve is computed with the same routes as the refit
(paperIV_refit/refit_iv.py): osmotic coefficient and vapor-pressure ratio on
the Fortran backend, permittivity on the Python total-mole route, enthalpy of
CO2 dissolution with validation_iv.dh_sol. Parameter sets are named in
MODELS as (variant, vector file); 'msecpa' is ms-eCPA (all hydration
switches off, published parameters).

usage: figdata.py [OUT.json [model ...]]   (default: results_cache/figdata.json)   (default: every model whose file exists)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import paths                                          # noqa: E402  (sys.path, ECPA_GBB)
import refit_iv as R                                  # noqa: E402
import validation_iv as V                             # noqa: E402
from ms_ecpa_plus import colligative as C             # noqa: E402

FINAL = paths.FINAL_X                                 # the published ms-eCPA+ parameters
BIN = paths.FINAL_BIN
VAR = paths.RES / "variants"
def best(pattern):
    """Lowest-objective stage-1 result among the starts matching pattern."""
    import glob
    c = [f for f in glob.glob(str(pattern)) if "progress" not in f]
    if not c:
        return Path("/nonexistent")
    return Path(min(c, key=lambda f: json.loads(Path(f).read_text())
                    ["objective"]["stage1_sum_aad"]))


MODELS = {
    "final": ("final", FINAL),
    "msecpa": ("msecpa", "msecpa"),
    "baseline": ("baseline", best(VAR / "variants/stage1_baseline_*_only_phi298_phi373_rho_fit.json")),
    "C_s1": ("C", best(VAR / "variants/stage1_C_*_only_phi298_phi373_rho_fit.json")),
    "Cs": ("Cs", best(VAR / "variants/stage1_Cs_*_only_phi298_phi373_rho_fit.json")),
}

PHI_MAX = {"NaCl": 6.0, "KCl": 4.8, "CaCl2": 2.5, "MgCl2": 4.5, "Na2SO4": 2.2}
PSAT_T = np.r_[303.15:523.16:10.0]
PSAT_M = (0.0, 1.0, 3.0, 6.0)
KOS_T = (323.1, 373.1)
KOS_M = (0.0, 1.0, 3.0)
KOS_P = np.r_[20.0:201.0:10.0]         # bar


def use(name):
    variant, xf = MODELS[name]
    R.VARIANT = variant
    # ms-eCPA+ (round 5): van 't Hoff law off, Delta_wj = s / rho_w,sat(T)
    R.NO_VANTHOFF = (name == "final")
    R._BOUND = None
    x = R.load_x(str(xf))
    R.bind(x, R.load_bin(str(BIN)) if name == "final" else None)
    return R._engine()


def curves(name):
    eng = use(name)
    out = {"phi": {}, "eps": {}, "psat": {}, "koschel": {}}
    for salt, mmax in PHI_MAX.items():
        m = np.linspace(0.05, mmax, 45)
        out["phi"][salt] = {"m": m.tolist(), "phi": [
            _safe(lambda: eng.phi_osm(salt, float(v), 298.15, 1e5)) for v in m]}
    m = np.linspace(0.05, 2.2, 30)
    out["phi"]["Na2SO4_373"] = {"m": m.tolist(), "phi": [
        _safe(lambda: eng.phi_osm("Na2SO4", float(v), 373.15, 1.01325e5))
        for v in m]}
    m = np.linspace(0.0, 5.5, 23)
    out["eps"] = {"m": m.tolist(), "eps": [
        _safe(lambda: C.eps_r("NaCl", float(v), 298.15, 1e5)) for v in m]}
    for mv in PSAT_M:
        out["psat"][str(mv)] = [
            _safe(lambda: eng.psat_brine(float(T), mv, R._psat_aux(float(T))))
            for T in PSAT_T]
    out["psat"]["T"] = PSAT_T.tolist()
    for T in KOS_T:
        for mv in KOS_M:
            mi = np.array([mv, mv, 0, 0, 0, 0], float)
            out["koschel"][f"{T}_{mv}"] = [
                _safe(lambda: V.dh_sol(eng, T, float(p), mi)) for p in KOS_P]
    out["koschel"]["P_bar"] = KOS_P.tolist()
    return out


def _safe(f):
    try:
        v = float(f())
        return v if np.isfinite(v) else None
    except Exception:
        return None


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.CACHE / "figdata.json"
    names = sys.argv[2:] or [k for k, (_, f) in MODELS.items()
                             if f == "msecpa" or Path(f).exists()]
    res = json.loads(out.read_text()) if out.exists() else {}
    for n in names:
        print("model", n, MODELS[n], flush=True)
        res[n] = curves(n)
        f = MODELS[n][1]          # relative to multisalt/ (no local paths in the cache)
        res[n]["source"] = f if f == "msecpa" else str(Path(f).resolve().relative_to(paths.MULTISALT))
        out.write_text(json.dumps(res))
    print("wrote", out, list(res))


if __name__ == "__main__":
    main()
