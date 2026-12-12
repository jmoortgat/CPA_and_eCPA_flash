"""libecpa_pr (Fortran) vs the live Python PR fork.

Regenerates pr.par from the live Python state first, so the comparison is
always against the current Python (the stale-golden trap of
memory/ecpa-fortran-backend is avoided by construction: no stored
reference).

Gates (same ladder as ms-eCPA fortran/tools/test_fortran_colligative.py):
  lnphi_aq / lnphi_gas / Z           1e-10 relative
  stability_flash x_aq, y_gas, K     1e-10 relative (phases must agree)
  a_res (colligative A^r/RT)         1e-12 relative
  phi_osm                            1e-4 absolute (reference algorithm
                                     is a central difference, see there)

    python -m ms_ecpa_plus.pr.fortran.compare_pr
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

from ms_ecpa_plus import pr

HERE = Path(__file__).resolve().parent


def engine():
    import ms_ecpa
    tools = Path(ms_ecpa.__file__).resolve().parents[1] / "fortran" / "tools"
    sys.path.insert(0, str(tools))
    from ecpa_ctypes import Engine
    from .gen_par_pr import main as gen
    par = HERE / "params" / "pr.par"
    gen([str(par)])
    so = HERE / "build" / ("libecpa_pr.dylib" if sys.platform == "darwin"
                           else "libecpa_pr.so")
    return Engine(libpath=str(so), parfile=str(par))


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 0)
    if not m.any():
        return 0.0
    return float(np.max(np.abs(a[m] - b[m]) / np.abs(b[m])))


def run():
    pkg = pr.load()
    eng = engine()
    L = pkg.lnphi
    out = {"lnphi_aq": 0.0, "lnphi_gas": 0.0, "flash": 0.0,
           "a_res": 0.0, "phi_osm_abs": 0.0, "phase_mismatch": 0, "n_flash": 0}
    mi0 = np.zeros(6)
    for T in (283.15, 323.15, 373.15, 423.15, 473.15):
        for Pb in (5.0, 50.0, 200.0, 600.0):
            Pa = Pb * 1e5
            for mi in (mi0, np.array([2.0, 2.0, 0, 0, 0, 0])):
                x = np.array([0.975, 0.005, 0.02])
                lp_py = L.lnphi_aq(x, mi, T, Pa)
                lp_f, _, _ = eng.lnphi_aq(x, mi, T, Pa)
                out["lnphi_aq"] = max(out["lnphi_aq"], rel(lp_f, lp_py))
            y = np.array([0.02, 0.2, 0.78])
            lg_py = L.lnphi_gas(y, T, Pa)
            lg_f, _ = eng.lnphi_gas(y, T, Pa)
            out["lnphi_gas"] = max(out["lnphi_gas"], rel(lg_f, lg_py))
            for z in ((0.9, 0.0, 0.1), (0.7, 0.1, 0.2), (0.95, 0.05, 0.0)):
                for mi in (mi0, np.array([1.0, 1.0, 0, 0, 0, 0])):
                    rp = pkg.stability.stability_flash(T, Pb, np.array(z), mi,
                                                       salinity_convention="as-aqueous")
                    rf = eng.stability_flash(T, Pb, np.array(z), mi,
                                             salinity_convention="as-aqueous")
                    out["n_flash"] += 1
                    if int(rf.get("phases", 0)) != rp.phases:
                        out["phase_mismatch"] += 1
                        continue
                    if rp.phases == 2 and rp.flash_result is not None and rf.get("has_flash"):
                        f = rf["flash"]
                        fr = rp.flash_result
                        v_py = np.concatenate([fr.x_aq, fr.y_gas])
                        v_f = np.concatenate([f["x_aq"], f["y_gas"]])
                        out["flash"] = max(out["flash"], rel(v_f, v_py))
    tmb = importlib.import_module("ms_ecpa_pr.total_mole_basis")
    tmb.reload_parameters()
    for salt, m in (("NaCl", 1.0), ("NaCl", 4.0), ("CaCl2", 2.0)):
        for T in (298.15, 373.15):
            n = tmb.n_vec(salt, m)
            V = float(np.sum(n)) * 18.5e-6
            a_py = tmb.A_r(n, V, T)
            a_f = eng.a_res(n, V, T)
            out["a_res"] = max(out["a_res"], rel(a_f, a_py))
            ph_py = tmb.phi_osm_total(salt, m, T)
            ph_f = eng.phi_osm(salt, m, T)
            out["phi_osm_abs"] = max(out["phi_osm_abs"], abs(ph_f - ph_py))
    return out


def main():
    out = run()
    for k, v in out.items():
        print(f"{k:16s} {v:.3e}" if isinstance(v, float) else f"{k:16s} {v}")
    ok = (out["lnphi_aq"] < 1e-10 and out["lnphi_gas"] < 1e-10 and out["flash"] < 1e-10
          and out["phase_mismatch"] == 0 and out["a_res"] < 1e-12
          and out["phi_osm_abs"] < 1e-4)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
