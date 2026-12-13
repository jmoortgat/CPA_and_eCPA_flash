"""ms-eCPA+-PR gate: libecpa_plus_pr (Fortran) vs the live Python PR fork
with the hydration layer ON, at a real ms-eCPA+ parameter state.

The parameter state is bound exactly as the refit binds it
(ms_ecpa_plus/refit/refit_iv.bind in --cubic pr mode: 56-vector into
ms_ecpa.parameters, copied into the PR fork, Fortran parameters collected
from the fork), so this also tests the refit's binding path.

Gates (as compare_pr.py, now with ions AND hydration switches on):
  lnphi_aq / lnphi_gas            1e-10 relative
  stability_flash x_aq, y_gas     1e-10 relative, phases must agree
  a_res (total-mole A^r/RT)       1e-12 relative
  phi_osm                         1e-4 absolute (Python reference is a
                                  central difference)
Also reports: hydration on vs off actually changes lnphi_aq (the layer is
live in both codes) and does not change salt-free states.

    python -m ms_ecpa_plus.pr.verify_plus_pr [X.json] [--water pr_water.json]
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[2]
R5 = (CODE.parents[0] / "code" / "results" / "paperIV_refit_2026_09"
      / "round5_Ehyd0/allst_a/joint/stage2/stage2_full.json")


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 0)
    if not m.any():
        return 0.0
    return float(np.max(np.abs(a[m] - b[m]) / np.abs(b[m])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("x", nargs="?", default=str(R5))
    ap.add_argument("--water", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bin", default=None,
                    help="binary JSON (refit_iv --bin), e.g. with a CO2X scheme")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(CODE / "ms_ecpa_plus" / "refit"))
    import refit_iv as R
    R.set_cubic("pr", a.water)
    R.NO_VANTHOFF = True
    x = R.load_x(a.x)
    R.bind(x, R.load_bin(a.bin))
    eng = R._engine()
    from ms_ecpa_plus import pr, parameters as HP
    pkg = pr.load()
    L = pkg.lnphi
    assert pkg.extensions.get() is pr.PLUS_EXTENSION and HP.any_on()
    out = {"lnphi_aq": 0.0, "lnphi_gas": 0.0, "flash": 0.0, "a_res": 0.0,
           "phi_osm_abs": 0.0, "phase_mismatch": 0, "n_flash": 0,
           "hyd_effect_min": np.inf, "saltfree_on_off": 0.0}
    brines = [np.array([2.0, 2.0, 0, 0, 0, 0]), np.array([0, 4.0, 0, 2.0, 0, 0]),
              np.array([1.0, 3.0, 0.5, 0, 0.5, 0.0]),
              np.array([2.0, 0, 0, 0, 0, 1.0])]
    for T in (283.15, 323.15, 373.15, 423.15, 473.15):
        for Pb in (5.0, 50.0, 200.0, 600.0):
            Pa = Pb * 1e5
            for mi in brines:
                xq = np.array([0.975, 0.005, 0.02])
                lp_py = L.lnphi_aq(xq, mi, T, Pa)
                lp_f, _, _ = eng.lnphi_aq(xq, mi, T, Pa)
                out["lnphi_aq"] = max(out["lnphi_aq"], rel(lp_f, lp_py))
                HP.HYDRATION_HELMHOLTZ, keep = False, HP.HYDRATION_HELMHOLTZ
                HP.HYDRATION_EPSR, keep2 = False, HP.HYDRATION_EPSR
                lp_off = L.lnphi_aq(xq, mi, T, Pa)
                HP.HYDRATION_HELMHOLTZ, HP.HYDRATION_EPSR = keep, keep2
                out["hyd_effect_min"] = min(out["hyd_effect_min"],
                                            float(np.max(np.abs(np.asarray(lp_py[0]) - np.asarray(lp_off[0])))))
            xq = np.array([0.975, 0.005, 0.02])
            on = L.lnphi_aq(xq, np.zeros(6), T, Pa)
            HP.HYDRATION_HELMHOLTZ, keep = False, HP.HYDRATION_HELMHOLTZ
            HP.HYDRATION_EPSR, keep2 = False, HP.HYDRATION_EPSR
            HP.EPSR_PENELOUX_DIPOLE, keep3 = False, HP.EPSR_PENELOUX_DIPOLE
            off = L.lnphi_aq(xq, np.zeros(6), T, Pa)
            HP.HYDRATION_HELMHOLTZ, HP.HYDRATION_EPSR, HP.EPSR_PENELOUX_DIPOLE = keep, keep2, keep3
            out["saltfree_on_off"] = max(out["saltfree_on_off"],
                                         float(np.max(np.abs(np.asarray(on[0]) - np.asarray(off[0])))))
            y = np.array([0.02, 0.2, 0.78])
            lg_py = L.lnphi_gas(y, T, Pa)
            lg_f, _ = eng.lnphi_gas(y, T, Pa)
            out["lnphi_gas"] = max(out["lnphi_gas"], rel(lg_f, lg_py))
            for z in ((0.9, 0.0, 0.1), (0.7, 0.1, 0.2), (0.95, 0.05, 0.0)):
                for mi in brines[:3]:
                    rp = pkg.stability.stability_flash(T, Pb, np.array(z), mi,
                                                       salinity_convention="as-aqueous")
                    rf = eng.stability_flash(T, Pb, np.array(z), mi,
                                             salinity_convention="as-aqueous")
                    out["n_flash"] += 1
                    if int(rf.get("phases", 0)) != rp.phases:
                        out["phase_mismatch"] += 1
                        continue
                    if rp.phases == 2 and rp.flash_result is not None and rf.get("has_flash"):
                        f, fr = rf["flash"], rp.flash_result
                        out["flash"] = max(out["flash"], rel(
                            np.concatenate([f["x_aq"], f["y_gas"]]),
                            np.concatenate([fr.x_aq, fr.y_gas])))
    tmb = importlib.import_module("ms_ecpa_pr.total_mole_basis")
    for salt, m in (("NaCl", 1.0), ("NaCl", 4.0), ("CaCl2", 2.0), ("Na2SO4", 1.0),
                    ("MgCl2", 2.0), ("KCl", 3.0)):
        for T in (298.15, 373.15):
            n = tmb.n_vec(salt, m)
            V = float(np.sum(n)) * 18.5e-6
            out["a_res"] = max(out["a_res"], rel(eng.a_res(n, V, T), tmb.A_r(n, V, T)))
            ph_py = tmb.phi_osm_total(salt, m, T)
            ph_f = eng.phi_osm(salt, m, T)
            out["phi_osm_abs"] = max(out["phi_osm_abs"], abs(ph_f - ph_py))
    ok = (out["lnphi_aq"] < 1e-10 and out["lnphi_gas"] < 1e-10 and out["flash"] < 1e-10
          and out["phase_mismatch"] == 0 and out["a_res"] < 1e-12
          and out["phi_osm_abs"] < 1e-4 and out["hyd_effect_min"] > 1e-8
          and out["saltfree_on_off"] == 0.0)
    out["x_file"] = a.x
    out["bin_file"] = a.bin
    out["CO2X_MODE"] = int(HP.CO2X_MODE)
    out["water"] = pkg.parameters.WATER_SOURCE
    out["PASS"] = bool(ok)
    for k, v in out.items():
        print(f"{k:16s} {v}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
