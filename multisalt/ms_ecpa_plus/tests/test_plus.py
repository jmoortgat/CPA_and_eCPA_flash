"""ms-eCPA+ acceptance tests.

    python -m pytest -q ms_ecpa_plus/tests      (from multisalt/)

1. Switches off, the layer is ms-eCPA exactly (in-process: extension
   registered vs unregistered, bitwise).
2. Paper IV kernel route == the pre-split inline hydration of ms-eCPA
   v-baseline-pre-hooks (stored probe values; subset).
3. Paper IV colligative route == the fitting harness (stored values).
   Tests 2 and 3 were bitwise with the rounded constants of Papers I-IV
   (R 8.314, N_A 6.02e23, ...). Since ms-eCPA 1.2.0 uses the exact SI
   constants, the stored values are matched within LEGACY_TOL instead:
   ln phi to 5.1e-4 (median 1.6e-4) and phi to 1.2e-3 on these states,
   for the test parameter state (not a fitted set).
4. Fortran layer vs the golden vectors of the LIVE Python layer
   (golden/golden_plus_*.json, written by tests/pyprobe_f.py).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.append(str(PKG.parent))

import ms_ecpa_plus                                    # noqa: E402
from ms_ecpa import extensions as ext                  # noqa: E402
from ms_ecpa.lnphi import lnphi_aq, lnphi_gas          # noqa: E402
from ms_ecpa.stability import stability_flash          # noqa: E402
import ms_ecpa.parameters as P                         # noqa: E402

RES = PKG / "tests" / "data"
GOLD = PKG / "golden"
SALTS = {"none": [0] * 6, "NaCl1": [1, 1, 0, 0, 0, 0], "NaCl4": [4, 4, 0, 0, 0, 0],
         "NaCl6": [6, 6, 0, 0, 0, 0], "KCl3": [0, 3, 3, 0, 0, 0],
         "CaCl2_3": [0, 6, 0, 3, 0, 0], "MgCl2_2": [0, 4, 0, 0, 2, 0],
         "Na2SO4_1.5": [3, 0, 0, 0, 0, 1.5],
         "mixed": [2, 3, 0.5, 0.25, 0.25, 0.5]}


@pytest.fixture(autouse=True)
def _pristine():
    ms_ecpa_plus.restore()
    yield
    ms_ecpa_plus.restore()


def _states(n=None):
    rows = json.loads((RES / "baseline_inline_hydration.json").read_text())["lnphi_aq"]
    return rows[:n] if n else rows


def _lnphi(r):
    mi = np.array(SALTS[r["salt"]], float)
    xg = r["xg"]
    x = ((1 - sum(xg)) / (1 + P.Mw * mi.sum()), xg[0], xg[1])
    return [repr(float(v)) for v in lnphi_aq(x, mi, r["T"], r["P"] * 1e5)]


def test_off_is_ms_ecpa_bitwise():
    rows = _states(120)
    with_ext = [_lnphi(r) for r in rows]
    fl_ext = stability_flash(373.15, 100.0, np.array([0.9, 0.05, 0.05]),
                             np.array(SALTS["mixed"], float)).flash_result
    ext.unregister()
    try:
        without = [_lnphi(r) for r in rows]
        fl = stability_flash(373.15, 100.0, np.array([0.9, 0.05, 0.05]),
                             np.array(SALTS["mixed"], float)).flash_result
    finally:
        ext.register(ms_ecpa_plus.EXTENSION)
    assert with_ext == without
    assert list(fl_ext.x_aq) == list(fl.x_aq) and fl_ext.eps_r == fl.eps_r


LEGACY_TOL = 2e-3     # exact vs rounded constants; see the module docstring


def _close(got, ref, tol=LEGACY_TOL):
    g, r = np.asarray(got, float), np.asarray(ref, float)
    return bool(np.all(np.abs(g - r) <= tol * np.maximum(np.abs(r), 1.0)))


def test_hydration_kernel_matches_inline_baseline():
    ms_ecpa_plus.load_test_state()
    rows = [r for r in _states() if isinstance(r["r"], list)][::5]
    for r in rows:
        assert _close(_lnphi(r), r["r"]), r


def test_hydration_colligative_matches_harness():
    from ms_ecpa_plus import colligative as C
    C.tmb()
    ms_ecpa_plus.load_test_state()
    ref = json.loads((RES / "colligative_hydration.json").read_text())
    got = C.phi_curve("CaCl2", [0.1, 0.5, 1, 2, 3, 4])
    assert _close(got, ref["phi298_CaCl2"]), got
    got = C.phi_curve("Na2SO4", [0.1, 0.5, 1.0, 1.5], 373.15, 1.5e5)
    assert _close(got, ref["phi373_Na2SO4"]), got


# ---------------------------------------------------------------- Fortran
TOL = dict(lnphi_aq=1e-12, lnphi_gas=1e-12, flash=1e-12, rho=1e-11, psat=1e-12)
TOL_PHI_ABS, TOL_LNF_ABS, TOL_V = 2e-5, 1e-6, 1e-8


def _leaves(x, p=""):
    if isinstance(x, dict):
        for k in x:
            yield from _leaves(x[k], f"{p}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{p}[{i}]")
    else:
        yield p, x


@pytest.mark.parametrize("tag,par", [("hydration", "plus"), ("off", "core")])
def test_fortran_vs_live_python_golden(tag, par, tmp_path):
    from ms_ecpa_plus import fortran as F
    if not F.LIB.exists():
        pytest.skip("libecpa_plus not built (bash ms_ecpa_plus/fortran/build.sh)")
    import subprocess
    tools = Path(sys.modules["ms_ecpa"].__file__).resolve().parents[1] / "fortran" / "tools"
    parfile = (F.HERE / "params" / "hydration_test.par" if par == "plus"
               else tools.parent / "params" / "paperII_III.par")
    out = tmp_path / "f.json"
    subprocess.run([sys.executable, str(PKG / "tests" / "fprobe.py"), str(tools),
                    str(F.LIB), str(parfile), str(out), "--plus"], check=True,
                   capture_output=True)
    got = json.loads(out.read_text())
    ref = json.loads((GOLD / f"golden_plus_{tag}.json").read_text())
    for blk, tol in TOL.items():
        for a, b in zip(ref[blk], got[blk]):
            la, lb = dict(_leaves(a["r"])), dict(_leaves(b["r"]))
            lb.pop(".route", None)
            assert la.keys() == lb.keys(), (blk, a)
            for k in la:
                x, y = la[k], lb[k]
                if isinstance(x, (bool, int)) or x in (None,):
                    assert x == y, (blk, a, k)
                    continue
                fx, fy = float(x), float(y)
                if math.isnan(fx) or math.isnan(fy):
                    assert math.isnan(fx) and math.isnan(fy), (blk, a, k)
                    continue
                assert abs(fx - fy) <= tol * max(1.0, abs(fx)), (blk, a, k, x, y)
    for a, b in zip(ref["colligative"], got["colligative"]):
        ra, rb = a["r"], b["r"]
        assert abs(float(ra["phi"]) - float(rb["phi"])) < TOL_PHI_ABS, a
        assert abs(float(ra["lnf"]) - float(rb["lnf"])) < TOL_LNF_ABS, a
        assert abs(float(ra["V"]) - float(rb["V"])) <= TOL_V * float(ra["V"]), a
