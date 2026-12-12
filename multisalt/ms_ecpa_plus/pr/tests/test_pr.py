"""Tests for the PR fork (ms_ecpa_plus.pr)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]

_SRK_PROBE = r"""
import json, sys, numpy as np
import ms_ecpa_plus
if sys.argv[1] == "with_pr":
    from ms_ecpa_plus import pr
    pkg = pr.load()
    pkg.stability.stability_flash(323.15, 100.0, np.array([0.9, 0, 0.1]),
                                  np.zeros(6), salinity_convention="as-aqueous")
import ms_ecpa
out = []
for T in (298.15, 348.15, 423.15):
    for Pb in (10.0, 100.0, 400.0):
        for m in (0.0, 2.0):
            for on in (False, True):
                if on:
                    ms_ecpa_plus.load_test_state()
                    ms_ecpa_plus.enable()
                mi = np.array([m, m, 0, 0, 0, 0.0])
                r = ms_ecpa.stability_flash(T, Pb, np.array([0.85, 0.05, 0.10]), mi,
                                            salinity_convention="as-aqueous")
                fr = r.flash_result
                vals = [r.phases, r.tpd_min]
                if fr is not None:
                    vals += list(fr.x_aq) + list(fr.y_gas) + [fr.Z_aq, fr.Z_gas, fr.eps_r]
                out.append([repr(float(v)) for v in vals])
                if on:
                    ms_ecpa_plus.restore()
print(json.dumps(out))
"""


def _run(mode):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-c", _SRK_PROBE, mode], cwd=ROOT,
                       env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_srk_bitwise_unaffected_by_pr_fork():
    assert _run("srk_only") == _run("with_pr")


def test_generated_kernel_up_to_date():
    from ms_ecpa_plus.pr import make_lnphi_pr
    assert make_lnphi_pr.main(["--check"]) == 0


def test_kernel_vs_helmholtz():
    import ms_ecpa
    from ms_ecpa_plus.pr import load, verify_pr as V
    pkg = load()
    s2 = 2 ** 0.5
    for mod, d1, d2 in ((ms_ecpa, 1.0, 0.0), (pkg, 1 + s2, 1 - s2)):
        for r in V.check_kernel_vs_helmholtz(mod, "", d1, d2):
            assert r[6] < 1e-9 and r[7] < 1e-9 and r[8] < 1e-12, r


@pytest.mark.skipif(not os.environ.get("BENCH_CODE"),
                    reason="needs the benchmark repository (BENCH_CODE=<its code/ folder>)")
def test_kernel_vs_epr_cpa():
    from ms_ecpa_plus.pr import load, verify_pr as V
    pkg = load()
    for r in V.check_epr_cpa(pkg):
        assert r[5] < 1e-10 and r[6] < 1e-10, r


def test_generated_fortran_and_colligative_up_to_date():
    from ms_ecpa_plus.pr import make_fortran_pr
    assert make_fortran_pr.main(["--check"]) == 0


def test_fortran_pr_vs_live_python():
    so = Path(__file__).resolve().parents[1] / "fortran" / "build"
    if not any(so.glob("libecpa_pr.*")):
        pytest.skip("libecpa_pr not built (bash ms_ecpa_plus/pr/fortran/build.sh)")
    from ms_ecpa_plus.pr.fortran import compare_pr
    out = compare_pr.run()
    assert out["phase_mismatch"] == 0
    assert out["lnphi_aq"] < 1e-10 and out["lnphi_gas"] < 1e-10 and out["flash"] < 1e-10
    assert out["a_res"] < 1e-12 and out["phi_osm_abs"] < 1e-4
