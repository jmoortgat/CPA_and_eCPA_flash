"""The packaged library, used the way an outside program uses it: build the C example
(examples/co2_brine.c) against each library, run it on the published parameter file, and
compare its numbers with the model evaluated in Python.

  ms-eCPA        vs the Python kernel (ms_ecpa) at the published parameters;
  ms-eCPA+ SRK   vs the compiled engine bound by ms_ecpa_plus/refit/refit_iv (what every fit uses);
  ms-eCPA+(PR)   the same, PR cubic -- each in its own process (refit_iv is process-wide).

Skipped when a library or a C compiler is missing.

Run:  PYTHONPATH=. python -m pytest fortran/tools/test_library_examples.py -q
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
EXT = "dylib" if sys.platform == "darwin" else "so"
LIBS = {
    "ms_ecpa": (ROOT / "fortran" / "build", "ecpa", ""),
    "ms_ecpa_plus": (ROOT / "ms_ecpa_plus" / "fortran" / "build", "ecpa_plus", "-DECPA_PLUS"),
    "ms_ecpa_plus_pr": (ROOT / "ms_ecpa_plus" / "pr" / "fortran" / "build_plus",
                        "ecpa_plus_pr", "-DECPA_PLUS"),
}
STATE = (323.15, 100.0, 1.0)
LADDER = (0.05, 0.10, 0.02, 0.20, 0.30)


def _run_example(model, tmp_path):
    libdir, lib, define = LIBS[model]
    if not (libdir / f"lib{lib}.{EXT}").exists():
        pytest.skip(f"lib{lib} not built")
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler")
    exe = tmp_path / f"co2_{lib}"
    cmd = [cc, "-O2", *([define] if define else []), f"-I{ROOT / 'fortran' / 'include'}",
           str(ROOT / "fortran" / "examples" / "co2_brine.c"), f"-L{libdir}", f"-l{lib}",
           f"-Wl,-rpath,{libdir}", "-o", str(exe)]
    subprocess.run(cmd, check=True, capture_output=True)
    par = ROOT / "params" / "published" / model / f"{model}.par"
    out = subprocess.run([str(exe), str(par), *map(str, STATE)], check=True,
                         capture_output=True, text=True).stdout
    vals = {}
    for line in out.splitlines():
        for key in ("CO2 molality", "y_H2O (gas)", "brine density"):
            if line.startswith(key):
                vals[key] = float(line[len(key):].split()[0])
    return vals


def _ladder(flash, Mw):
    for zg in LADDER:
        f = flash(np.array([1.0 - zg, 0.0, zg]))
        if f is None:
            continue
        xsf = f[0][2] / (f[0][0] + f[0][2])
        if abs(xsf - zg) < 1e-7:
            continue
        return f[0][2] / (f[0][0] * Mw), f[1][0]
    return None


def test_ms_ecpa_example_matches_python_kernel(tmp_path):
    got = _run_example("ms_ecpa", tmp_path)
    sys.path.insert(0, str(ROOT))
    import ms_ecpa
    import ms_ecpa.parameters as P
    T, Pb, m = STATE
    mi = np.array([m, m, 0, 0, 0, 0.0])

    def flash(z):
        r = ms_ecpa.stability_flash(T, Pb, z, mi)
        fr = r.flash_result
        if r.phases != 2 or fr is None or not fr.converged:
            return None
        return fr.x_aq, fr.y_gas
    m_co2, y = _ladder(flash, P.Mw)
    assert abs(got["CO2 molality"] / m_co2 - 1) < 1e-9, (got, m_co2)
    assert abs(got["y_H2O (gas)"] / y - 1) < 1e-9, (got, y)


_PLUS_REF = r'''
import sys, json, numpy as np
ROOT, sub, T, Pb, m = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6])
sys.path[:0] = [ROOT, ROOT + "/ms_ecpa_plus/refit", ROOT + "/fortran/tools"]
import refit_iv as R
if sub.endswith("_pr"):
    R.set_cubic("pr", "pr_water_epsSRK.json")
R.NO_VANTHOFF = True; R.VARIANT = "final"
pub = ROOT + "/params/published/" + sub
R.bind(R.load_x(pub + "/x56.json"), R.load_bin(pub + "/binaries.json"))
eng = R._engine()
mi = np.array([m, m, 0, 0, 0, 0.0])
Mw = float(eng.get_param("Mw")[0])
for zg in (0.05, 0.10, 0.02, 0.20, 0.30):
    r = eng.stability_flash(T, Pb, np.array([1 - zg, 0, zg]), mi)
    if r["phases"] != 2 or not r["has_flash"] or not r["flash"]["converged"]:
        continue
    x = r["flash"]["x_aq"]
    if abs(x[2] / (x[0] + x[2]) - zg) < 1e-7:
        continue
    rho = eng.rho_brine(T, Pb, mi)[0]
    print(json.dumps([x[2] / (x[0] * Mw), r["flash"]["y_gas"][0], rho]))
    break
'''


@pytest.mark.parametrize("model", ["ms_ecpa_plus", "ms_ecpa_plus_pr"])
def test_plus_examples_match_the_bound_engine(model, tmp_path):
    got = _run_example(model, tmp_path)
    env = dict(os.environ, MS_ECPA_ROOT=str(ROOT))
    out = subprocess.run([sys.executable, "-c", _PLUS_REF, str(ROOT), model, *map(str, STATE)],
                         check=True, capture_output=True, text=True, env=env).stdout
    import json
    m_co2, y, rho = json.loads(out.strip().splitlines()[-1])
    assert abs(got["CO2 molality"] / m_co2 - 1) < 1e-9, (got, m_co2)
    assert abs(got["y_H2O (gas)"] / y - 1) < 1e-9, (got, y)
    assert abs(got["brine density"] / rho - 1) < 1e-9, (got, rho)
