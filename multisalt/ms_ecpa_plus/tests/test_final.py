"""The final models (Born(T) versions of the PR paper and the gas-brine EoS benchmark)
against stored values (data/final_reference.json). One subprocess per cubic, because a
process holds one cubic."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REF = Path(__file__).resolve().parent / "data" / "final_reference.json"
LIB = {"srk": ROOT / "ms_ecpa_plus" / "fortran" / "build",
       "pr": ROOT / "ms_ecpa_plus" / "pr" / "fortran" / "build_plus"}

_PROBE = r"""
import json, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
from ms_ecpa_plus.model import load
cub, rows = sys.argv[1], json.loads(sys.stdin.read())
mdl = load({"srk": "ms-eCPA+ Born(T)", "pr": "ms-eCPA+(PR) Born(T)"}[cub])
def S(Na=0, Cl=0, K=0, Ca=0, Mg=0, SO4=0): return np.array([Na, Cl, K, Ca, Mg, SO4], float)
B = {"w": S(), "NaCl2": S(2, 2), "NaCl5": S(5, 5), "KCl2": S(0, 2, 2),
     "CaCl2_1.5": S(0, 3, 0, 1.5), "MgCl2_1": S(0, 2, 0, 0, 1), "Na2SO4_1": S(2, 0, 0, 0, 0, 1),
     "sea": S(0.486, 0.565, 0.0106, 0.0107, 0.0553, 0.0293)}
SALT = {"CaCl2_1.5": ("CaCl2", 1.5), "Na2SO4_1": ("Na2SO4", 1.0)}
out = []
for kind, a, _ in rows:
    if kind in ("sol", "tr_sol"):
        v = mdl.solubility(a[0], a[1], a[2], B[a[3]])[0]
    elif kind == "yw":
        v = mdl.solubility(a[0], a[1], a[2], B[a[3]])[1]
    elif kind == "rho":
        v = mdl.density(a[1], a[2], B[a[0]])
    elif kind == "psat":
        v = mdl.psat(a[1], B[a[0]])
    elif kind == "phi":
        v = mdl.phi_osm(*SALT[a[0]], a[1], 1.0)
    elif kind == "dh":
        v = mdl.dissolution_enthalpy(a[0], 100.0, B[a[1]])
    out.append(float(v))
print(json.dumps(out))
"""


@pytest.mark.parametrize("cubic", ["srk", "pr"])
def test_final_model_reproduces_reference(cubic):
    if not any(LIB[cubic].glob("libecpa_plus*")):
        pytest.skip(f"library not built in {LIB[cubic]}")
    rows = json.loads(REF.read_text())[cubic]
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-c", _PROBE, cubic], input=json.dumps(rows),
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    for (kind, args, ref), v in zip(rows, got):
        assert abs(v - ref) <= 1e-12 * abs(ref), (kind, args, ref, v)
