"""PR parameter module for the Peng-Robinson fork of ms-eCPA (ms_ecpa_plus.pr).

Executes ms-eCPA's ms_ecpa/parameters.py in THIS module's namespace (so
every name and helper, e.g. s13_of_T, exists here with its own globals
and nothing is shared with the SRK library), then rebinds the cubic
constants and the pure-component cubic parameters.

Cubic: Peng-Robinson 1976/78, d1 = 1 + sqrt2, d2 = 1 - sqrt2.
Water: CPA 4C parameters for PR -- initial values are e-PR-CPA (Chabab et
al. 2019 Table 4) and are REPLACED by ms_ecpa_plus.pr.fit_water output
(pr_water.json) when that file exists. Gases: critical-property PR
(Omega_a = 0.45724, Omega_b = 0.07780, m(omega) Robinson-Peng 1978).
Binary (k12, k13, S13, k23) and ion parameters start at the SRK values
and must be refitted.
"""
import json as _json
from pathlib import Path as _Path

import ms_ecpa as _srk_pkg

_SRC = _Path(_srk_pkg.__file__).resolve().parent / "parameters.py"
exec(compile(_SRC.read_text(), str(_SRC), "exec"), globals())

# ---------------------------------------------------------------- cubic
CUBIC = "PR"
CUBIC_D1 = 1.0 + 2.0 ** 0.5
CUBIC_D2 = 1.0 - 2.0 ** 0.5
CUBIC_LAM = float(np.log((1.0 + CUBIC_D1) / (1.0 + CUBIC_D2))
                  / (CUBIC_D1 - CUBIC_D2))
OMEGA_A = 0.45723553
OMEGA_B = 0.07779607


def pr_m(omega):
    """Robinson & Peng 1978 m(omega)."""
    if omega <= 0.491:
        return 0.37464 + 1.54226 * omega - 0.26992 * omega ** 2
    return 0.379642 + 1.48503 * omega - 0.164423 * omega ** 2 + 0.016666 * omega ** 3


# ---------------------------------------------------------------- gases
w3 = 0.22394            # CO2 acentric factor (Span-Wagner 1996)
b2 = OMEGA_B * R * Tc2 / Pc2
a02 = OMEGA_A * R ** 2 * Tc2 ** 2 / Pc2
c12 = pr_m(w2)
b3 = OMEGA_B * R * Tc3 / Pc3
a03 = OMEGA_A * R ** 2 * Tc3 ** 2 / Pc3
c13 = pr_m(w3)

# ---------------------------------------------------------------- water
# e-PR-CPA (Chabab 2019 Table 4) start values; overridden by the fit.
b1 = 1.45e-5
a01 = 0.1323
c11 = 0.6755
epsW = 16823.0 / R
bettaW = 6.91e-2
WATER_SOURCE = "Chabab2019_Table4"

import os as _os
_FIT = _Path(__file__).resolve().parents[1] / "params" / _os.environ.get("PR_WATER", "pr_water.json")
if _FIT.exists():
    _w = _json.loads(_FIT.read_text())
    b1, a01, c11, epsW, bettaW = (_w["b1"], _w["a01"], _w["c11"],
                                  _w["epsW"], _w["bettaW"])
    if "a0_over_Rb_K" in _w:          # a0 = Gamma R b with the kernel's R, as for SRK
        a01 = _w["a0_over_Rb_K"] * R * b1
    WATER_SOURCE = str(_FIT)
kappaW = bettaW * b1

_FITB = _Path(__file__).resolve().parents[1] / "params" / _os.environ.get("PR_BINARY", "pr_co2_h2o.json")
BINARY_SOURCE = "SRK production values (not refitted)"
if _FITB.exists():
    _bb = _json.loads(_FITB.read_text())
    Ak13, Bk13, Ck13 = _bb["Ak13"], _bb["Bk13"], _bb["Ck13"]
    AS13, BS13, CS13 = _bb["AS13"], _bb["BS13"], _bb["CS13"]
    BINARY_SOURCE = str(_FITB)

# Optional fitted PR pure-CO2 (a03, b3, c13) from fit_co2_pure.py, selected
# by $PR_CO2 (file name in ../params); default: critical-property values.
CO2_SOURCE = "critical properties (Robinson-Peng m)"
if _os.environ.get("PR_CO2"):
    _FC = _Path(__file__).resolve().parents[1] / "params" / _os.environ["PR_CO2"]
    _c = _json.loads(_FC.read_text())
    a03, b3, c13 = _c["a03"], _c["b3"], _c["c13"]
    CO2_SOURCE = str(_FC)
