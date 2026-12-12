"""ms-eCPA+ on the compiled backend.

``PlusEngine`` is ms-eCPA's ctypes ``Engine`` pointed at libecpa_plus
(built by ``build.sh``: the ms-eCPA core plus src/ecpa_plus_hydration.f90)
with the hydration layer installed before any parameter file is read.

``write_par(path)`` writes a .par for the CURRENT Python state: ms-eCPA's
own generator for the core names, then the ms-eCPA+ names appended.
"""
from __future__ import annotations

import ctypes as ct
import sys
from pathlib import Path

import numpy as np

import ms_ecpa

from .. import parameters as _prm

HERE = Path(__file__).resolve().parent
LIB = HERE / "build" / ("libecpa_plus.dylib" if sys.platform == "darwin"
                        else "libecpa_plus.so")
_TOOLS = Path(ms_ecpa.__file__).resolve().parents[1] / "fortran" / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from ecpa_ctypes import Engine  # noqa: E402

PLUS_NAMES = ("HYDRATION_EPSR", "HYDRATION_HELMHOLTZ", "EPSR_PENELOUX_DIPOLE",
              "HYDRATION_VPEN", "HYDRATION_VANTHOFF", "Ehyd_R", "S_hyd", "Nhyd",
              "CO2X_MODE", "CO2X_B", "CO2X_EPS")


class PlusEngine(Engine):
    def __init__(self, libpath=None, parfile=None):
        super().__init__(libpath=libpath or LIB, parfile=None)
        self.lib.ecpa_plus_install.restype = None
        self.lib.ecpa_plus_install()
        # par%ext starts at 0; set the neutral defaults explicitly
        self.set_param("S_hyd", [1.0])
        self.set_param("Nhyd", [float(v) for v in _prm.Nhyd])
        if parfile:
            self.load(str(parfile))


def plus_values() -> dict:
    d = {s: [1.0 if getattr(_prm, s) else 0.0] for s in _prm.SWITCHES}
    d["Ehyd_R"] = [float(_prm.Ehyd_R)]
    d["S_hyd"] = [float(_prm.S_hyd)]
    d["Nhyd"] = [float(v) for v in _prm.Nhyd]
    d["CO2X_MODE"] = [float(_prm.CO2X_MODE)]
    d["CO2X_B"] = [float(v) for v in _prm.CO2X_B]
    d["CO2X_EPS"] = [float(_prm.CO2X_EPS)]
    return d


def write_par(path, header=()):
    """Core names from ms-eCPA's gen_params, then the ms-eCPA+ names."""
    import gen_params
    d = gen_params.collect()
    d.update(plus_values())
    gen_params.write_par(d, path, list(header) or [
        "ms-eCPA+ parameters (core names from ms-eCPA gen_params;",
        "hydration names appended by ms_ecpa_plus.fortran.write_par)"])
