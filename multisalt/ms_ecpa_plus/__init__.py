"""ms-eCPA+ : ms-eCPA plus ion-hydration physics.

A layer on the public ms-eCPA package. Importing this package registers
:class:`hydration.KernelExtension` with ``ms_ecpa.extensions``; every
switch in :mod:`ms_ecpa_plus.parameters` starts OFF, so after import the
model is still exactly ms-eCPA (bit-identical; tests/test_plus.py). Turn the
physics on with :func:`enable` or :func:`apply_checkpoint_vector`.

ms-eCPA is found as an installed/importable ``ms_ecpa``, else at
``$MS_ECPA_ROOT``, else in the directory above this package (``multisalt/``
of this repository, which holds ms-eCPA, ms-eCPA+ and ms-eCPA+(PR)).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np


def _find_ms_ecpa():
    try:
        import ms_ecpa  # noqa: F401
        return
    except ImportError:
        pass
    root = os.environ.get("MS_ECPA_ROOT")
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    if not (root / "ms_ecpa" / "extensions.py").exists():
        raise ImportError(f"ms-eCPA with ms_ecpa/extensions.py not found at {root}")
    sys.path.insert(0, str(root))


_find_ms_ecpa()

import ms_ecpa                                   # noqa: E402
import ms_ecpa.parameters as core                # noqa: E402
from ms_ecpa import extensions as _ext           # noqa: E402

from . import parameters                         # noqa: E402

#: True when the loaded ms-eCPA has the association-scheme hook
#: (ms_ecpa/association.py, version 1.2.0 on). Without it the Python kernels silently keep the
#: four-site CO2 of ms-eCPA while CO2X_MODE says one-site CO2, and the
#: Python and Fortran models differ (ln phi_CO2 by ~0.1). The guard below
#: makes that combination an error at the moment CO2X_MODE is set.
HAS_ASSOC_HOOK = hasattr(_ext, "association_scheme")
MS_ECPA_PATH = str(Path(ms_ecpa.__file__).resolve().parents[1])


class _GuardedParameters(type(parameters)):
    def __setattr__(self, name, value):
        if name == "CO2X_MODE" and int(value) != 0 and not HAS_ASSOC_HOOK:
            raise RuntimeError(
                f"CO2X_MODE={int(value)} needs ms-eCPA with the association "
                f"hook (ms_ecpa/association.py); loaded ms-eCPA at {MS_ECPA_PATH} "
                "has none. Set MS_ECPA_ROOT to the multisalt/ directory of this "
                "repository.")
        super().__setattr__(name, value)


parameters.__class__ = _GuardedParameters
from . import hydration                          # noqa: E402
from .hydration import KernelExtension           # noqa: E402

__all__ = ["parameters", "hydration", "enable", "disable",
           "apply_checkpoint_vector", "restore", "TEST_STATE"]

EXTENSION = KernelExtension()
_ext.register(EXTENSION)

#: A 56-parameter state with every hydration switch on (S_hyd = 0.3069), used by
#: the tests as a fixed "physics on" state. NOT the published ms-eCPA+ model: that
#: is params/published/ms_ecpa_plus, bound with its CO2 scheme and switch settings by
#: ms_ecpa_plus/refit/refit_iv.bind (and by the benchmark adapters).
TEST_STATE = Path(__file__).resolve().parent / "tests" / "data" / "hydration_state.json"


def enable(epsr=True, helmholtz=True, pen_dipole=True, vpen=True,
           vanthoff=True):
    """Turn switches on (Paper IV configuration by default)."""
    parameters.HYDRATION_EPSR = bool(epsr)
    parameters.HYDRATION_HELMHOLTZ = bool(helmholtz)
    parameters.EPSR_PENELOUX_DIPOLE = bool(pen_dipole)
    parameters.HYDRATION_VPEN = bool(vpen)
    parameters.HYDRATION_VANTHOFF = bool(vanthoff)
    _refresh_colligative()


def disable():
    for s in parameters.SWITCHES:
        setattr(parameters, s, False)
    _refresh_colligative()


_PRISTINE = None


def _snapshot():
    global _PRISTINE
    if _PRISTINE is None:
        _PRISTINE = {k: np.array(getattr(core, k), copy=True) for k in (
            "Sgi", "bi", "a0i", "Rbi", "Uref1i", "poli", "B_Peni", "Uref_ii",
            "A_U3i", "B_U3i", "A_U2i", "B_U2i", "alfa1i", "Talfa1i")}
    return _PRISTINE


def _refresh_colligative():
    """Re-snapshot the colligative oracle's ion parameters if it is loaded."""
    mod = sys.modules.get("total_mole_basis")
    if mod is not None and hasattr(mod, "reload_parameters"):
        mod.reload_parameters()
    if sys.modules.get("ms_ecpa_pr") is not None and PR_FOLLOWS_SRK:
        from .pr import sync_from_srk
        sync_from_srk()


#: Set by the PR refit route: the PR fork's non-cubic parameters follow the
#: SRK module on every refresh (ms_ecpa_plus.pr.sync_from_srk).
PR_FOLLOWS_SRK = False


def apply_checkpoint_vector(x):
    """Bind the 56-parameter vector of ms-eCPA+ (Paper IV; the same binding
    as fortran/tools/gen_params.py).

    Layout: 0-5 sigma [A]; 6-11 R_Born [A]; 12-17 dU_w,i [kK]; 18 alpha0_Mg
    [1e-40]; 19-24 B_Pen; 25 dU(Na,SO4) [kK]; 26 Ehyd_R [K]; 27-32 A_U3i,
    33-38 B_U3i, 39-44 A_U2i, 45-50 B_U2i [kJ/mol]; 51 S_hyd; 52-55 alfa_Na,
    Talfa_Na, alfa_Cl, Talfa_Cl [K]. The printed Gamma_i = a0i/(R bi) is
    taken from the PRISTINE parameters, as in the fit.
    """
    x = np.asarray(x, float)
    if len(x) != 56:
        raise ValueError(f"expected the 56-vector, got {len(x)}")
    pr = _snapshot()
    P = core
    GAMMA_K = pr["a0i"] / (P.R * pr["bi"])
    P.Sgi[:] = x[0:6] * 1e-10
    P.bi[:] = (2.0 / 3.0) * np.pi * P.Sgi ** 3 * P.Na
    P.a0i[:] = GAMMA_K * P.R * P.bi
    P.Rbi[:] = x[6:12] * 1e-10
    P.Uref1i[:] = x[12:18] * 1000.0 * P.R
    P.poli[4] = x[18] * 1e-40
    P.B_Peni[:] = x[19:25]
    P.Uref_ii[:] = 0.0
    P.set_ion_ion_du("Na", "SO4", x[25] * 1000.0 * P.R)
    P.A_U3i[:] = x[27:33] * 1000.0
    P.B_U3i[:] = x[33:39] * 1000.0
    P.A_U2i[:] = x[39:45] * 1000.0
    P.B_U2i[:] = x[45:51] * 1000.0
    P.alfa1i[0], P.Talfa1i[0] = float(x[52]), float(x[53])
    P.alfa1i[1], P.Talfa1i[1] = float(x[54]), float(x[55])
    parameters.Ehyd_R = float(x[26])
    parameters.S_hyd = float(x[51])
    enable()


def restore():
    """Back to pristine ms-eCPA parameters with every switch off."""
    pr = _snapshot()
    for k, v in pr.items():
        getattr(core, k)[...] = v
    parameters.Ehyd_R = 0.0
    parameters.S_hyd = 1.0
    disable()


def load_test_state():
    """Apply the test fixture TEST_STATE (switches on); returns the vector."""
    x = np.asarray(json.loads(TEST_STATE.read_text())["x_best"], float)
    apply_checkpoint_vector(x)
    return x


_snapshot()   # pristine state, captured before any caller can rebind it
