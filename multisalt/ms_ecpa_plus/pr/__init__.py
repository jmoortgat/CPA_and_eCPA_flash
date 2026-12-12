"""Peng-Robinson variant of ms-eCPA(+).

``load()`` builds a second, independent copy of the ms-eCPA library under
the package name ``ms_ecpa_pr``: its search path is

    [ms_ecpa_plus/pr/core, <ms-eCPA>/ms_ecpa]

so the two files in ``core`` -- the generalized-cubic ``lnphi.py``
(generated from the public kernel by ``make_lnphi_pr.py``) and the PR
``parameters.py`` -- shadow their SRK counterparts, and every other
module (flash, stability, flash3, newton, roots, psat, ...) is the
unchanged ms-eCPA source, executed a second time with its own globals.
The SRK library ``ms_ecpa`` is never modified or re-bound: the SRK path
is untouched by construction.

The fork's ``extensions`` module is its own copy; nothing is registered
there (the hydration layer registers against ``ms_ecpa.extensions``), so
the PR fork is ms-eCPA-PR, not ms-eCPA+-PR, until the hydration layer is
ported (see PLAN_full_refit.md). The fork runs the Python kernel only.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

from .. import _find_ms_ecpa  # noqa: F401

import ms_ecpa  # noqa: E402

NAME = "ms_ecpa_pr"
CORE = Path(__file__).resolve().parent / "core"
_MODS = ("parameters", "newton", "extensions", "water", "roots", "lnphi",
         "flash", "stability", "flash3", "psat")


def load():
    """Return the ``ms_ecpa_pr`` package (created once per process)."""
    pkg = sys.modules.get(NAME)
    if pkg is not None:
        return pkg
    pkg = types.ModuleType(NAME)
    pkg.__path__ = [str(CORE), str(Path(ms_ecpa.__file__).resolve().parent)]
    pkg.__package__ = NAME
    pkg.__file__ = str(CORE / "__init__.py")
    sys.modules[NAME] = pkg
    for m in _MODS:
        setattr(pkg, m, importlib.import_module(f"{NAME}.{m}"))
    assert Path(pkg.lnphi.__file__).parent == CORE
    assert Path(pkg.parameters.__file__).parent == CORE
    pkg.lnphi_aq = pkg.lnphi.lnphi_aq
    pkg.lnphi_gas = pkg.lnphi.lnphi_gas
    return pkg


#: module attributes that hold import-time copies of parameter names
def _consumers(pkg):
    return [getattr(pkg, m) for m in _MODS if hasattr(pkg, m)]


def set_params(pkg=None, **kw):
    """Rebind scalar parameters on every fork module that holds a copy
    (star-import / name-import), and keep kappaW = bettaW*b1."""
    pkg = pkg or load()
    P = pkg.parameters
    for k, v in kw.items():
        if not hasattr(P, k):
            raise KeyError(k)
    for mod in _consumers(pkg):
        for k, v in kw.items():
            if hasattr(mod, k):
                setattr(mod, k, v)
    if "bettaW" in kw or "b1" in kw:
        kap = P.bettaW * P.b1
        for mod in _consumers(pkg):
            if hasattr(mod, "kappaW"):
                setattr(mod, "kappaW", kap)


def get_params(names, pkg=None):
    pkg = pkg or load()
    return {k: getattr(pkg.parameters, k) for k in names}


# ---------------------------------------------------------------------------
# ms-eCPA+-PR: the hydration layer on the PR fork, and the PR parameter state
# ---------------------------------------------------------------------------

#: Names whose values differ between the SRK and PR parameter modules: the
#: pure-component cubic parameters of water, CH4-slot gas and CO2, plus the
#: water association constants refitted for PR. Everything else (ions,
#: gas-ion energies, binaries, Peneloux, hydration) is cubic-independent in
#: form and is carried by the SRK module in the refit, then copied here.
CUBIC_NAMES = ("a01", "a02", "a03", "b1", "b2", "b3", "bettaW", "c11",
               "c12", "c13", "epsW", "kappaW")

PLUS_EXTENSION = None


def install_plus(pkg=None):
    """Register the ms-eCPA+ hydration extension on the PR fork.

    Same KernelExtension class as the SRK layer (the hydration terms depend
    on rho, x and T only, not on the cubic), bound to the fork's parameter
    and extensions modules. The switches and S_hyd/Ehyd_R are the shared
    ms_ecpa_plus.parameters, so enable()/disable() act on both models.
    """
    global PLUS_EXTENSION
    pkg = pkg or load()
    from ..hydration import KernelExtension
    if PLUS_EXTENSION is None:
        PLUS_EXTENSION = KernelExtension(core=pkg.parameters, ext=pkg.extensions)
    pkg.extensions.register(PLUS_EXTENSION)
    return PLUS_EXTENSION


def _numeric(v):
    import numpy as np
    return isinstance(v, (bool, int, float, np.ndarray, np.floating, np.integer))


def sync_from_srk(pkg=None):
    """Copy every non-cubic numeric parameter of ms_ecpa.parameters into the
    PR fork (in place for arrays, so star-imports see it), then refresh the
    fork's colligative snapshot. Returns the number of names copied."""
    import numpy as np
    import ms_ecpa.parameters as S
    pkg = pkg or load()
    P = pkg.parameters
    scal = {}
    n = 0
    for k in dir(S):
        if k.startswith("_") or k in CUBIC_NAMES or not hasattr(P, k):
            continue
        v = getattr(S, k)
        if not _numeric(v):
            continue
        if isinstance(v, np.ndarray):
            cur = getattr(P, k)
            if isinstance(cur, np.ndarray) and cur.shape == v.shape:
                if cur is not v:
                    cur[...] = v
            else:
                arr = np.array(v, copy=True)
                for mod in [P] + _consumers(pkg):
                    if hasattr(mod, k):
                        setattr(mod, k, arr)
        else:
            if getattr(P, k) != v:
                scal[k] = v
        n += 1
    if scal:
        set_params(pkg, **scal)
    tm = sys.modules.get(f"{NAME}.total_mole_basis")
    if tm is not None:
        tm.reload_parameters()
    return n


def collect_par(pkg=None):
    """Fortran parameter dict of the CURRENT PR state (ms-eCPA's
    fortran/tools/gen_params.collect on ms_ecpa_pr.parameters)."""
    pkg = pkg or load()
    g = _gen_params_pr()
    g.P = pkg.parameters
    return g.collect()


_GP = None


def _gen_params_pr():
    global _GP
    if _GP is None:
        tool = Path(ms_ecpa.__file__).resolve().parents[1] / "fortran" / "tools" / "gen_params.py"
        spec = importlib.util.spec_from_file_location("_gen_params_pr", tool)
        _GP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_GP)
    return _GP


def plus_lib():
    """Path of libecpa_plus_pr (PLUS=1 bash pr/fortran/build.sh)."""
    ext = "dylib" if sys.platform == "darwin" else "so"
    return Path(__file__).resolve().parent / "fortran" / "build_plus" / f"libecpa_plus_pr.{ext}"
