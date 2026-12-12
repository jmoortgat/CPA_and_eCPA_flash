"""ms-eCPA+ on the total-mole colligative oracle (osmotic coefficient,
brine density, permittivity, water activity).

ms-eCPA's ``scripts/total_mole_basis.py`` assembles A^r/RT on the
total-mole basis and differentiates it numerically. This module supplies
the two ms-eCPA+ modifications through ms_ecpa.extensions:

* :func:`dielectric` -> (r_pen, Theta_w) for the permittivity closure,
* :func:`helmholtz`  -> A^ion/RT (extensive),

reproducing the Paper IV fitting harness exactly (cofit model with the
VPEN and VANTHOFF variants and the UNIFORM scale s = S_hyd). Operation
order follows that harness, which is
why Delta here is ``s*(...)`` while the kernel route writes
``S_hyd*(1/rho)*exp(...)``: the two routes were separate code in the
fit, and each is reproduced as it was.

Switch mapping (harness sw = (pen, theta, aion)):
    pen   <-> EPSR_PENELOUX_DIPOLE     theta <-> HYDRATION_EPSR
    aion  <-> HYDRATION_HELMHOLTZ      AION_VPEN <-> HYDRATION_VPEN
    AION_VANTHOFF <-> HYDRATION_VANTHOFF
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import ms_ecpa
import ms_ecpa.parameters as P
from ms_ecpa.water import rho_w_sat

from . import parameters as _prm

T_REF = 298.15
MW_W = 0.018015          # kg/mol, the harness's density mass convention


#: Which cubic the colligative route evaluates: "srk" (ms-eCPA's
#: scripts/total_mole_basis.py, the default) or "pr" (the PR fork's
#: generated total_mole_basis, ms_ecpa_pr.total_mole_basis). Set with
#: :func:`set_cubic`; the SRK route is untouched while this is "srk".
CUBIC = "srk"


def set_cubic(name):
    """Route the colligative observables through the SRK or the PR model."""
    global CUBIC, P
    name = str(name).lower()
    if name not in ("srk", "pr"):
        raise ValueError(name)
    CUBIC = name
    if name == "pr":
        from .pr import load
        P = load().parameters
    else:
        import ms_ecpa.parameters as _P
        P = _P


def tmb():
    """The total-mole-basis module of the active cubic (see set_cubic)."""
    if CUBIC == "pr":
        import importlib
        from .pr import load
        load()
        return importlib.import_module("ms_ecpa_pr.total_mole_basis")
    return tmb_srk()


def tmb_srk():
    """ms-eCPA's scripts/total_mole_basis.py, as ONE module object.

    Imported by file path because another ``scripts`` directory on
    sys.path may carry an older module of the same name; registered under the plain name so callers
    that ``import total_mole_basis`` get this same object (one IP
    snapshot, one pure-water cache).
    """
    root = Path(ms_ecpa.__file__).resolve().parents[1]
    path = root / "scripts" / "total_mole_basis.py"
    mod = sys.modules.get("total_mole_basis")
    if mod is not None:
        if Path(mod.__file__).resolve() != path.resolve():
            raise ImportError(
                f"total_mole_basis already imported from {mod.__file__}, "
                f"not ms-eCPA's {path}")
        return mod
    spec = importlib.util.spec_from_file_location("total_mole_basis", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["total_mole_basis"] = mod
    spec.loader.exec_module(mod)
    return mod


def _delta(T):
    """Harness Delta_wj without the scale (variant_model.delta_wj_v)."""
    if _prm.HYDRATION_VANTHOFF:
        return (1.0 / rho_w_sat(T_REF)) * np.exp(
            _prm.Ehyd_R * (1.0 / T - 1.0 / T_REF))
    return 1.0 / rho_w_sat(T)


def _theta(cw, cions, Delta):
    """trend_model._theta_w_general, uniform-scale branch."""
    d = np.float64(_prm.S_hyd) * Delta
    W = d * cw
    S = d * np.sum(cions * 2.0 * _prm.Nhyd)
    q = 1.0 + S - W
    Th = (-q + np.sqrt(q * q + 4.0 * W)) / (2.0 * W)
    return Th, 1.0 / (1.0 + W * Th)


def _pen(T):
    IP = tmb().IP
    p = (IP.APEN * T / P.Tc1 + IP.BPEN) * 1e-6
    C = getattr(P, "C_Peni", None)
    if C is None or not np.any(C):
        return p
    y = T / P.Tc1 - 298.15 / P.Tc1
    return p + C * y * y * 1e-6


def dielectric(n, V, T):
    """(density factor, dipole weight) -- trend_model.solve_epsr_t."""
    r_pen = 1.0
    if _prm.EPSR_PENELOUX_DIPOLE:
        r_pen = V / (V + np.dot(n[1:], _pen(T)))
    Theta_w = 1.0
    if _prm.HYDRATION_EPSR and n[1:].sum() > 0:
        Delta = _delta(T)
        if _prm.HYDRATION_VPEN:
            ch = n / (V + np.dot(n[1:], _pen(T)))
        else:
            ch = n / V
        Theta_w, _ = _theta(ch[0], ch[1:], Delta)
    return r_pen, Theta_w


def helmholtz(n, V, T):
    """A^ion/RT, extensive (trend_model.A_ion_t); None when off."""
    if not _prm.HYDRATION_HELMHOLTZ:
        return None
    if n[1:].sum() == 0:
        return 0.0
    if _prm.HYDRATION_VPEN:
        V_h = V + np.dot(n[1:], _pen(T))
    else:
        V_h = V
    Th, Th_j = _theta(n[0] / V_h, n[1:] / V_h, _delta(T))

    def f(t):
        return np.log(t) - 0.5 * t + 0.5

    return n[0] * f(Th) + np.sum(n[1:] * 2.0 * _prm.Nhyd * f(Th_j))


def cache_key():
    return (tuple(bool(getattr(_prm, s)) for s in _prm.SWITCHES),
            float(_prm.S_hyd), float(_prm.Ehyd_R), tuple(_prm.Nhyd))


# ---------------------------------------------------------------------------
# Paper IV observables, as the fitting harness computed them
# (cofit_model.phi_curve / rho_points / eps_points).
# ---------------------------------------------------------------------------

def solve_V(n, T, Pp, V_warm=None):
    """Liquid V root; cofit_model.solve_V including its warm bracket."""
    t = tmb()
    Bext = np.dot(n, t.IP.B_VEC)

    def pr(V):
        return t.pressure(n, V, T, "total")
    if V_warm is not None and V_warm > Bext * 1.02:
        Vlo = max(Bext * 1.02, V_warm * 0.85)
        Vhi = V_warm * 1.18
        try:
            flo = pr(Vlo) - Pp
            fhi = pr(Vhi) - Pp
            if flo * fhi < 0:
                return brentq(lambda V: pr(V) - Pp, Vlo, Vhi,
                              xtol=1e-16, rtol=8.9e-16)
        except Exception:
            pass
    return t.solve_V(n, T, Pp, basis="total")


def ln_f_w(n, T, Pp, V_warm=None):
    """(ln f_w, V); cofit_model.ln_f_w."""
    t = tmb()
    V = solve_V(n, T, Pp, V_warm)
    h = max(n[0] * 1e-7, 1e-9)
    np1 = n.copy(); np1[0] += h
    nm1 = n.copy(); nm1[0] -= h
    dA = (t.A_r(np1, V, T, "total") - t.A_r(nm1, V, T, "total")) / (2 * h)
    return np.log(n[0] * P.R * T / V) + dA, V


def phi_curve(salt, ms, T=298.15, Pp=1.0e5, warm=True):
    """Osmotic coefficient on an ascending molality grid."""
    t = tmb()
    out = np.full(len(ms), np.nan)
    lp = ln_f_w(t.n_vec("NaCl", 0.0), T, Pp)[0]
    Vw = None
    for k, m in enumerate(ms):
        try:
            lnf, V = ln_f_w(t.n_vec(salt, float(m)), T, Pp, Vw)
            Vw = V if warm else None
            out[k] = -t.N_W * (lnf - lp) / (t.NU[salt] * m)
        except Exception:
            Vw = None
    return out


def rho_brine(salt, m, T, P_bar):
    """Brine density [kg/m3]: V root + Peneloux shift (cofit_model)."""
    t = tmb()
    n = t.n_vec(salt, float(m))
    V = solve_V(n, float(T), float(P_bar) * 1e5)
    mass = n[0] * MW_W + np.dot(n[1:], P.MMi)
    return mass / (V + np.dot(n[1:], _pen(float(T))))


def rho_brine_mi(mi, T, P_bar):
    """Brine density [kg/m3] for any composition of the six ions
    mi = [Na, Cl, K, Ca, Mg, SO4] [mol/kg water]: the rho_brine assembly on
    n = [N_W, mi] (1 kg of water).  For a single salt it is rho_brine(salt, m)
    whenever mi equals n_vec(salt, m)[1:]."""
    t = tmb()
    n = np.concatenate(([t.N_W], np.asarray(mi, float)))
    V = solve_V(n, float(T), float(P_bar) * 1e5)
    mass = n[0] * MW_W + np.dot(n[1:], P.MMi)
    return mass / (V + np.dot(n[1:], _pen(float(T))))


def eps_r(salt, m, T=298.15, Pp=1.0e5):
    """Static permittivity at the V root (cofit_model.eps_points)."""
    t = tmb()
    n = t.n_vec(salt, float(m))
    V = solve_V(n, T, Pp)
    return t.solve_epsr(n, V, T)[0]
