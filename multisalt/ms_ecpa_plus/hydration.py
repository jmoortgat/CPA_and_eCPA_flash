"""Ion-hydration physics of ms-eCPA+, installed into the ms-eCPA kernels.

The functions ``rho_w_sat``/``delta_wj``/``theta_w_state``/
``aion_contributions``/``aion_helmholtz``/``theta_w_derivs`` are carried
over from the Paper IV development code (``ecpa_ms/hydration.py``) with the parameter module switched to
``ms_ecpa_plus.parameters`` for the hydration quantities; the physics and
the floating-point operation order are unchanged. See the Paper IV supporting information for the
derivations (Maribo-Mogensen 2013 Model D; 2014 thesis eqs 5.49-5.59).

:class:`KernelExtension` reproduces, through ms_ecpa.extensions, the
switch logic that used to sit inline in ``lnphi._aq_core_state`` and
``eos.residual_elv``. All functions must stay complex-step safe.
"""
from __future__ import annotations

import numpy as np

import ms_ecpa.parameters as _core
from ms_ecpa import extensions as _ext
from ms_ecpa.water import rho_w_sat

from . import parameters as _prm


def delta_wj(T):
    """Ion-solvent association strength Delta_wj(T) [m3/mol]."""
    if _prm.HYDRATION_VANTHOFF:
        return _prm.S_hyd * (1.0 / rho_w_sat(_core.Tref)) * np.exp(
            _prm.Ehyd_R * (1.0 / T - 1.0 / _core.Tref))
    return _prm.S_hyd / rho_w_sat(T)


def theta_w_state(rho, x1w, xiw, T):
    """Closed-form Theta_w and the constants (W, S, D) of its quadratic
    W Th^2 + (1 + S - W) Th - 1 = 0."""
    Delta = delta_wj(T)                              # m3/mol
    W = Delta * rho * x1w
    S = Delta * rho * np.sum(xiw * 2.0 * _prm.Nhyd)
    q = 1.0 + S - W
    Theta = (-q + np.sqrt(q * q + 4.0 * W)) / (2.0 * W)
    D = 2.0 * W * Theta + q
    return Theta, W, S, D


def aion_contributions(Theta, W, x1w, xiw):
    """Closed-form A^ion partials: (Z^ion, ln phi_w^ion, Theta_j)."""
    Theta_j = 1.0 / (1.0 + W * Theta)
    Zion = -0.5 * (x1w * (1.0 - Theta)
                   + np.sum(xiw * 2.0 * _prm.Nhyd * (1.0 - Theta_j)))
    lnPHIw_ion = np.log(Theta)
    return Zion, lnPHIw_ion, Theta_j


def aion_helmholtz(rho, x1w, xiw, T):
    """A^ion/RT per mole of partitioning species (reduced, intensive)."""
    Theta, W, S, D = theta_w_state(rho, x1w, xiw, T)
    Theta_j = 1.0 / (1.0 + W * Theta)

    def f(t):
        return np.log(t) - 0.5 * t + 0.5

    return x1w * f(Theta) + np.sum(xiw * 2.0 * _prm.Nhyd * f(Theta_j))


def theta_w_derivs(Theta, W, S, D, Delta_rho):
    """(V dTheta/dV, N dTheta/dN_w) at fixed T (implicit-function theorem)."""
    VdThdV = Theta * (S - W * (1.0 - Theta)) / D
    NdThdN1 = Theta * (1.0 - Theta) * Delta_rho / D
    return VdThdV, NdThdN1


def _pen_i(T, core=None):
    core = _core if core is None else core
    return core.pen_T(T)


def co2_scheme(T, core=None):
    """AssociationScheme for CO2X_MODE, or None (production four sites).
    core: parameter module for epsW/Tc3/S12A (the PR fork passes its own,
    whose water association energy differs from SRK's)."""
    core = _core if core is None else core
    mode = int(_prm.CO2X_MODE)
    if mode == 0:
        return None
    from ms_ecpa.association import AssociationScheme
    T = float(T)
    tau = T / core.Tc3
    ew = core.epsW
    full = np.exp(ew / T) - 1.0
    Bq = _prm.CO2X_B
    if mode in (1, 2):
        beta = Bq[0] * tau ** 2 + Bq[1] * tau + Bq[2]
        f = beta * (np.exp(0.5 * ew / T) - 1.0) / full
        nA = 1.0 if mode == 1 else 2.0
    elif mode == 3:
        f = Bq[2] * (np.exp(_prm.CO2X_EPS / T) - 1.0) / full
        nA = 1.0
    else:
        raise ValueError(f"CO2X_MODE={mode}")
    s12 = float(core.S12A)
    return AssociationScheme(nA=(2.0, nA), nD=(2.0, 0.0),
                             fA=(s12, float(f)), fD=(s12, 0.0))


class KernelExtension:
    """ms_ecpa.extensions object carrying the hydration switches.

    ``aqueous_terms`` is called by the kernels only when ions are present,
    which is where every inline hydration branch used to be gated too.
    With all switches off it returns None (the kernel then uses its
    neutral constants), so a registered-but-off extension is bit-identical
    to ms-eCPA.
    """

    def __init__(self, core=None, ext=None):
        # core: the parameter module holding the Peneloux arrays (default
        # ms_ecpa.parameters; the PR fork passes ms_ecpa_pr.parameters).
        # ext: the extensions module whose AqueousTerms type is returned.
        self._core = core
        self._ext = _ext if ext is None else ext

    def enabled(self):
        return _prm.any_on() or _prm.CO2X_MODE != 0

    # --- lnphi association scheme -----------------------------------------
    def association_scheme(self, T):
        return co2_scheme(T, self._core)

    # --- lnphi._aq_core_state / eos.residual_elv -------------------------
    def aqueous_terms(self, T, rho, x1w, x2w, x3w, xiw):
        if not _prm.any_on():
            return None
        epsr_on = _prm.HYDRATION_EPSR
        helm_on = _prm.HYDRATION_HELMHOLTZ
        if _prm.EPSR_PENELOUX_DIPOLE:
            r_pen = 1.0 / (1.0 + rho * np.sum(xiw * _pen_i(T, self._core)))
        else:
            r_pen = 1.0
        if _prm.HYDRATION_VPEN and (epsr_on or helm_on):
            if _prm.EPSR_PENELOUX_DIPOLE:
                r_hyd = r_pen
            else:
                r_hyd = 1.0 / (1.0 + rho * np.sum(xiw * _pen_i(T, self._core)))
        else:
            r_hyd = 1.0
        theta_full = None
        if epsr_on or helm_on:
            theta_full = theta_w_state(rho * r_hyd, x1w, xiw, T)
        if epsr_on:
            Th_w, Th_W, Th_S, Th_D = theta_full
        else:
            Th_w, Th_W, Th_S, Th_D = 1.0, 0.0, 0.0, 1.0
        if helm_on:
            Zion, lnPHI1ion, _ = aion_contributions(
                theta_full[0], theta_full[1], x1w, xiw)
            Zion = r_hyd * Zion
        else:
            Zion, lnPHI1ion = 0.0, 0.0
        VdThdV, NdThdN1 = theta_w_derivs(Th_w, Th_W, Th_S, Th_D, Th_W / x1w)
        VdThdV = r_hyd * VdThdV
        return self._ext.AqueousTerms(
            density_factor=r_pen, dipole_weight=Th_w,
            V_dw_dV=VdThdV, N_dw_dNw=NdThdN1,
            Z=Zion, lnphi=(lnPHI1ion, 0.0, 0.0))

    def extra_aqueous_seeds(self, Zw_liq):
        # The A^ion term pushes concentrated 2:1 brines (CaCl2 >= 4 m at
        # 298 K, 1 bar; the 5 m all-switches basin at Zw = 1.66 Zw_liq,
        # eps_r = 39.6, chi1w = 0.096) beyond the kernel's 1.4x rung.
        if _prm.HYDRATION_HELMHOLTZ:
            return (np.array([1.67 * Zw_liq, 39.0, 0.097]),
                    np.array([1.9 * Zw_liq, 36.0, 0.10]))
        return ()

    # --- scripts/total_mole_basis.py (colligative oracle) ----------------
    def colligative_dielectric(self, n, V, T):
        from . import colligative
        return colligative.dielectric(n, V, T)

    def colligative_helmholtz(self, n, V, T):
        from . import colligative
        return colligative.helmholtz(n, V, T)

    def colligative_cache_key(self):
        from . import colligative
        return colligative.cache_key()
