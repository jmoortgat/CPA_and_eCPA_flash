"""Transfer gases N2, H2, C2H6, C3H8 and O2: one definition for every model and engine.

The kernel carries three gas slots (H2O, CH4, CO2).  Another gas is evaluated by
re-binding the CH4 slot to it (Papers II/III).  This module is the only place that
says how:

* the gas's pure-component constants (b, a0, m from its critical point by the model's
  cubic: SRK by default, PR when the caller passes the PR rule) and its water kij(T) (published Papers II/III
  values in GASES; a model may pass its own kij, e.g. ms-eCPA+(PR));
* its ion energies: the model's CURRENT CH4-ion energies, transferred with the
  function-preserving rescale A * Tc(gas)/Tc(CH4) (B unchanged) and scaled per ion by
  the Setschenow factors s (N2: s = 1, a zero-parameter prediction); H2 uses the Coelho
  et al. (2025) quadratic U(T), exact at each T (A = 0, B = U(T)) on Na+/Cl-;
* the solve: the published feed ladder with the degenerate-split screen and the
  feed-independence probe (N2, C2H6, C3H8), and the published H2 solve with its
  near-dew rescue;
* the brine domain each parameterization was validated on.

Each gas can be used as published ("transfer") or with its kij(T) and s refitted
("refit"); that choice belongs to the caller, which passes kij / s overrides.

The same functions drive the Python kernel (``python_bound``) and a compiled engine
(``engine_rebind``).  The gas constant is the kernel's ``parameters.R``.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

TC_CH4 = 190.56
_EPS0 = 8.8541878128e-12

#: published Papers II/III transfer constants (Part II Table gas_params)
GASES = {
    "n2": dict(Tc=126.192, Pc=33.958e5, w=0.0372, M=0.0280134, pol=1.9360e-40,
               kij=(5.515920724673105, -3.9678652465461983, 0.46600393134295354),
               k23=0.0, s_nacl=1.0, s_k=None),
    "c2h6": dict(Tc=305.32, Pc=48.72e5, w=0.0995, M=0.0300690, pol=4.9736e-40,
                 kij=(-2.7028042470390554, 3.7321916675021534, -1.1386920590276022),
                 k23=0.0, s_nacl=0.7223609951437595, s_k=1.398339825543222),
    "c3h8": dict(Tc=369.83, Pc=42.48e5, w=0.1523, M=0.0440956, pol=6.9986e-40,
                 kij=(-2.7473904567896197, 3.496494020709693, -1.0463807662189775),
                 k23=0.0, s_nacl=0.8415058236550927, s_k=1.6755006862972093),
    "h2": dict(Tc=33.2, Pc=13.0e5, w=-0.220, M=0.002, pol=0.787e-30 * 4.0 * np.pi * _EPS0,
               kij=(-7.766171507123477, 12.307804628800731, -4.590647844067419),
               k23=0.1277343750000001, s_nacl=None, s_k=None),
    # O2 (Paper V).  Critical constants NIST Webbook; polarizability 1.562e-30 m3 (CRC)
    # in SI.  kij(T) fitted to the reliable salt-free O2 solubility of GasBrineBench v1.2
    # (params/published/ms_ecpa_plus/transfer_kij.json; this kij is the N2 value).  Ion
    # energies: the CH4 ones, Tc-rescaled, times ONE factor s for all six ions, fitted to
    # the reliable O2-NaCl solubility (182 points, AAD 23.4 -> 7.1 %); seawater and other
    # mixed brines are then a prediction (246 points, 13.9 %).
    "o2": dict(Tc=154.581, Pc=50.43e5, w=0.0222, M=0.0319988, pol=1.562e-30 * 4.0 * np.pi * _EPS0,
               kij=(5.515920724673105, -3.9678652465461983, 0.46600393134295354),
               k23=0.0, s_nacl=1.2373, s_k=None),
}
TRANSFER_GASES = tuple(GASES)

#: H2-ion energy (Coelho et al. 2025): shared Na+/Cl- quadratic in (1 - T/Talfa)
H2_DU_REF = 9992.893420263154      # J/mol at H2_TREF
H2_ALPHA_K = -9889.079908981199    # K
H2_TALFA = 364.4872690301035       # K
H2_TREF = 298.15                   # K

#: solve settings (published pilots)
Z_GAS_RETRIES = (0.05, 0.10, 0.02, 0.20, 0.30)
FEED_RTOL = 0.02
H2_Z_RETRIES = (0.05, 0.10, 0.02, 0.20, 0.30, 0.01, 0.003)
H2_FEED_RTOL = 0.005
H2_BETA_INTERIOR = 0.995


class Unsupported(ValueError):
    """Brine outside the domain the gas's parameterization was validated on."""


# ------------------------------------------------------------------- domain
def salt_domain(gas, mi):
    """(m_Na, m_K) after checking the validated brine domain: water for all four
    gases; single-salt NaCl for N2 and H2; NaCl or KCl for C2H6 and C3H8."""
    mi = np.asarray(mi, float)
    if mi.shape != (6,):
        raise Unsupported("mi must be the 6-ion molality vector")
    na, cl, k, ca, mg, so4 = mi
    if gas == "o2":
        # every ion: the transferred CH4-ion energies cover all six.  2 % tolerance: seawater
        # compositions given as the six major ions omit bicarbonate and the minor ions (0.5 %)
        if not abs(na + k + 2 * ca + 2 * mg - cl - 2 * so4) < 0.02 * max(1e-12, cl + 2 * so4):
            raise Unsupported("o2: charge-unbalanced brine")
        return float(na), float(k)
    if ca or mg or so4:
        raise Unsupported(f"{gas}: transfer parameterization covers water/NaCl"
                          + ("/KCl" if gas in ("c2h6", "c3h8") else "") + " only")
    if not abs(na + k - cl) < 1e-9 * max(1.0, cl):
        raise Unsupported(f"{gas}: charge-unbalanced NaCl/KCl brine")
    if k > 0 and gas in ("n2", "h2"):
        raise Unsupported(f"{gas}: transfer parameterization is NaCl-only")
    if na > 0 and k > 0:
        raise Unsupported(f"{gas}: mixed NaCl+KCl brines are outside the calibration")
    return float(na), float(k)


# ------------------------------------------------------------------ binding
def u_h2(T, R):
    """Coelho H2-ion energy U(T) [J/mol]."""
    return H2_DU_REF + H2_ALPHA_K * R * ((1.0 - T / H2_TALFA) ** 2
                                         - (1.0 - H2_TREF / H2_TALFA) ** 2)


def srk_abm(R, Tc, Pc, w):
    """(b, a0, m) of a gas from its critical point, SRK (Soave alpha)."""
    return (0.08664 * R * Tc / Pc, 0.42748 * R ** 2 * Tc ** 2 / Pc,
            0.480 + 1.574 * w - 0.176 * w ** 2)


def binding(gas, T, A_ch4, B_ch4, R, kij=None, s_nacl=None, s_k=None, abm=None):
    """Everything the CH4 slot must hold for ``gas`` at temperature T.

    A_ch4 / B_ch4: the model's current CH4-ion energies (6 ions).  kij, s_nacl, s_k:
    overrides of the published values (a refitted gas, or a model with its own kij).
    abm(R, Tc, Pc, w) -> (b, a0, m): the cubic's pure-component rule (default SRK; the
    PR model passes its own).
    Returns dict(scalars=..., A=..., B=..., wilson=(Tc, Pc_bar, w))."""
    p = GASES[gas]
    Tc, Pc, w = p["Tc"], p["Pc"], p["w"]
    k = tuple(p["kij"] if kij is None else kij)
    b_, a0_, m_ = (abm or srk_abm)(R, Tc, Pc, w)
    scalars = dict(Tc2=Tc, Pc2=Pc, w2=w, b2=b_, a02=a0_, c12=m_, Mh=p["M"], pol2=p["pol"],
                   Ak12=float(k[0]), Bk12=float(k[1]), Ck12=float(k[2]),
                   k23=p["k23"], S12A=0.0)
    if gas == "h2":
        U = u_h2(float(T), R)
        A = np.zeros(6)
        B = np.array([U, U, 0.0, 0.0, 0.0, 0.0])
    else:
        sn = p["s_nacl"] if s_nacl is None else float(s_nacl)
        sk = p["s_k"] if s_k is None else float(s_k)
        scale = np.ones(6)
        if gas == "n2":
            scale[0] = scale[1] = sn              # Na, Cl; others pure transfer
        else:
            scale[:] = sn                         # all ions (s_all), then K+ by s_K
            if sk is not None:
                scale[2] = sk
        A = np.asarray(A_ch4, float) * (Tc / TC_CH4) * scale
        B = np.asarray(B_ch4, float) * scale
    return dict(scalars=scalars, A=A, B=B, wilson=(Tc, Pc / 1e5, w))


# ------------------------------------------------------- Python kernel binding
_SLOT_NAMES = ("Tc2", "Pc2", "w2", "b2", "a02", "c12", "Mh", "pol2",
               "Ak12", "Bk12", "Ck12", "k23", "S12A")


def _namespaces():
    from . import eos, flash, lnphi, parameters
    return parameters, (parameters, lnphi, eos, flash), flash


@contextmanager
def python_bound(gas, T, kij=None, s_nacl=None, s_k=None, abm=None):
    """Re-bind the Python kernel's CH4 slot to ``gas`` for the duration of the block,
    from its CURRENT CH4-ion energies, and restore the slot exactly afterwards."""
    P, spaces, fl = _namespaces()
    saved = [{n: getattr(ns, n) for n in _SLOT_NAMES if hasattr(ns, n)} for ns in spaces]
    A0, B0 = P.A_U2i.copy(), P.B_U2i.copy()
    W0 = (float(fl._TC[1]), float(fl._PC_BAR[1]), float(fl._OMEGA[1]))
    b = binding(gas, T, A0, B0, P.R, kij, s_nacl, s_k, abm)
    try:
        for ns in spaces:
            for n, v in b["scalars"].items():
                if hasattr(ns, n):
                    setattr(ns, n, v)
        P.A_U2i[:] = b["A"]
        P.B_U2i[:] = b["B"]
        fl._TC[1], fl._PC_BAR[1], fl._OMEGA[1] = b["wilson"]
        yield
    finally:
        for ns, d in zip(spaces, saved):
            for n, v in d.items():
                setattr(ns, n, v)
        P.A_U2i[:] = A0
        P.B_U2i[:] = B0
        fl._TC[1], fl._PC_BAR[1], fl._OMEGA[1] = W0


def python_flash(T, P_bar, mi, zg):
    """One stability_flash feed on the Python kernel -> dict or None."""
    from .stability import stability_flash
    z = np.array([1.0 - zg, zg, 0.0])
    try:
        res = stability_flash(float(T), float(P_bar), z, np.asarray(mi, float))
    except Exception:
        return None
    fr = res.flash_result
    if res.phases != 2 or fr is None:
        return None
    return dict(x_aq=[float(v) for v in fr.x_aq], y_gas=[float(v) for v in fr.y_gas],
                beta=float(fr.beta), converged=bool(fr.converged))


# ------------------------------------------------------ compiled engine binding
def engine_rebind(eng, gas, T, R, kij=None, s_nacl=None, s_k=None, abm=None):
    """Re-bind a compiled engine's CH4 slot to ``gas`` from the engine's current
    CH4-ion energies.  Returns a restore() callable that puts the slot back."""
    names = _SLOT_NAMES + ("A_U2i", "B_U2i", "omega_wilson")
    saved = {n: np.array(eng.get_param(n), float) for n in names}
    b = binding(gas, T, saved["A_U2i"], saved["B_U2i"], R, kij, s_nacl, s_k, abm)
    for n, v in b["scalars"].items():
        eng.set_param(n, np.atleast_1d(float(v)))
    eng.set_param("A_U2i", b["A"])
    eng.set_param("B_U2i", b["B"])
    om = saved["omega_wilson"].copy()
    om[1] = b["wilson"][2]
    eng.set_param("omega_wilson", om)

    def restore():
        for n, v in saved.items():
            eng.set_param(n, v)
    return restore


def engine_flash(eng):
    """flash(T, P_bar, mi, zg) on a compiled engine -> dict or None."""
    def flash(T, P_bar, mi, zg):
        z = np.array([1.0 - zg, zg, 0.0])
        try:
            r = eng.stability_flash(float(T), float(P_bar), z, np.asarray(mi, float))
        except Exception:
            return None
        if r["rc"] != 0 or r["phases"] != 2 or not r["has_flash"]:
            return None
        f = r["flash"]
        return dict(x_aq=list(f["x_aq"]), y_gas=list(f["y_gas"]), beta=float(f["beta"]),
                    converged=bool(f["converged"]))
    return flash


# -------------------------------------------------------------------- solves
def solve(gas, T, P_bar, mi, flash, Mw):
    """(molality [mol/kg water], y_H2O) of the accepted split, or None.

    ``flash(T, P_bar, mi, zg)`` must already see the gas bound in the CH4 slot."""
    if gas == "h2":
        return _solve_h2(T, P_bar, mi, flash, Mw)

    def one(zg):
        f = flash(T, P_bar, mi, zg)
        if f is None or not f["converged"]:
            return None
        x1w, x2w = f["x_aq"][0], f["x_aq"][1]
        if not (x1w > 0.0 and np.isfinite(x2w) and x2w > 0.0):
            return None
        if abs(x2w / (x1w + x2w) - zg) < 1e-3 * zg:
            return None                      # feed-ratio-preserving fake split
        return x2w / (x1w * Mw), f["y_gas"][0]

    primary = None
    for i, zg in enumerate(Z_GAS_RETRIES):
        got = one(zg)
        if got is not None:
            primary, rest = (zg, *got), Z_GAS_RETRIES[i + 1:]
            break
    if primary is None:
        return None
    zg0, m0, y0 = primary
    for zg in sorted(rest, key=lambda z: -abs(np.log(z / zg0))):
        got = one(zg)
        if got is not None:
            return (m0, y0) if abs(got[0] / m0 - 1.0) <= FEED_RTOL else None
    return None                              # no second feed: cannot verify


def _solve_h2(T, P_bar, mi, flash, Mw):
    """Published H2 solve: two feeds must agree with interior beta; otherwise the
    near-dew rescue (probes at 0.95 and 0.99 of the gas-phase H2 fraction,
    extrapolated to the dew point)."""
    def once(zg):
        f = flash(T, P_bar, mi, zg)
        if f is None:
            return None
        return (f["x_aq"][0], f["x_aq"][1], f["y_gas"][0], f["y_gas"][1], f["beta"])

    probes = []
    for zg in H2_Z_RETRIES:
        r = once(zg)
        if r is not None:
            probes.append(r)
        if len(probes) == 2:
            break
    if not probes:
        return None
    if (len(probes) == 2 and probes[0][4] < H2_BETA_INTERIOR
            and probes[1][4] < H2_BETA_INTERIOR
            and abs(probes[0][1] / probes[1][1] - 1.0) < H2_FEED_RTOL):
        x1w, x2w, y_w, _, _ = probes[0]
        return x2w / (x1w * Mw), y_w
    y_est = probes[0][3]
    r1, r2 = once(0.95 * y_est), once(0.99 * y_est)
    if r1 is not None and r2 is not None:
        d1, d2 = r1[3] - 0.95 * y_est, r2[3] - 0.99 * y_est
        if abs(d1 - d2) > 1e-12:
            w = d2 / (d1 - d2)
            x2w = r2[1] + (r2[1] - r1[1]) * w
            y_w = r2[2] + (r2[2] - r1[2]) * w
        else:
            x2w, y_w = r2[1], r2[2]
        return x2w / (r2[0] * Mw), y_w
    if r1 is not None or r2 is not None:
        x1w, x2w, y_w, _, _ = r2 if r2 is not None else r1
        return x2w / (x1w * Mw), y_w
    return None


def evaluate_python(gas, T, P_bar, mi, kij=None, s_nacl=None, s_k=None, abm=None):
    """(molality, y_H2O) on the Python kernel at its current parameters.  Raises
    Unsupported outside the brine domain, RuntimeError when unsolved."""
    from . import parameters as P
    m_na, _ = salt_domain(gas, mi)
    mi_s = np.array([m_na, m_na, 0, 0, 0, 0.0]) if gas == "h2" else np.asarray(mi, float)
    with python_bound(gas, T, kij, s_nacl, s_k, abm):
        got = solve(gas, T, P_bar, mi_s, python_flash, P.Mw)
    if got is None or not (np.isfinite(got[0]) and got[0] > 0):
        raise RuntimeError(f"{gas} transfer flash unsolved at T={T} K, P={P_bar} bar")
    return float(got[0]), float(got[1])


def evaluate_engine(eng, gas, T, P_bar, mi, R, Mw, kij=None, s_nacl=None, s_k=None, abm=None):
    """(molality, y_H2O) on a compiled engine at its current parameters."""
    m_na, _ = salt_domain(gas, mi)
    mi_s = np.array([m_na, m_na, 0, 0, 0, 0.0]) if gas == "h2" else np.asarray(mi, float)
    restore = engine_rebind(eng, gas, T, R, kij, s_nacl, s_k, abm)
    try:
        got = solve(gas, T, P_bar, mi_s, engine_flash(eng), Mw)
    finally:
        restore()
    if got is None or not (np.isfinite(got[0]) and got[0] > 0):
        raise RuntimeError(f"{gas} transfer flash unsolved at T={T} K, P={P_bar} bar")
    return float(got[0]), float(got[1])
