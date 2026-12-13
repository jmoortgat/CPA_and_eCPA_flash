"""Report-only validation blocks for the Paper IV refit (never fitted).

* dh_sol   Koschel (2006) enthalpy of CO2 dissolution, 22 GasBrineBench
           points: Delta H = -R T^2 d/dT [ln phi_CO2^aq - ln phi_CO2^pure]
           at fixed P, salt-free x' = (1 - xc, 0, xc) converted to true mole
           fractions with the ions (as the flash), xc = 1e-4, central difference
           dT = 0.2 K (the route behind the Paper IV figure). Scored as mean
           absolute deviation in kJ/mol (and bias).
* tr_<gas> transfer tests on GasBrineBench brine solubility (molality basis):
           the CH4 slot is re-bound to the gas, as the Papers II/III pilots
           do (and the gas-brine EoS benchmark's ms-eCPA entrant), but on the CURRENT (fitted) CH4-ion
           energies, which is what Paper IV Sec. 6 describes:
             n2    A_U2i * Tc(N2)/Tc(CH4), B_U2i unchanged, s = 1
                   (zero-parameter prediction); kij from n2_results fitB
             h2    Coelho et al. (2025) verbatim (quadratic U(T) exact per
                   point via A = 0, B = U(T), Na/Cl only)
             c3h8  A*Tc ratio*s_NaCl, B*s_NaCl, K+ with s_K (Setschenow)
             c2h6  same rule with its own s values -- GasBrineBench v1.1.1
                   has no C2H6 brine rows, so nothing to score
             o2    no O2 parameterization exists in any of the papers:
                   counted, not scored
           Brine domain as in Papers II/III: NaCl only for N2/H2, NaCl or KCl
           for C3H8; rows outside are counted as unsupported.
           Solve: feed ladder (0.05, 0.10, 0.02, 0.20, 0.30), accepted only
           if a second feed reproduces the molality within 2 % (the pilots'
           feed-independence probe). The H2 pilot's near-dew rescue is NOT
           reproduced; unsolved H2 rows are reported as such.
* val_*    GasBrineBench test-only rows as validation: CO2 mixed brines,
           CO2/CH4 single-salt test-only rows, CO2 brine y_H2O.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import copy

from ms_ecpa import transfer as _TR
from ms_ecpa.parameters import R as R_J      # the kernel's R (exact SI value)
from ms_ecpa.parameters import Mw              # kg/mol, as in the flash closure

XC_DILUTE = 1e-4
DT_FD = 0.2
LADDER = _TR.Z_GAS_RETRIES
FEED_RTOL = _TR.FEED_RTOL
IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
TC_CH4 = _TR.TC_CH4
#: the transfer-gas table of ms_ecpa.transfer, COPIED: refit_iv may replace a gas's kij
#: for one run, which must not change the shared table
GAS = copy.deepcopy(_TR.GASES)


def _u_h2(T):
    return _TR.u_h2(T, R_J)


# ---------------------------------------------------------------- data
def build(root):
    """Validation blocks from a GasBrineBench checkout (dict of frames)."""
    data = root / "data"
    sol = pd.read_csv(data / "solubility.csv")
    yh = pd.read_csv(data / "y_h2o.csv")
    dh = pd.read_csv(data / "dh_sol.csv")
    B = {}
    B["dh_sol"] = dh.reset_index(drop=True)
    salt = sol[IONS].fillna(0.0).abs().sum(axis=1) > 0
    nion = (sol[IONS].fillna(0.0) > 0).sum(axis=1)
    ok = ~sol["quality"].eq("U") & ~sol["tag"].eq("lle-regime")
    for g in ("n2", "h2", "c2h6", "c3h8", "o2"):
        B[f"tr_{g}"] = sol[ok & salt & (sol["gas"] == g)
                           & (sol["property"] == "solubility_molality")]
    to = ok & salt & sol["tag"].eq("test-only")
    co2 = to & (sol["gas"] == "co2") & (sol["property"] == "xc_saltfree")
    B["val_co2_mixed"] = sol[co2 & (nion > 2)]
    B["val_co2_single"] = sol[co2 & (nion <= 2)]
    ch4 = to & (sol["gas"] == "ch4") & (sol["property"] == "solubility_molality")
    B["val_ch4_mixed"] = sol[ch4 & (nion > 2)]
    B["val_ch4_single"] = sol[ch4 & (nion <= 2)]
    ysalt = yh[IONS].fillna(0.0).abs().sum(axis=1) > 0
    yok = ~yh["quality"].eq("U") & yh["tag"].eq("test-only") & ysalt
    B["val_co2_yh2o"] = yh[yok & (yh["gas"] == "co2")]
    B["val_ch4_yh2o"] = yh[yok & (yh["gas"] == "ch4")]
    out = {}
    for k, d in B.items():
        d = d.reset_index(drop=True).copy()
        d["source_group"] = d["source"].astype(str).str.replace(
            r"\s*/.*$", "", regex=True).str.strip()
        out[k] = d
    return out


BLOCKS = ("dh_sol", "tr_n2", "tr_h2", "tr_c2h6", "tr_c3h8", "tr_o2",
          "val_co2_mixed", "val_co2_single", "val_ch4_mixed", "val_ch4_single",
          "val_co2_yh2o", "val_ch4_yh2o")
ABS_BLOCKS = ("dh_sol",)


# ------------------------------------------------------------ kernels
def dh_sol(eng, T, P_bar, mi, xc=XC_DILUTE, dT=DT_FD):
    # lnphi_aq takes the TRUE aqueous mole fractions (ions included), as the flash passes
    # them: salt-free (1 - xc, 0, xc) -> x1w = x'/(1 + Mw m_tot x'), gas scaled by
    # 1 - Mw m_tot x1w.  Until 2026-10-26 the salt-free vector was passed with mi, which
    # changes Delta H in brine by up to 0.44 kJ/mol at 3 mol/kg (salt-free values unchanged).
    P = P_bar * 1e5
    m_tot = float(np.sum(mi))
    x1w = (1.0 - xc) / (1.0 + Mw * m_tot * (1.0 - xc))
    x = np.array([x1w, 0.0, xc * (1.0 - Mw * m_tot * x1w)])
    y = np.array([0.0, 0.0, 1.0])
    d_aq = (eng.lnphi_aq(x, mi, T + dT, P)[0][2]
            - eng.lnphi_aq(x, mi, T - dT, P)[0][2]) / (2 * dT)
    d_g = (eng.lnphi_gas(y, T + dT, P)[0][2]
           - eng.lnphi_gas(y, T - dT, P)[0][2]) / (2 * dT)
    return float(-R_J * T * T * (d_aq - d_g) / 1000.0)


def _set(eng, name, v):
    eng.set_param(name, np.atleast_1d(np.asarray(v, float)))


#: "srk" (default) or "pr": which cubic's a0/b/m the re-bound slot gets.
#: Set by refit_iv.set_cubic, with PR_PARAMS = ms_ecpa_pr.parameters.
CUBIC = "srk"
PR_PARAMS = None


def _cubic_abm(R, Tc, Pc, w):
    if CUBIC == "pr":
        Q = PR_PARAMS
        return (Q.OMEGA_B * R * Tc / Pc, Q.OMEGA_A * R ** 2 * Tc ** 2 / Pc,
                Q.pr_m(w))
    return (0.08664 * R * Tc / Pc, 0.42748 * R ** 2 * Tc ** 2 / Pc,
            0.480 + 1.574 * w - 0.176 * w ** 2)


def rebind_gas(eng, gas, T, A2, B2, R, Tc1):
    """Re-bind the engine's CH4 slot to ``gas`` (ms_ecpa.transfer.binding; A2/B2: the
    current CH4-ion energies; kij from this module's GAS table).  Tc1 is unused (kept
    for the call signature)."""
    b = _TR.binding(gas, T, A2, B2, R, kij=GAS[gas]["kij"], abm=_cubic_abm)
    for k, v in b["scalars"].items():
        eng.set_param(k, np.atleast_1d(float(v)))
    eng.set_param("A_U2i", b["A"])
    eng.set_param("B_U2i", b["B"])
    om = np.array(eng.get_param("omega_wilson"), float)
    om[1] = b["wilson"][2]
    eng.set_param("omega_wilson", om)


def supported(gas, mi):
    if gas not in _TR.GASES:
        return False
    try:
        _TR.salt_domain(gas, mi)
        return True
    except _TR.Unsupported:
        return False


def transfer_molality(eng, T, P, mi, Mw, gas=None):
    """Molality of the gas already bound in the CH4 slot (published solve of
    ms_ecpa.transfer; pass ``gas`` so that H2 gets its own solve)."""
    got = _TR.solve(gas or "n2", T, P, mi, _TR.engine_flash(eng), Mw)
    return float("nan") if got is None else float(got[0])

