"""Pure CO2: density, isobaric heat capacity and Joule-Thomson coefficient of
ms-eCPA+ (SRK) and ms-eCPA+(PR) against the Span-Wagner (1996) reference
equation of state (CoolProp 'CO2').

Model side (pure CO2 has no association in either model, so this tests the
cubic term with each model's pure-CO2 parameters):
  V      = Z R T / P                                 (per mol)
  dV/dT  exact, twophase_exact.exact_derivs
  H^R    = -R T^2 (d ln phi / dT)_P                  exact first derivative
  Cp     = Cp0(T) + (dH^R/dT)_P                      Cp0 from Span-Wagner's ideal
                                                     part (common to both models);
                                                     central difference, h = HT
  mu_JT  = (T dV/dT - V) / Cp
Root: the model's root of lowest Gibbs energy (vapour seed Z=1 and dense seed
Z=1.5 B); a state is scored only if the model and Span-Wagner are on the same
side of saturation (T < Tc) -- the grid avoids the saturation line itself.
Usage: python pure_co2_sw.py {srk|pr} OUT.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

MODEL, OUT = sys.argv[1], Path(sys.argv[2])
sys.argv = [sys.argv[0], MODEL, "/dev/null"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twophase_exact as X  # noqa: E402

import CoolProp.CoolProp as CP  # noqa: E402

W = X.W
RG = W.RG
HT = 0.1
Y = np.array([0.0, 0.0, 1.0])
MCO2 = CP.PropsSI("M", "CO2")                       # kg/mol
TC, PC = CP.PropsSI("Tcrit", "CO2"), CP.PropsSI("pcrit", "CO2")
RHOC = CP.PropsSI("rhomolar_critical", "CO2")        # mol/m3


def root(T, p):
    """(v, lnphi_CO2) of the lowest-G stable root at T [K], p [bar]."""
    cands = []
    for zi in (1.0, None):
        if zi is None:
            L = X.L
            B = L.b3 * p * 1e5 / (L.R * T)
            zi = 1.5 * B
        lp, v = W.E.lnphi_gas(Y, T, p * 1e5, Z_init=zi, chi_init=0.99)
        if np.all(np.isfinite(lp)):
            cands.append((lp[2], np.asarray(v, float)))
    return min(cands, key=lambda c: c[0])[1]


def model_state(T, p):
    v = root(T, p)
    D = X.exact_derivs("gas", Y.copy(), None, T, p, v, [2])
    V, VT = float(D["Vn"][0]), float(D["VT"])          # m3/mol, m3/(mol K)
    return v, V, VT, float(D["LT"][0])


def hres(T, p):
    return -RG * T * T * model_state(T, p)[3]


def main():
    t0 = time.time()
    rows = []
    Ts = [280.0, 300.0, 310.0, 320.0, 340.0, 360.0, 380.0, 400.0, 425.0, 450.0, 473.15]
    Ps = np.geomspace(10.0, 600.0, 25)
    for T in Ts:
        for p in Ps:
            P = p * 1e5
            if T < TC:
                psat = CP.PropsSI("P", "T", T, "Q", 0, "CO2")
                if abs(P - psat) / psat < 0.15:          # keep away from saturation
                    continue
            try:
                v, V, VT, _ = model_state(T, p)
                cpr = (hres(T + HT, p) - hres(T - HT, p)) / (2 * HT)
            except Exception as e:  # noqa: BLE001
                rows.append(dict(T=T, p=float(p), fail=str(e)[:80]))
                continue
            rho_sw = CP.PropsSI("Dmolar", "T", T, "P", P, "CO2")
            cp_sw = CP.PropsSI("Cpmolar", "T", T, "P", P, "CO2")
            cp0 = CP.PropsSI("Cp0molar", "T", T, "P", P, "CO2")
            mu_sw = CP.PropsSI("d(T)/d(P)|Hmass", "T", T, "P", P, "CO2") * 1e6   # K/MPa
            cp = cp0 + cpr
            mu = (T * VT - V) / cp * 1e6
            dense_sw = rho_sw > RHOC                          # denser than critical
            dense_m = 1.0 / V > RHOC
            rows.append(dict(T=T, p=float(p), Z=float(v[0]),
                             rho=1.0 / V * MCO2, rho_sw=rho_sw * MCO2,
                             cp=cp, cp_sw=cp_sw, cp0=cp0, mu=mu, mu_sw=mu_sw,
                             same_phase=bool(T >= TC or dense_sw == dense_m),
                             dense=bool(dense_sw)))
        print(MODEL, T, f"{time.time() - t0:.0f}s", flush=True)
    # step check at a few states
    chk = []
    for T, p in ((320.0, 100.0), (400.0, 300.0), (300.0, 30.0)):
        a = (hres(T + HT, p) - hres(T - HT, p)) / (2 * HT)
        b = (hres(T + 2 * HT, p) - hres(T - 2 * HT, p)) / (4 * HT)
        chk.append(dict(T=T, p=p, rel=abs(a - b) / abs(a)))
    OUT.write_text(json.dumps(dict(model=MODEL, Tc=TC, Pc=PC, rows=rows, step_check=chk,
                                   provenance=X.W.MB.provenance())))
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
