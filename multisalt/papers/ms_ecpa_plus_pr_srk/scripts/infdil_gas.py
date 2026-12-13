"""Partial molar volume and heat capacity of CO2 and CH4 at infinite
dilution in water: ms-eCPA+ (SRK) and ms-eCPA+(PR) against the dilute-
solution measurements of Hnedkovsky, Majer and Wood (1996, volumes) and
Hnedkovsky and Wood (1997, heat capacities), as tabulated in the CHNOSZ
package (data/HWM96_V.csv, data/HW97_Cp.csv). Points above T_MAX are not
used (near-critical water).

Model, trace gas (x_g = XG) in pure water, single liquid phase:
  vbar_g       exact (twophase_exact.exact_derivs)
  hbar_g - h_g^ig = -R T^2 (d ln phihat_g / dT)_{P,x}     exact
  Cpbar_g      = Cp_g^ig(T) + d/dT (hbar_g - h_g^ig)       central difference, HT
Cp_g^ig from the reference equations in CoolProp (Span-Wagner CO2,
Setzmann-Wagner CH4); it is common to both models.
Usage: python infdil_gas.py {srk|pr} OUT.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODEL, OUT = sys.argv[1], Path(sys.argv[2])
sys.argv = [sys.argv[0], MODEL, "/dev/null"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twophase_exact as X  # noqa: E402
import CoolProp.CoolProp as CP  # noqa: E402

W = X.W
RG = W.RG
DATA = Path(__file__).resolve().parents[1] / "data"
T_MAX = 580.0
XG = 1e-6
HT = 0.1
SLOT = {"CO2": 2, "CH4": 1}
CPNAME = {"CO2": "CO2", "CH4": "Methane"}
#: pressure [bar] of the volume curves in the figure (CO2 volumes were measured
#: at 0.1, 20 and 35 MPa, CH4 volumes at 28 MPa)
VPB = {"CO2": 200.0, "CH4": 280.0}


def state(gas, T, p, xg=XG):
    k = SLOT[gas]
    n = np.zeros(3); n[0] = 1.0 - xg; n[k] = xg
    nion = np.zeros(6)
    lp, v, _ = W.E.lnphi_aq(n / n.sum(), np.zeros(6), T, p * 1e5)
    D = X.exact_derivs("aq", n, nion, T, p, np.asarray(v, float), [0, k])
    return float(D["Vn"][1]), float(D["LT"][1])


def hres(gas, T, p):
    return -RG * T * T * state(gas, T, p)[1]


def main():
    rows = []
    for kind, f in (("V", "HWM96_V.csv"), ("Cp", "HW97_Cp.csv")):
        d = pd.read_csv(DATA / f)
        d = d[d.species.isin(SLOT) & (d["T"] <= T_MAX)]
        for r in d.itertuples():
            T, p = float(r.T), float(r.P) * 10.0         # MPa -> bar
            if kind == "V":
                val = state(r.species, T, p)[0] * 1e6          # cm3/mol
                exp = float(r.V)
            else:
                cpr = (hres(r.species, T + HT, p) - hres(r.species, T - HT, p)) / (2 * HT)
                cp0 = CP.PropsSI("Cp0molar", "T", T, "P", 1e5, CPNAME[r.species])
                val, exp = cp0 + cpr, float(r.Cp)
            rows.append(dict(kind=kind, gas=r.species, T=T, P_MPa=float(r.P), model=val, exp=exp))
    # numerical checks: trace amount and temperature step
    chk = []
    for gas in SLOT:
        a = state(gas, 373.15, 280.0)[0]
        b = state(gas, 373.15, 280.0, xg=1e-7)[0]
        c1 = (hres(gas, 373.15 + HT, 280.0) - hres(gas, 373.15 - HT, 280.0)) / (2 * HT)
        c2 = (hres(gas, 373.15 + 2 * HT, 280.0) - hres(gas, 373.15 - 2 * HT, 280.0)) / (4 * HT)
        chk.append(dict(gas=gas, v_xg=abs(a - b) / abs(a), cp_step=abs(c1 - c2) / abs(c1)))
    # curves for the figure: volume at VPB, heat capacity at 28 MPa
    curves = {}
    for gas in SLOT:
        Ts = np.linspace(300.0, 575.0, 34)
        vv, cc = [], []
        for T in Ts:
            vv.append(state(gas, T, VPB[gas])[0] * 1e6)
            cpr = (hres(gas, T + HT, 280.0) - hres(gas, T - HT, 280.0)) / (2 * HT)
            cc.append(CP.PropsSI("Cp0molar", "T", T, "P", 1e5, CPNAME[gas]) + cpr)
        curves[gas] = dict(T=Ts.tolist(), V=vv, Cp=cc, V_P_MPa=VPB[gas] / 10.0)
    OUT.write_text(json.dumps(dict(model=MODEL, rows=rows, checks=chk, curves=curves,
                                   provenance=X.W.MB.provenance())))
    print("done", len(rows))


if __name__ == "__main__":
    main()
