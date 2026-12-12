#!/usr/bin/env python3
"""Fortran-engine probe. usage: fprobe.py TOOLS_DIR LIB PARFILE out.json [--plus]

--plus: the engine is the ms-eCPA+ build; install the hydration layer
before loading the parfile (ms_ecpa_plus.fortran.PlusEngine)."""
import json, sys, math
from pathlib import Path
import numpy as np
tools, lib, parfile, out = sys.argv[1:5]
plus = "--plus" in sys.argv
sys.path.insert(0, tools)
if plus:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from ms_ecpa_plus.fortran import PlusEngine
    eng = PlusEngine(libpath=lib, parfile=parfile)
else:
    from ecpa_ctypes import Engine
    eng = Engine(libpath=lib, parfile=parfile)
R = lambda v: repr(float(v))
SALTS = {"none": [0]*6, "NaCl1": [1, 1, 0, 0, 0, 0], "NaCl4": [4, 4, 0, 0, 0, 0],
         "NaCl6": [6, 6, 0, 0, 0, 0], "KCl3": [0, 3, 3, 0, 0, 0],
         "CaCl2_3": [0, 6, 0, 3, 0, 0], "MgCl2_2": [0, 4, 0, 0, 2, 0],
         "Na2SO4_1.5": [3, 0, 0, 0, 0, 1.5], "mixed": [2, 3, 0.5, 0.25, 0.25, 0.5]}
Mw = eng.get_param("Mw")[0]
def g(f):
    try:
        return f()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:100]}"}
o = {}
rows = []
for sn, mi in SALTS.items():
    mi = np.array(mi, float)
    for T in (298.15, 373.15, 423.15):
        for Pb in (1.0, 100.0, 400.0):
            for xg in ((0.0, 0.0), (0.0, 0.002), (0.001, 0.0), (0.0005, 0.01)):
                x = (1 - sum(xg)) / (1 + Mw * mi.sum())
                rows.append(dict(salt=sn, T=T, P=Pb, xg=xg, r=g(lambda: [R(v) for v in eng.lnphi_aq(np.array([x, xg[0], xg[1]]), mi, T, Pb * 1e5)[0]])))
o["lnphi_aq"] = rows
rows = []
for T in (298.15, 373.15, 423.15):
    for Pb in (1.0, 100.0, 400.0):
        for y in ((0.01, 0.99, 0.0), (0.02, 0.0, 0.98), (0.01, 0.5, 0.49)):
            rows.append(dict(T=T, P=Pb, y=y, r=g(lambda: [R(v) for v in eng.lnphi_gas(np.array(y), T, Pb * 1e5)[0]])))
o["lnphi_gas"] = rows
rows = []
for sn, mi in SALTS.items():
    for gas, z in (("co2", (0.9, 0, 0.1)), ("ch4", (0.9, 0.1, 0)), ("mix", (0.9, 0.05, 0.05))):
        for T in (323.15, 373.15):
            for Pb in (10.0, 100.0, 300.0):
                def run():
                    r = eng.stability_flash(T, Pb, np.array(z, float), np.array(mi, float), salinity_convention="as-aqueous")
                    d = {"phases": int(r["phases"]), "route": int(r.get("route", -9))}
                    f = r.get("flash") if r.get("has_flash") else None
                    if f:
                        for k in ("beta", "Z_aq", "Z_gas", "eps_r"):
                            d[k] = R(f[k])
                        for k in ("x_aq", "y_gas"):
                            d[k] = [R(v) for v in f[k]]
                        d["conv"] = bool(f.get("converged"))
                    return d
                rows.append(dict(salt=sn, gas=gas, T=T, P=Pb, r=g(run)))
o["flash"] = rows
rows = []
for sn, mi in SALTS.items():
    if sn == "none":
        continue
    for T in (298.15, 348.15, 398.15, 448.15):
        for Pb in (1.0, 200.0, 600.0):
            rows.append(dict(salt=sn, T=T, P=Pb, r=g(lambda: R(eng.rho_brine(T, Pb, np.array(mi, float))[0]))))
o["rho"] = rows
try:
    from CoolProp.CoolProp import PropsSI
except ImportError:
    # p0 only anchors the Brent bracket; without CoolProp use the
    # IAPWS-95 auxiliary equation (Wagner-Pruss 2002, Eq. 2.5).
    def PropsSI(_o, _t, T, _q, _x, _f):
        Tc, pc = 647.096, 22.064e6
        tau = 1.0 - T / Tc
        a = (-7.85951783, 1.84408259, -11.7866497, 22.6807411, -15.9618719, 1.80122502)
        e = (1.0, 1.5, 3.0, 3.5, 4.0, 7.5)
        return pc * math.exp((Tc / T) * sum(ai * tau ** ei for ai, ei in zip(a, e)))
rows = []
for T in (323.15, 373.15, 423.15, 473.15):
    p0 = PropsSI("P", "T", T, "Q", 0, "Water")
    for m in (0.0, 1.0, 3.0, 6.0):
        rows.append(dict(T=T, m=m, r=g(lambda: R(eng.psat_brine(T, m, p0)))))
o["psat"] = rows
rows = []
for salt in ("NaCl", "KCl", "CaCl2", "MgCl2", "Na2SO4"):
    for T in (298.15, 373.15):
        for m in (0.1, 1.0, 3.0):
            def run():
                import importlib
                n = {"NaCl": [55.5084, m, m, 0, 0, 0, 0], "KCl": [55.5084, 0, m, m, 0, 0, 0],
                     "CaCl2": [55.5084, 0, 2*m, 0, m, 0, 0], "MgCl2": [55.5084, 0, 2*m, 0, 0, m, 0],
                     "Na2SO4": [55.5084, 2*m, 0, 0, 0, 0, m]}[salt]
                lnf, V = eng.ln_f_w(np.array(n, float), T, 1e5)
                return {"lnf": R(lnf), "V": R(V), "A": R(eng.a_res(np.array(n, float), V, T)),
                        "phi": R(eng.phi_osm(salt, m, T, 1e5))}
            rows.append(dict(salt=salt, T=T, m=m, r=g(run)))
o["colligative"] = rows
Path(out).write_text(json.dumps(o, indent=0))
print("wrote", out)
