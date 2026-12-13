"""Osmotic coefficients of CaCl2 and MgCl2 brines with ms-eCPA+ (SRK) or ms-eCPA+(PR), final
all-data parameters, and the term-by-term decomposition of ln a_w (R2.5, R2.6).

usage: python3 phi_scan.py {srk|pr} OUT.json      (one model per process)
-> ../results_cache/phi_scan_<model>.json

phi = -N_W [ln f_w(brine) - ln f_w(water)] / (nu m), N_W = 55.5084 mol/kg.
ln f_w = ln(n_w R T / V) + d(A^r/RT)/dn_w|T,V.  The decomposition splits the derivative into the
terms of A^r (cubic, association, Debye-Hueckel, Born, hydration A^ion); "ideal" is the
ln(n_w R T / V) difference (brine volume against water volume).  The sum of the parts equals
phi of the compiled engine (checked and stored).
Data compared: GasBrineBench v1.2.0 (a2ed9a7) phi_osm (PitzerMayorga1973 Pitzer-equation values, fit-only;
ROBINSON(1968)), and psat_ratio (water activity) of LUO(2021) and SAKO(1985) converted to phi.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gbb12  # noqa: E402
import model_bind as MB  # noqa: E402

MODEL, OUT = sys.argv[1], Path(sys.argv[2])
MW = 0.0180153
N_W = 55.5084
SALT_IDX = {"CaCl2": 3, "MgCl2": 4}

ent, eng = MB.bind(MODEL)
from ms_ecpa_plus import colligative as C  # noqa: E402
if MODEL == "pr":
    C.set_cubic("pr")
t = C.tmb()


def mi6(salt, m):
    v = np.zeros(6)
    v[1] = 2 * m
    v[SALT_IDX[salt]] = m
    return v


def gbb(name):
    return pd.read_csv(gbb12.DATA_DIR / f"{name}.csv", low_memory=False)


def decomp(salt, m, T, Pp):
    """phi and its parts (dict)."""
    nb = t.n_vec(salt, m)
    nw = t.n_vec(salt, 0.0)
    db = t.ln_f_w(nb, T, Pp, basis="total", parts=True)
    dw = t.ln_f_w(nw, T, Pp, basis="total", parts=True)
    out = {}
    for k in ("ideal", "srk", "assoc", "dh", "born", "ext", "lnf"):
        out[k] = float(-N_W * (db.get(k, 0.0) - dw.get(k, 0.0)) / (t.NU[salt] * m))
    out["phi"] = out.pop("lnf")
    return out


def law_off():
    """Context: Born-radius law of Ca/Mg switched off (constant radius) in the Python route."""
    class _C:
        def __enter__(self):
            self.b1 = np.array(t.P.born_b1, float)
            self.b2 = np.array(t.P.born_b2, float)
            t.P.born_b1[:] = 0.0
            t.P.born_b2[:] = 0.0
            t._PURE_CACHE.clear()

        def __exit__(self, *a):
            t.P.born_b1[:] = self.b1
            t.P.born_b2[:] = self.b2
            t._PURE_CACHE.clear()
    return _C()


res = dict(provenance=MB.provenance(), model=MODEL)

# A) 298.15 K, 1 bar, molality scan with decomposition
grid = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
res["scan298"] = {}
for salt in SALT_IDX:
    rows = []
    for m in grid:
        d = decomp(salt, m, 298.15, 1e5)
        try:
            d["phi_engine"] = ent.phi_osm(298.15, 1.0, mi6(salt, m))
        except Exception as e:  # noqa: BLE001
            d["phi_engine"] = float("nan")
        d["m"] = m
        rows.append(d)
    res["scan298"][salt] = rows
    print(salt, [(r["m"], round(r["phi"], 3), round(r["phi_engine"], 3)) for r in rows], flush=True)

# B) data points: 298 K phi (PitzerMayorga, ROBINSON, RARD) and a_w of LUO(2021) / SAKO(1985)
phi = gbb("phi_osm")
aw = gbb("psat_ratio")
pts = []
for salt, i in SALT_IDX.items():
    col = ["m_Ca", "m_Mg"][i - 3]
    other = [c for c in ("m_Na", "m_K", "m_SO4", "m_Ca", "m_Mg") if c != col]
    p = phi[(phi[col] > 0) & (phi[other].sum(axis=1) == 0) & (phi.T_K < 300)]
    for r in p.itertuples():
        pts.append(dict(salt=salt, kind="phi", source=r.source, T=r.T_K, m=getattr(r, col),
                        value=r.value, P_bar=1.0))
    a = aw[(aw[col] > 0) & (aw[other].sum(axis=1) == 0) & (aw.T_K < 375)]
    for r in a.itertuples():
        m = getattr(r, col)
        pts.append(dict(salt=salt, kind="aw", source=r.source, T=r.T_K, m=m, aw=r.value,
                        value=-np.log(r.value) / (3 * m * MW), P_bar=2.0 if r.T_K > 370 else 1.0))
for q in pts:
    try:
        q["pred"] = ent.phi_osm(q["T"], q["P_bar"], mi6(q["salt"], q["m"]))
    except Exception:  # noqa: BLE001
        q["pred"] = float("nan")
res["points"] = pts
print("points", len(pts), flush=True)

# C) 473.15 K (20 bar), decomposition with the Born-radius law and with a constant radius
res["scan473"] = {}
for salt in SALT_IDX:
    rows = []
    for m in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
        d = decomp(salt, m, 473.15, 20e5)
        d["phi_engine"] = ent.phi_osm(473.15, 20.0, mi6(salt, m))
        with law_off():
            d0 = decomp(salt, m, 473.15, 20e5)
        d["const_RB"] = d0
        d["m"] = m
        rows.append(d)
    res["scan473"][salt] = rows
    print(salt, "473", [(r["m"], round(r["phi"], 3), round(r["phi_engine"], 3),
                         round(r["const_RB"]["phi"], 3)) for r in rows], flush=True)

# D) pure-water permittivity of the model at 100 bar
eps = []
for T in np.arange(273.15, 573.2, 25.0):
    n = t.n_vec("NaCl", 0.0)
    V = t.solve_V(n, float(T), 100e5, basis="total")
    eps.append(dict(T=float(T), eps_r=float(t.solve_epsr(n, V, float(T))[0])))
res["eps_water_100bar"] = eps
print(eps)

OUT.write_text(json.dumps(res, indent=1, default=float))
