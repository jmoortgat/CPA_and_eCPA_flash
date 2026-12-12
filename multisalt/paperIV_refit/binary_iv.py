#!/usr/bin/env python3
"""Gas-water binary stage of the ms-eCPA+ fit (Paper IV), y_H2O fitted.

For one gas, fits that gas's water-binary parameters to its SALT-FREE rows
of GasBrineBench v1.1.1: the aqueous gas content (x block) and the water
content of the gas-rich phase (y block). Objective = exact AAD per block,
both blocks weight 1 (refit_iv.residuals, the Papers II/III convention):
    cost = AAD_x + AAD_y   (fractions; a failed row is charged 100 %).

Parameters
  co2  kij(T) Ak13/Bk13/Ck13 (T/Tc3) + the cross-association scheme:
         four-site  ms-eCPA: Li & Firoozabadi four sites, cross strength
                    S13(T) = AS13 tau^2 + BS13 tau + CS13       (CO2X_MODE 0)
         one-site   ms-eCPA+: one electron-acceptor site on CO2, m-CR1 energy
                    eps_w/2, cross volume beta(T) = bA tau^2 + bB tau + bC
                    (CO2X_MODE 1)
  ch4  kij(T) Ak12/Bk12/Ck12 (production: no cross-association, S12A = 0).
       Diagnostic option --s12a const|lin adds CH4-water cross-association
       (induced solvation, slot-2 scheme nA=nD=2, fA=fD=S12A): S12A constant,
       or S12A(T) = S12A + S12A_1 * T/Tc1 (set per row: S12A enters lnphi at
       fixed T only); lin0: S12A(T) = S12A_1 * (T - 273.15)/Tc1 (zero at
       273.15 K, positive above it when S12A_1 > 0). --weights wx,wy sets the block budgets (x-only 1,0;
       y-only 0,1; production 1,1).
  n2, h2, c2h6, c3h8  the CH4 slot re-bound to the gas (validation_iv.
       rebind_gas); kij(T) Ak12/Bk12/Ck12 (T/Tc1, as the pilots).
Rows: salt-free, quality != U, not lle-regime, 273-633 K, P <= 3500 bar.
For CO2/CH4 also not test-only (every salt-free CO2/CH4 row in v1.1.1 is
fit-eligible or test-only). For the other gases GasBrineBench tags EVERY
salt-free row test-only (benchmark scope: only CO2/CH4 rows are marked
fit-eligible there); by the Papers I/III rule a gas's own salt-free binary
rows fit its own gas-water parameters, so those rows are used here; their
BRINE rows stay transfer tests (never loaded).

Salt-free rows do not see ion or hydration parameters (the extension terms
act only with ions present), so the binary stage is independent of stage 1/2.

Convergence protocol per start: least_squares (trf, scaled variables,
ftol = xtol = gtol = 1e-10) -> Powell polish -> least_squares again; the
record carries every status, nfev and the final scaled gradient norm.

Usage: binary_iv.py --gas co2 --scheme one-site --start 0 --out DIR [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refit_iv as R                                  # noqa: E402
import validation_iv as V                             # noqa: E402
from fitting import predict as pr                     # noqa: E402
import ms_ecpa_plus as MP                             # noqa: E402
import ms_ecpa.parameters as P                        # noqa: E402

IONS = R.IONS
SCHEMES = {"four-site": 0, "one-site": 1}
#: brine 56-vector bound while the salt-free binary rows are fitted (salt-free rows
#: do not see the ion parameters, so its only role is a complete parameter state)
BRINE_X = HERE / "starts" / "brine_start.json"
TMIN, TMAX = 273.0, 633.0
#: start 0 per scheme: best points of the earlier scheme study (Powell / Nelder-Mead)
STUDY = {"four-site": dict(k=[-0.2258, 0.9632, -0.6562], c=[0.1181, -0.1545, 0.0542]),
         "one-site": dict(k=[-0.4784, 1.4579, -0.8801], c=[-3.7139, 10.5596, -3.4696])}


# ------------------------------------------------------------------ data
def load_rows(gas):
    root = R.gbb.ensure() / "data"
    sol = pd.read_csv(root / "solubility.csv")
    yh = pd.read_csv(root / "y_h2o.csv")
    out = {}
    for blk, d in (("x", sol), ("y", yh)):
        d = d[d["gas"] == gas]
        if blk == "x":
            prop = "xc_saltfree" if gas == "co2" else "solubility_molality"
            d = d[d["property"] == prop]
        d = d[d[IONS].fillna(0.0).abs().sum(axis=1) == 0]
        d = d[~d["quality"].isin(["U"]) & ~d["tag"].isin(["lle-regime"])]
        if gas in ("co2", "ch4"):
            d = d[~d["tag"].isin(["test-only"])]
        d = d[(d["T_K"] >= TMIN) & (d["T_K"] <= TMAX)]
        d = d[d["P_bar"].notna() & (d["P_bar"] <= 3500.0)]
        d = d[d["value"].notna() & (d["value"] > 0)]
        out[blk] = d.reset_index(drop=True)
    return out


# ------------------------------------------------------- parameterisation
def param_layout(gas, scheme):
    """(names, start-0 vector)."""
    if gas == "co2":
        s = STUDY[scheme]
        if scheme == "four-site":
            return (["Ak13", "Bk13", "Ck13", "AS13", "BS13", "CS13"],
                    np.r_[s["k"], s["c"]])
        return (["Ak13", "Bk13", "Ck13", "bA", "bB", "bC"], np.r_[s["k"], s["c"]])
    if gas == "ch4":
        nm = ["Ak12", "Bk12", "Ck12"]
        p0 = [R.BIN_PUB["Ak12"], R.BIN_PUB["Bk12"], R.BIN_PUB["Ck12"]]
        if S12A_MODE in ("const", "lin"):
            nm.append("S12A"); p0.append(S12A_START)
        if S12A_MODE == "pos":
            nm += ["S12A_ra", "S12A_rb"]; p0 += [S12A_START ** 0.5, 0.1]
        if S12A_MODE == "lin0":
            nm.append("S12A_1"); p0.append(S12A_START)
        if S12A_MODE == "lin":
            nm.append("S12A_1"); p0.append(0.0)
        return nm, np.array(p0, float)
    return (["Ak12", "Bk12", "Ck12"], np.array(V.GAS[gas]["kij"], float))


def bin_dict(gas, scheme, p):
    """The refit_iv --bin dictionary for fitted binary parameters p."""
    names, _ = param_layout(gas, scheme)
    d = dict(zip(names, map(float, p)))
    if gas == "ch4":
        return {k: v for k, v in d.items() if not k.startswith("S12A")}
    if gas != "co2":
        return {f"kij_{gas}_{i}": d[k] for i, k in enumerate(("Ak12", "Bk12", "Ck12"))}
    b = {k: d[k] for k in ("Ak13", "Bk13", "Ck13")}
    if scheme == "four-site":
        b.update({k: d[k] for k in ("AS13", "BS13", "CS13")})
        return b
    b["CO2X_MODE"] = SCHEMES[scheme]
    b.update(CO2X_B0=d["bA"], CO2X_B1=d["bB"], CO2X_B2=d["bC"])
    return b


S12A_MODE = "none"     # none | const | lin   (diagnostic, CH4 only)
S12A_START = 0.05
WEIGHTS = {"x": 1.0, "y": 1.0}


def s12a_at(d, T):
    """S12A at temperature T for the bound parameter dict d."""
    if "S12A_ra" in d:            # pos: a, b >= 0 by construction
        return (float(d["S12A_ra"]) ** 2
                + float(d["S12A_rb"]) ** 2 * (T - 273.15) / P.Tc1)
    s = float(d.get("S12A", 0.0))
    if "S12A_1" in d:
        if "S12A" in d:
            s += float(d["S12A_1"]) * T / P.Tc1
        else:                       # lin0: zero at 273.15 K
            s = float(d["S12A_1"]) * (T - 273.15) / P.Tc1
    return s


def _set_s12a(eng, s):
    import ms_ecpa.parameters as core
    core.S12A = float(s)
    eng.set_param("S12A", [float(s)])


_X56 = None
_CFG = None       # (gas, scheme)
_KEY = None


def _bind(p):
    """Bind parameters p for (gas, scheme) into this process's engine."""
    global _KEY
    key = tuple(np.round(p, 15))
    if _KEY == key:
        return
    gas, scheme = _CFG
    names, _ = param_layout(gas, scheme)
    d = dict(zip(names, map(float, p)))
    binv = bin_dict(gas, scheme, p)
    R._BOUND = None
    R.bind(_X56, binv)
    if gas not in ("co2", "ch4"):
        eng = R._engine()
        V.rebind_gas(eng, gas, 298.15, P.A_U2i, P.B_U2i, P.R, P.Tc1)
        for k in ("Ak12", "Bk12", "Ck12"):
            eng.set_param(k, [d[k]])
        R._BOUND = None
    global _PD
    _PD = d
    _KEY = key


_PD = {}


def _init(x56, cfg):
    global _X56, _CFG
    _X56, _CFG = np.asarray(x56, float), cfg


_ROWS = None


def _task(args):
    blk, idx, p = args
    _bind(np.asarray(p, float))
    gas = _CFG[0]
    d = _ROWS[blk].iloc[idx]
    slot_gas = "co2" if gas == "co2" else "ch4"
    out = np.full(len(d), np.nan)
    s12 = gas == "ch4" and any(k.startswith("S12A") for k in _PD)
    for k, (_, r) in enumerate(d.iterrows()):
        T, Pb = float(r["T_K"]), float(r["P_bar"])
        if s12:
            _set_s12a(R._engine(), s12a_at(_PD, T))
        try:
            if blk == "x":
                out[k] = pr.solubility(T, Pb, np.zeros(6), slot_gas, "fortran",
                                       as_molality=(gas != "co2"))
            else:
                out[k] = pr.y_h2o(T, Pb, np.zeros(6), slot_gas, "fortran")
        except Exception:
            pass
    out[~np.isfinite(out)] = np.nan
    return blk, idx, out


class Pool:
    def __init__(self, rows, x56, cfg, n):
        global _ROWS
        _ROWS = rows
        _init(x56, cfg)
        self.rows, self.n = rows, n
        self.ex = ProcessPoolExecutor(n, mp_context=mp.get_context("fork"))

    def predict(self, p):
        units = []
        for b, d in self.rows.items():
            for c in np.array_split(np.arange(len(d)), min(len(d), 3 * self.n)):
                if len(c):
                    units.append((b, c, list(map(float, p))))
        out = {b: np.full(len(d), np.nan) for b, d in self.rows.items()}
        for b, idx, v in self.ex.map(_task, units, chunksize=1):
            out[b][idx] = v
        return out


# ------------------------------------------------------------------- fit
def physicality(gas, scheme, p):
    T = np.linspace(TMIN, TMAX, 73)
    if gas != "co2":
        return {}
    names, _ = param_layout(gas, scheme)
    d = dict(zip(names, p))
    tau = T / P.Tc3
    if scheme == "four-site":
        c = d["AS13"] * tau ** 2 + d["BS13"] * tau + d["CS13"]
    else:
        c = d["bA"] * tau ** 2 + d["bB"] * tau + d["bC"]
    return {"cross_min": float(c.min()), "cross_max": float(c.max()),
            "T_negative": [float(t) for t in T[c < 0]],
            "cross_273": float(c[0]), "cross_633": float(c[-1])}


def run(gas, scheme, start, out_dir, workers, max_nfev, init=None, tag_extra=""):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{gas}_{scheme}{tag_extra}_s{start}"
    if gas == "ch4" and S12A_MODE != "none" and start > 0 and not init:
        pass
    rows = load_rows(gas)
    obs = {b: d["value"].to_numpy(float) for b, d in rows.items() if len(d)}
    rows = {b: d for b, d in rows.items() if len(d)}
    names, p0 = param_layout(gas, scheme)
    rng = np.random.default_rng(1000 + start)
    if start >= 6:
        # curve jitter: perturb the kij(T) and cross(T) VALUES at three
        # temperatures (kij +/-0.03 abs., cross +/-25 %) and refit the
        # quadratics, so the start stays in the physical region; coefficient
        # jitter (starts 1-5) often lands where most rows have no split.
        tc = P.Tc3 if gas == "co2" else P.Tc1
        tau = np.array([TMIN, 450.0, TMAX]) / tc
        k = np.polyval(p0[:3], tau) + 0.03 * rng.standard_normal(3)
        p0 = p0.copy()
        p0[:3] = np.polyfit(tau, k, 2)
        if len(names) == 6:
            c = np.polyval(p0[3:6], tau) * (1 + 0.25 * rng.standard_normal(3))
            p0[3:6] = np.polyfit(tau, c, 2)
        elif "bC" in names:
            p0[names.index("bC")] *= 1 + 0.25 * rng.standard_normal()
        if "eps" in names:
            p0[names.index("eps")] *= 1 + 0.15 * rng.standard_normal()
    elif start > 0:
        p0 = p0 * (1 + 0.3 * rng.standard_normal(len(p0))) \
            + 0.05 * rng.standard_normal(len(p0))
        if "eps" in names:
            p0[names.index("eps")] = rng.uniform(600, 2000)
    if init:
        # restart from a previous best point; start 0 = the point itself,
        # start k > 0 = the point with a small relative perturbation (2 %)
        ij = json.loads(Path(init).read_text())
        if "best" in ij and "names" in ij:
            m = dict(zip(ij["names"], ij["best"]["p"]))
        else:
            m = ij.get("theta", ij)
        p0 = np.array([m.get(k, v) for k, v in zip(names, p0)], float)
        if start > 0:
            p0 = p0 * (1 + 0.02 * np.random.default_rng(2000 + start).standard_normal(len(p0)))
    scale = np.maximum(np.abs(p0), 0.05)
    if "eps" in names:
        scale[names.index("eps")] = 500.0
    x56 = R.load_x(str(BRINE_X))
    pool = Pool(rows, x56, (gas, scheme), workers)
    best = {"cost": np.inf}
    hist = []
    t0 = time.perf_counter()

    def resid(u):
        p = u * scale
        pred = pool.predict(p)
        r, per, fail = [], {}, {}
        for b in rows:
            r.append(R.residuals(pred[b], obs[b], budget=WEIGHTS[b]))
            per[b] = R.aad(pred[b], obs[b])[0]
            fail[b] = int((~np.isfinite(pred[b])).sum())
        r = np.concatenate(r)
        c = float(r @ r)
        hist.append(c)
        if c < best["cost"]:
            best.update(cost=c, p=p.tolist(), aad=per, fail=fail, n=len(hist))
            (out_dir / f"{tag}.json").write_text(json.dumps(
                {"gas": gas, "scheme": scheme, "start": start, "names": names,
                 "best": best, "n_rows": {b: len(d) for b, d in rows.items()},
                 "weights": WEIGHTS, "s12a_mode": S12A_MODE,
                 "wall_s": time.perf_counter() - t0}, indent=1))
        if len(hist) % 25 == 1:
            print(f"[{tag}] ev {len(hist)} cost={c*100:.4f} best={best['cost']*100:.4f} "
                  + " ".join(f"{b}={v:.3f}" for b, v in per.items()), flush=True)
        return r

    from scipy.optimize import least_squares, minimize
    conv = []
    u = p0 / scale
    for phase in ("lsq1", "powell", "lsq2"):
        if phase.startswith("lsq"):
            res = least_squares(resid, u, method="trf", diff_step=1e-5,
                                ftol=1e-10, xtol=1e-10, gtol=1e-10,
                                max_nfev=max_nfev, x_scale=1.0)
            u = np.asarray(best["p"]) / scale
            g = res.jac.T @ res.fun
            conv.append({"phase": phase, "status": int(res.status),
                         "nfev": int(res.nfev), "njev": int(res.njev or 0),
                         "cost": float(2 * res.cost), "grad_inf": float(np.max(np.abs(g))),
                         "message": str(res.message)})
        else:
            res = minimize(lambda v: float(np.sum(resid(v) ** 2)), u,
                           method="Powell",
                           options={"xtol": 1e-6, "ftol": 1e-10, "maxfev": 3000})
            u = np.asarray(best["p"]) / scale
            conv.append({"phase": phase, "success": bool(res.success),
                         "nfev": int(res.nfev), "cost": float(res.fun),
                         "message": str(res.message)})
        print(f"[{tag}] {conv[-1]}", flush=True)
    # converged when the last two phases agree on the cost to 1e-6 (relative)
    c_last = [c["cost"] for c in conv]
    converged = bool(abs(c_last[-1] - c_last[-2]) <= 1e-6 * max(c_last[-1], 1e-12)
                     and conv[-1]["status"] > 0)
    d = json.loads((out_dir / f"{tag}.json").read_text())
    d.update(convergence=conv, converged=converged, n_eval=len(hist),
             physicality=physicality(gas, scheme, np.asarray(best["p"])),
             p0=p0.tolist(), wall_s=time.perf_counter() - t0)
    (out_dir / f"{tag}.json").write_text(json.dumps(d, indent=1))
    print(f"[{tag}] done cost={best['cost']*100:.4f} converged={converged}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gas", required=True,
                    choices=("co2", "ch4", "n2", "h2", "c2h6", "c3h8"))
    ap.add_argument("--scheme", default="four-site", choices=tuple(SCHEMES))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get(
        "SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--max-nfev", type=int, default=300)
    ap.add_argument("--init", default=None, help="restart from best.p of this JSON")
    ap.add_argument("--tag", default="", help="suffix after the scheme in the file name")
    ap.add_argument("--s12a", default="none", choices=("none", "const", "lin", "lin0", "pos"))
    ap.add_argument("--s12a-start", type=float, default=0.05)
    ap.add_argument("--weights", default="1,1", help="wx,wy block budgets")
    a = ap.parse_args()
    global S12A_MODE, S12A_START
    S12A_MODE, S12A_START = a.s12a, a.s12a_start
    WEIGHTS["x"], WEIGHTS["y"] = map(float, a.weights.split(","))
    run(a.gas, a.scheme, a.start, a.out, a.workers, a.max_nfev, a.init, a.tag)


if __name__ == "__main__":
    main()
