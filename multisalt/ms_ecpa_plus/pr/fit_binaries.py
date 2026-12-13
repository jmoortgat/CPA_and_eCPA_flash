"""Gas-water binary fits (x_gas AND y_H2O), SRK or PR, Fortran backend.

Stage 3 of the PR ms-eCPA+ chain (PLAN_full_refit.md), same protocol as
the SRK best-physics chain: objective = AAD per block, equal block weights
(B_f = 1 each), i.e.

    J = AAD(x_gas, salt-free) + AAD(y_H2O, salt-free)        [fractions]

with a row the model cannot solve charged the cap (relative deviation 1),
exactly as ms_ecpa_plus/refit/refit_iv.residuals. The reported AADs exclude
unsolved rows and count them separately (refit_iv.aad).

Rows: GasBrineBench v1.1.1, all ions zero, quality U and lle-regime
dropped, 273-633 K, P <= 3500 bar. CO2 and CH4: fit-eligible rows only
(test-only dropped). N2, H2, C2H6, C3H8: their salt-free binaries are
tagged test-only in GBB (the gases are held out of the BRINE fit, not out
of their own binary), so for them only U/lle-regime are dropped, as in
the Papers II/III per-gas kij fits.

Parameters:
    co2  Ak13 Bk13 Ck13 AS13 BS13 CS13   k13(T), S13(T) quadratics in T/Tc3
    ch4  Ak12 Bk12 Ck12                  k12(T) quadratic in T/Tc1
    n2/h2/c2h6/c3h8 : the CH4 slot re-bound to the gas (critical constants,
         cubic a0/b/m from the ACTIVE cubic, molar mass, polarizability,
         S12A = 0, Wilson omega), then Ak12 Bk12 Ck12 as for CH4.

Optimiser: derivative-free (the pilot's least_squares stalled after one
step, memory ecpa-yh2o-target): Powell, then Nelder-Mead, repeated from the
incumbent until one full Powell+NM cycle improves J by < 1e-7 relative
(converged) or the evaluation budget runs out (not converged). Every start
writes result.json with its status.

    python -m ms_ecpa_plus.pr.fit_binaries --cubic pr --gas co2 --start 0 \
        --out DIR [--nproc N] [--max-evals N] [--water pr_water.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
LADDER = (0.05, 0.10, 0.02, 0.20, 0.30)
CAP = 1.0
PARS = {"co2": ("Ak13", "Bk13", "Ck13", "AS13", "BS13", "CS13"),
        "k12": ("Ak12", "Bk12", "Ck12")}
#: critical constants etc. of the slot-2 gases (ms_ecpa_plus/refit/validation_iv.GAS
#: and ms_ecpa.parameters for CH4).
GASES = {
    "ch4": dict(Tc=190.56, Pc=45.992e5, w=0.01142, M=0.016, pol=2.6155e-40),
    "n2": dict(Tc=126.192, Pc=33.958e5, w=0.0372, M=0.0280134, pol=1.9360e-40),
    "h2": dict(Tc=33.2, Pc=13.0e5, w=-0.220, M=0.002,
               pol=0.787e-30 * 4.0 * np.pi * 8.8541878128e-12),
    "c2h6": dict(Tc=305.32, Pc=48.72e5, w=0.0995, M=0.0300690, pol=4.9736e-40),
    "c3h8": dict(Tc=369.83, Pc=42.48e5, w=0.1523, M=0.0440956, pol=6.9986e-40),
}
#: SRK per-gas kij (Papers II/III pilots, validation_iv.GAS) = start 0 for SRK.
KIJ_SRK = {
    "n2": (5.515920724673105, -3.9678652465461983, 0.46600393134295354),
    "h2": (-7.766171507123477, 12.307804628800731, -4.590647844067419),
    "c2h6": (-2.7028042470390554, 3.7321916675021534, -1.1386920590276022),
    "c3h8": (-2.7473904567896197, 3.496494020709693, -1.0463807662189775),
}
K23 = {"h2": 0.1277343750000001}


#: CO2-water cross-association scheme (ms_ecpa_plus.parameters.CO2X_MODE):
#: four-site = ms-eCPA (Li & Firoozabadi, cross strength S13(T));
#: one-site  = ms-eCPA+ (one acceptor site, m-CR1 energy eps_w/2, beta(T) quadratic).
SCHEME = "four-site"
SCHEME_MODE = {"four-site": 0, "one-site": 1}
SCHEME_PARS = {"four-site": ("AS13", "BS13", "CS13"),
               "one-site": ("CO2X_B0", "CO2X_B1", "CO2X_B2")}
#: start 0 of the one-site scheme: the SRK binary fit's best point
SCHEME_START = {"one-site": dict(k=[-0.4784, 1.4579, -0.8801], c=[-3.7139, 10.5596, -3.4696])}


def names(gas):
    if gas == "co2":
        return ("Ak13", "Bk13", "Ck13") + SCHEME_PARS[SCHEME]
    return PARS["k12"]


# ---------------------------------------------------------------- data
def load_rows(gas):
    import ms_ecpa_plus  # noqa: F401
    from ms_ecpa import gbb
    root = gbb.ensure() / "data"
    out = {}
    for blk, fn, prop in (("x", "solubility.csv", "xc_saltfree"),
                          ("y", "y_h2o.csv", None)):
        d = pd.read_csv(root / fn)
        d = d[(d["gas"] == gas)]
        if prop:
            d = d[d["property"] == prop]
        d = d[~d["quality"].isin(["U"])]
        drop = ["lle-regime"] + (["test-only"] if gas in ("co2", "ch4") else [])
        d = d[~d["tag"].isin(drop)]
        d = d[(d["T_K"] >= 273.0) & (d["T_K"] <= 633.0)]
        d = d[d["P_bar"].notna() & (d["P_bar"] <= 3500.0)]
        d = d[d[IONS].fillna(0.0).abs().sum(axis=1) == 0]
        d = d[d["value"].notna() & (d["value"] > 0)]
        out[blk] = d.reset_index(drop=True)
    return out


# ---------------------------------------------------------------- model
_ENG = None
_GAS = None


def _slot_values(gas, cubic, P):
    g = GASES[gas]
    Tc, Pc, w = g["Tc"], g["Pc"], g["w"]
    R = P.R
    if cubic == "pr":
        b = P.OMEGA_B * R * Tc / Pc
        a0 = P.OMEGA_A * R ** 2 * Tc ** 2 / Pc
        m = P.pr_m(w)
    else:
        b = 0.08664 * R * Tc / Pc
        a0 = 0.42748 * R ** 2 * Tc ** 2 / Pc
        m = 0.480 + 1.574 * w - 0.176 * w ** 2
    return dict(Tc2=Tc, Pc2=Pc, w2=w, b2=b, a02=a0, c12=m, Mh=g["M"],
                pol2=g["pol"], S12A=0.0, k23=K23.get(gas, 0.0))


def param_module(cubic):
    import ms_ecpa_plus  # noqa: F401
    if cubic == "pr":
        from ms_ecpa_plus import pr
        return pr.load().parameters
    import ms_ecpa.parameters as P
    return P


def _init(cubic, gas, base):
    """Per-process Fortran engine for the chosen cubic (hydration-free core
    library: the rows are salt-free, so the hydration layer is inert)."""
    global _ENG, _GAS
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import ms_ecpa
    tools = Path(ms_ecpa.__file__).resolve().parents[1] / "fortran" / "tools"
    sys.path.insert(0, str(tools))
    from ecpa_ctypes import Engine
    ext = "dylib" if sys.platform == "darwin" else "so"
    if cubic == "pr":
        from ms_ecpa_plus import pr
        d = pr.collect_par()
        lib = Path(__file__).resolve().parent / "fortran" / "build" / f"libecpa_pr.{ext}"
        if SCHEME != "four-site":
            from ms_ecpa_plus.fortran import PlusEngine, plus_values
            pv = plus_values()          # hydration switches off (salt-free rows)
            pv["CO2X_MODE"] = [float(SCHEME_MODE[SCHEME])]
            d.update(pv)
            lib = pr.plus_lib()
    else:
        import gen_params
        d = gen_params.collect()
        lib = Path(ms_ecpa.__file__).resolve().parents[1] / "fortran" / "build" / f"libecpa.{ext}"
    if cubic == "pr" and SCHEME != "four-site":
        eng = PlusEngine(libpath=str(lib))
    else:
        eng = Engine(libpath=str(lib), parfile=None)
    for k, v in d.items():
        eng.set_param(k, v)
    if gas != "co2":
        P = param_module(cubic)
        for k, v in _slot_values(gas, cubic, P).items():
            eng.set_param(k, [float(v)])
        om = eng.get_param("omega_wilson")
        om[1] = GASES[gas]["w"]
        eng.set_param("omega_wilson", [float(v) for v in om])
    for k, v in (base or {}).items():
        eng.set_param(k, [float(v)])
    _ENG, _GAS = eng, gas


def predict_row(blk, T, Pbar):
    """x_gas (salt-free mole fraction) or y_H2O; fitting/predict ladder."""
    eng = _ENG
    k = 2 if _GAS == "co2" else 1
    for zg in LADDER:
        z = np.zeros(3)
        z[0], z[k] = 1.0 - zg, zg
        try:
            r = eng.stability_flash(float(T), float(Pbar), z, np.zeros(6),
                                    salinity_convention="as-aqueous")
        except Exception:
            continue
        if int(r.get("phases", 0)) != 2 or not r.get("has_flash"):
            continue
        f = r["flash"]
        if not f.get("converged"):
            continue
        xH, xg = float(f["x_aq"][0]), float(f["x_aq"][k])
        if not (xH > 0 and np.isfinite(xg)) or xH + xg <= 0:
            continue
        xsf = xg / (xH + xg)
        if abs(xsf - zg) < 1e-3 * max(zg, 1e-6):
            continue                       # degenerate split
        y = float(f["y_gas"][0])
        if blk == "y" and not (0.0 < y < 1.0):
            continue
        return xsf if blk == "x" else y
    return float("nan")


def _set_theta(nm, theta):
    B = None
    for k, v in zip(nm, theta):
        if k.startswith("CO2X_B"):
            if B is None:
                B = list(_ENG.get_param("CO2X_B"))
            B[int(k[-1])] = float(v)
        else:
            _ENG.set_param(k, [float(v)])
    if B is not None:
        _ENG.set_param("CO2X_B", [float(b) for b in B])


def _task(args):
    theta, nm, chunk = args
    _set_theta(nm, theta)
    return [predict_row(b, T, P) for (b, T, P) in chunk]


class Evaluator:
    def __init__(self, cubic, gas, rows, nproc, base=None):
        self.gas, self.nm = gas, names(gas)
        self.rows = rows
        self.items = ([("x", r.T_K, r.P_bar) for r in rows["x"].itertuples()]
                      + [("y", r.T_K, r.P_bar) for r in rows["y"].itertuples()])
        self.obs = np.concatenate([rows["x"]["value"].values,
                                   rows["y"]["value"].values]).astype(float)
        self.nx = len(rows["x"])
        self.ny = len(rows["y"])
        if nproc > 1:
            import multiprocessing as mp
            self.pool = mp.get_context("fork").Pool(
                nproc, initializer=_init, initargs=(cubic, gas, base))
        else:
            self.pool = None
            _init(cubic, gas, base)
        k = max(1, len(self.items) // (3 * max(nproc, 1)))
        self.chunks = [self.items[i:i + k] for i in range(0, len(self.items), k)]
        self.nfev = 0

    def predict(self, theta):
        theta = [float(t) for t in theta]
        self.nfev += 1
        if self.pool is None:
            return np.array(_task((theta, self.nm, self.items)))
        return np.array(sum(self.pool.map(
            _task, [(theta, self.nm, c) for c in self.chunks]), []))

    def blocks(self, pred):
        rel = np.abs(pred / self.obs - 1.0)
        out = {}
        for b, sl, n in (("x", slice(0, self.nx), self.nx),
                         ("y", slice(self.nx, None), self.ny)):
            r = rel[sl]
            ok = np.isfinite(r)
            capped = np.minimum(np.where(ok, r, CAP), CAP)
            out[b] = dict(n=int(n), n_conv=int(ok.sum()),
                          aad_pct=(100 * float(np.mean(r[ok])) if ok.any() else None),
                          J=(float(np.mean(capped)) if n else 0.0))
        return out

    def J(self, pred):
        b = self.blocks(pred)
        return b["x"]["J"] + b["y"]["J"], b


# ---------------------------------------------------------------- starts
def start_vector(gas, cubic, idx, P, pilot=None):
    """Start 0: current values (SRK production / Papers II/III kij, or the PR
    pilot's best for CO2 if given); start 1: pilot/production alternative;
    starts >= 2: seeded perturbations of start 0."""
    nm = names(gas)
    if gas == "co2" and SCHEME != "four-site":
        st = SCHEME_START[SCHEME]
        base = np.array(st["k"] + st["c"], float)
    elif gas in ("co2", "ch4"):
        base = np.array([float(getattr(P, k)) for k in nm])
    else:
        base = np.array(KIJ_SRK[gas], float)
    if idx == 0:
        return base
    if idx == 1 and pilot is not None and all(k in pilot for k in nm):
        return np.array([pilot[k] for k in nm], float)
    rng = np.random.default_rng(1000 + idx)
    scale = np.maximum(np.abs(base), 0.1)
    return base + rng.uniform(-0.5, 0.5, len(base)) * scale


# ---------------------------------------------------------------- fit
def fit(ev, theta0, max_evals, out, tol=1e-7):
    from scipy.optimize import minimize
    best = {"J": np.inf, "theta": np.array(theta0, float)}
    hist = []

    def f(th):
        pred = ev.predict(th)
        J, b = ev.J(pred)
        hist.append([ev.nfev, J, b["x"]["aad_pct"], b["y"]["aad_pct"]])
        if J < best["J"]:
            best.update(J=J, theta=np.array(th, float), blocks=b)
            if out:
                (out / "best.json").write_text(json.dumps(dict(
                    theta=dict(zip(ev.nm, map(float, th))), J=J, blocks=b,
                    nfev=ev.nfev), indent=1))
        return J

    f(theta0)
    cycles = []
    status = "budget"
    while ev.nfev < max_evals:
        J0 = best["J"]
        x0 = best["theta"]
        scale = np.maximum(np.abs(x0), 0.05)
        # Powell on the scaled variables u = theta / scale
        g = lambda u: f(u * scale)                           # noqa: E731
        left = max_evals - ev.nfev
        r1 = minimize(g, x0 / scale, method="Powell",
                      options=dict(xtol=1e-6, ftol=1e-9, maxfev=max(1, left // 2)))
        left = max_evals - ev.nfev
        if left > 0:
            nd = len(x0)
            sim = [best["theta"] / scale]
            for i in range(nd):
                e = best["theta"] / scale
                e = e.copy(); e[i] += 0.05
                sim.append(e)
            minimize(g, best["theta"] / scale, method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-10, maxfev=left,
                                  initial_simplex=np.array(sim), adaptive=True))
        cycles.append(dict(J_before=J0, J_after=best["J"], nfev=ev.nfev,
                           powell_status=int(getattr(r1, "status", -1))))
        print(f"  cycle {len(cycles)}: J {J0:.6f} -> {best['J']:.6f} "
              f"nfev {ev.nfev}", flush=True)
        if J0 - best["J"] <= tol * max(abs(J0), 1e-12):
            status = "converged"
            break
    return best, hist, cycles, status


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubic", choices=("srk", "pr"), default="pr")
    ap.add_argument("--gas", choices=("co2", "ch4", "n2", "h2", "c2h6", "c3h8"),
                    required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--start-json", default=None,
                    help="theta json (a best.json/result.json or a name map)")
    ap.add_argument("--pilot", default=None, help="PR pilot best.json for start 1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nproc", type=int, default=int(os.environ.get(
        "SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--max-evals", type=int, default=4000)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--scheme", choices=tuple(SCHEME_MODE), default="four-site")
    a = ap.parse_args(argv)
    global SCHEME
    SCHEME = a.scheme

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = param_module(a.cubic)
    rows = load_rows(a.gas)
    if a.smoke:
        rows = {k: v.iloc[::max(1, len(v) // a.smoke)].reset_index(drop=True)
                for k, v in rows.items()}
    pilot = None
    if a.pilot and Path(a.pilot).exists():
        pj = json.loads(Path(a.pilot).read_text())
        pilot = pj.get("theta", pj)
    if a.start_json:
        sj = json.loads(Path(a.start_json).read_text())
        sj = sj.get("theta", sj)
        theta0 = np.array([sj[k] for k in names(a.gas)], float)
    else:
        theta0 = start_vector(a.gas, a.cubic, a.start, P, pilot)
    ev = Evaluator(a.cubic, a.gas, rows, a.nproc)
    res = dict(cubic=a.cubic, gas=a.gas, start=a.start, names=list(ev.nm),
               scheme=SCHEME, CO2X_MODE=SCHEME_MODE[SCHEME],
               co2_pure=dict(a03=P.a03, b3=P.b3, c13=P.c13,
                             source=getattr(P, "CO2_SOURCE", "SRK production")),
               theta0=dict(zip(ev.nm, map(float, theta0))),
               water=getattr(P, "WATER_SOURCE", "ms-eCPA production"),
               pure_water=dict(a01=P.a01, b1=P.b1, c11=P.c11, epsW=P.epsW,
                               bettaW=P.bettaW),
               n_x=ev.nx, n_y=ev.ny, objective="AAD_x + AAD_y (fractions), cap 1",
               max_evals=a.max_evals)
    pred0 = ev.predict(theta0)
    res["J0"], res["blocks0"] = ev.J(pred0)
    print(f"[{a.cubic} {a.gas} start {a.start}] J0={res['J0']:.5f} "
          f"{res['blocks0']}", flush=True)
    if a.eval_only:
        theta, status, hist, cycles = theta0, "eval-only", [], []
    else:
        best, hist, cycles, status = fit(ev, theta0, a.max_evals, out)
        theta = best["theta"]
    pred = ev.predict(theta)
    J, b = ev.J(pred)
    res.update(theta=dict(zip(ev.nm, map(float, theta))), J=J, blocks=b,
               status=status, nfev=ev.nfev, cycles=cycles,
               wall_s=time.time() - t0)
    if a.gas == "co2" and SCHEME == "four-site":
        T = np.arange(273.0, 634.0, 5.0)
        t = T / P.Tc3
        S = theta[3] * t ** 2 + theta[4] * t + theta[5]
        res.update(S13_min=float(S.min()), S13_T_min=float(T[np.argmin(S)]),
                   S13_negative_T=[float(v) for v, s in zip(T, S) if s < 0])
    by_T = {}
    for blk, sl, df in (("x", slice(0, ev.nx), rows["x"]),
                        ("y", slice(ev.nx, None), rows["y"])):
        rel = 100 * np.abs(pred[sl] / ev.obs[sl] - 1)
        for lo, hi in ((273, 323), (323, 373), (373, 423), (423, 473), (473, 634)):
            k = (df["T_K"].values >= lo) & (df["T_K"].values < hi) & np.isfinite(rel)
            by_T[f"{blk}_{lo}-{hi}"] = [float(np.mean(rel[k])) if k.any() else None,
                                        int(k.sum())]
    res["aad_by_T"] = by_T
    (out / "result.json").write_text(json.dumps(res, indent=1))
    (out / "history.json").write_text(json.dumps(hist))
    pd.DataFrame(dict(block=[i[0] for i in ev.items], T_K=[i[1] for i in ev.items],
                      P_bar=[i[2] for i in ev.items], obs=ev.obs, pred=pred)
                 ).to_csv(out / "predictions.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("cycles",)},
                     indent=1, default=str))
    if ev.pool is not None:
        ev.pool.close()


if __name__ == "__main__":
    main()
