"""Salt-free CO2-H2O binary pilot: SRK vs PR under the SAME fit.

Fits the published binary parameterization of ms-eCPA,

    k13(T)  = Ak13 tau^2 + Bk13 tau + Ck13,       tau = T / Tc3
    S13(T)  = AS13 tau^2 + BS13 tau + CS13        (Delta_13 = S13 Delta_ww)

to the salt-free CO2-H2O rows of GasBrineBench (the Paper IV row filter of
ms_ecpa_plus/refit/refit_iv.py::_clean: quality U, test-only and lle-regime
dropped, 273-633 K, P <= 3500 bar):

    block x : property xc_saltfree, gas co2, all ions zero
    block y : y_h2o, gas co2, all ions zero

Objective = AAD per block, each block divided by its inter-laboratory
reproducibility floor (GasBrineBench pairs, memory ecpa-yh2o-target):
    J = AAD_x / 3.65 % + w_y * AAD_y / 15.94 %
with the exact-AAD residual r_i = sqrt(|rel_i| * weight / n_block).
w_y = 0 reproduces the Papers II/III objective (x only).

Per-row prediction mirrors ms-eCPA fitting/predict.py (feed ladder
0.05, 0.10, 0.02, 0.20, 0.30; degenerate-split guard; NaN if no split),
using the Python stability_flash of the chosen model:
    --model srk : the public ms_ecpa library (production parameters)
    --model pr  : the PR fork (pr_water.json water; PR critical CO2)

Usage:
  python -m ms_ecpa_plus.pr.fit_binary --model pr --wy 1 --out DIR [--nproc N]
  python -m ms_ecpa_plus.pr.fit_binary --model srk --wy 0 --eval-only
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
Z_GAS_RETRIES = (0.05, 0.10, 0.02, 0.20, 0.30)
FLOOR_X, FLOOR_Y = 3.65, 15.94
NAMES = ("Ak13", "Bk13", "Ck13", "AS13", "BS13", "CS13")
PENALTY = 1.0          # relative error charged to a row with no split

_MODEL = None          # per-process (module, set_fn)


# ------------------------------------------------------------------ data
def load_rows():
    import ms_ecpa_plus  # noqa: F401  (puts ms-eCPA on sys.path)
    from ms_ecpa import gbb
    root = gbb.ensure() / "data"
    out = {}
    for blk, fn, prop in (("x", "solubility.csv", "xc_saltfree"),
                          ("y", "y_h2o.csv", None)):
        d = pd.read_csv(root / fn)
        d = d[~d["quality"].isin(["U"])]
        d = d[~d["tag"].isin(["test-only", "lle-regime"])]
        d = d[(d["T_K"] >= 273.0) & (d["T_K"] <= 633.0)]
        d = d[d["P_bar"].isna() | (d["P_bar"] <= 3500.0)]
        d = d[d["gas"] == "co2"]
        if prop:
            d = d[d["property"] == prop]
        d = d[d[IONS].fillna(0.0).abs().sum(axis=1) == 0]
        d = d[d["P_bar"].notna() & d["value"].notna() & (d["value"] > 0)]
        out[blk] = d.reset_index(drop=True)
    return out


# ------------------------------------------------------------------ model
def _init_fortran(model):
    """Fortran engine: libecpa + paperII_III.par (SRK) or libecpa_pr +
    a parfile written from the live PR Python state (PR)."""
    global _MODEL
    import sys, tempfile
    import ms_ecpa
    root = Path(ms_ecpa.__file__).resolve().parents[1] / "fortran"
    sys.path.insert(0, str(root / "tools"))
    from ecpa_ctypes import Engine
    ext = "dylib" if sys.platform == "darwin" else "so"
    if model == "pr":
        from ms_ecpa_plus.pr.fortran.gen_par_pr import main as gen
        par = Path(tempfile.mkdtemp()) / "pr.par"
        gen([str(par)])
        lib = Path(__file__).resolve().parent / "fortran" / "build" / f"libecpa_pr.{ext}"
    else:
        par = root / "params" / "paperII_III.par"
        lib = Path(os.environ.get("ECPA_LIB", root / "build" / f"libecpa.{ext}"))
    eng = Engine(libpath=str(lib), parfile=str(par))

    class _R:  # adapt the dict result to the attribute interface
        pass

    def flash(T, P, z, mi, salinity_convention):
        d = eng.stability_flash(T, P, z, mi, salinity_convention=salinity_convention)
        r = _R()
        r.phases = int(d.get("phases", 0))
        r.flash_result = None
        if d.get("has_flash"):
            f = _R()
            f.converged = bool(d["flash"].get("converged"))
            f.x_aq, f.y_gas = d["flash"]["x_aq"], d["flash"]["y_gas"]
            r.flash_result = f
        return r

    def setter(**kw):
        for k, v in kw.items():
            eng.set_param(k, [float(v)])
    _MODEL = (flash, setter)


def _init(model, params, backend="python"):
    global _MODEL
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import ms_ecpa_plus  # noqa: F401
    if backend == "fortran":
        _init_fortran(model)
        if params:
            _MODEL[1](**params)
        return
    if model == "pr":
        from ms_ecpa_plus import pr
        pkg = pr.load()
        setter = lambda **kw: pr.set_params(pkg, **kw)   # noqa: E731
        flash = pkg.stability.stability_flash
    else:
        import ms_ecpa
        import ms_ecpa.lnphi as L, ms_ecpa.eos as E, ms_ecpa.parameters as P
        mods = [P, L, E]

        def setter(**kw):
            for m in mods:
                for k, v in kw.items():
                    if hasattr(m, k):
                        setattr(m, k, v)
        flash = ms_ecpa.stability.stability_flash
    if params:
        setter(**params)
    _MODEL = (flash, setter)


def _flash(T, P, z):
    flash = _MODEL[0]
    try:
        r = flash(float(T), float(P), np.asarray(z, float), np.zeros(6),
                  salinity_convention="as-aqueous")
    except Exception:
        return None
    if r.phases != 2 or r.flash_result is None or not r.flash_result.converged:
        return None
    return r.flash_result


def predict_row(blk, T, P):
    for zg in Z_GAS_RETRIES:
        fr = _flash(T, P, (1.0 - zg, 0.0, zg))
        if fr is None:
            continue
        xH, xg = float(fr.x_aq[0]), float(fr.x_aq[2])
        if xH + xg <= 0:
            continue
        xsf = xg / (xH + xg)
        if abs(xsf - zg) < 1e-3 * max(zg, 1e-6):
            continue
        return xsf if blk == "x" else float(fr.y_gas[0])
    return float("nan")


def _task(args):
    theta, chunk = args
    _MODEL[1](**dict(zip(NAMES, theta)))
    return [predict_row(b, T, P) for (b, T, P) in chunk]


class Evaluator:
    def __init__(self, model, rows, nproc, base_params=None, backend="python"):
        self.rows = rows
        self.items = ([("x", r.T_K, r.P_bar) for r in rows["x"].itertuples()]
                      + [("y", r.T_K, r.P_bar) for r in rows["y"].itertuples()])
        self.obs = np.concatenate([rows["x"]["value"].values,
                                   rows["y"]["value"].values])
        self.nx = len(rows["x"])
        self.nproc = nproc
        if nproc > 1:
            import multiprocessing as mp
            ctx = mp.get_context("fork")
            self.pool = ctx.Pool(nproc, initializer=_init,
                                 initargs=(model, base_params, backend))
        else:
            self.pool = None
            _init(model, base_params, backend)
        k = max(1, len(self.items) // (4 * max(nproc, 1)))
        self.chunks = [self.items[i:i + k] for i in range(0, len(self.items), k)]

    def predict(self, theta):
        theta = [float(t) for t in theta]
        if self.pool is None:
            out = _task((theta, self.items))
        else:
            out = sum(self.pool.map(_task, [(theta, c) for c in self.chunks]), [])
        return np.array(out)

    def metrics(self, pred):
        rel = np.abs(pred / self.obs - 1)
        ok = np.isfinite(rel)
        mx, my = ok[:self.nx], ok[self.nx:]
        return dict(aad_x=100 * float(np.mean(rel[:self.nx][mx])),
                    aad_y=100 * float(np.mean(rel[self.nx:][my])),
                    fail_x=int((~mx).sum()), fail_y=int((~my).sum()),
                    n_x=int(self.nx), n_y=int(len(self.obs) - self.nx))


def s13_curve(theta, Tc3):
    T = np.arange(273.0, 634.0, 5.0)
    t = T / Tc3
    S = theta[3] * t ** 2 + theta[4] * t + theta[5]
    return T, S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("srk", "pr"), required=True)
    ap.add_argument("--wy", type=float, default=1.0)
    ap.add_argument("--nproc", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-nfev", type=int, default=60)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--start", default=None, help="json with the 6 names")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--backend", choices=("python", "fortran"), default="python")
    a = ap.parse_args(argv)

    rows = load_rows()
    if a.smoke:
        rows = {k: v.iloc[::max(1, len(v) // a.smoke)].reset_index(drop=True)
                for k, v in rows.items()}
    ev = Evaluator(a.model, rows, a.nproc, backend=a.backend)
    import ms_ecpa_plus  # noqa: F401
    if a.model == "pr":
        from ms_ecpa_plus import pr
        P = pr.load().parameters
    else:
        import ms_ecpa.parameters as P
    theta0 = np.array([getattr(P, k) for k in NAMES], float)
    if a.start:
        st = json.loads(Path(a.start).read_text())
        st = st.get("theta", st)
        theta0 = np.array([st[k] for k in NAMES], float)
    t0 = time.time()
    pred0 = ev.predict(theta0)
    m0 = ev.metrics(pred0)
    print(f"[{a.model}] start {dict(zip(NAMES, theta0))}\n  {m0}  "
          f"({time.time()-t0:.1f} s/eval)", flush=True)
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    result = dict(model=a.model, wy=a.wy, backend=a.backend, floors=dict(x=FLOOR_X, y=FLOOR_Y),
                  start=dict(zip(NAMES, theta0.tolist())), start_metrics=m0,
                  water=getattr(P, "WATER_SOURCE", "ms-eCPA production"),
                  cubic=getattr(P, "CUBIC", "SRK"),
                  pure=dict(a01=P.a01, b1=P.b1, c11=P.c11, epsW=P.epsW,
                            bettaW=P.bettaW, a03=P.a03, b3=P.b3, c13=P.c13,
                            Tc3=P.Tc3))
    if a.eval_only:
        theta = theta0
    else:
        from scipy.optimize import least_squares
        nx, ny = ev.nx, len(ev.obs) - ev.nx
        wx = 1.0 / FLOOR_X / nx
        wyy = a.wy / FLOOR_Y / ny
        best = {"J": np.inf}
        hist = []

        def resid(th):
            pred = ev.predict(th)
            rel = np.abs(pred / ev.obs - 1) * 100.0
            rel = np.where(np.isfinite(rel), rel, PENALTY * 100.0)
            w = np.concatenate([np.full(nx, wx), np.full(ny, wyy)])
            r = np.sqrt(np.maximum(rel, 1e-8) * w)
            J = float(np.sum(r ** 2))
            m = ev.metrics(pred)
            hist.append(dict(J=J, **m, theta=list(map(float, th))))
            if J < best["J"]:
                best.update(J=J, theta=np.array(th, float), m=m)
                if out:
                    (out / "best.json").write_text(json.dumps(dict(
                        theta=dict(zip(NAMES, map(float, th))), J=J, metrics=m),
                        indent=1))
            print(f"  J={J:.5f} x={m['aad_x']:.3f} y={m['aad_y']:.3f} "
                  f"fail={m['fail_x']}/{m['fail_y']}", flush=True)
            return r

        s = least_squares(resid, theta0, x_scale=np.maximum(np.abs(theta0), 0.05),
                          diff_step=1e-4, max_nfev=a.max_nfev, method="trf")
        theta = best["theta"]
        result.update(nfev=int(s.nfev), status=int(s.status), history=hist)
    pred = ev.predict(theta)
    m = ev.metrics(pred)
    T, S = s13_curve(theta, P.Tc3)
    # AAD by temperature band
    bands = [(273, 323), (323, 373), (373, 423), (423, 473), (473, 634)]
    by_T = {}
    for blk, sl, df in (("x", slice(0, ev.nx), rows["x"]),
                        ("y", slice(ev.nx, None), rows["y"])):
        rel = 100 * np.abs(pred[sl] / ev.obs[sl] - 1)
        for lo, hi in bands:
            k = (df["T_K"].values >= lo) & (df["T_K"].values < hi) & np.isfinite(rel)
            by_T[f"{blk}_{lo}-{hi}"] = (float(np.mean(rel[k])) if k.any() else None,
                                        int(k.sum()))
    result.update(theta=dict(zip(NAMES, map(float, theta))), metrics=m,
                  aad_by_T=by_T, S13_min=float(S.min()),
                  S13_T_min=float(T[np.argmin(S)]),
                  S13_negative_T=[float(t) for t, s in zip(T, S) if s < 0],
                  S13_curve=[[float(t), float(s)] for t, s in zip(T, S)])
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("history", "S13_curve")}, indent=1))
    if out:
        (out / "result.json").write_text(json.dumps(result, indent=1))
        pd.DataFrame(dict(block=[i[0] for i in ev.items], T_K=[i[1] for i in ev.items],
                          P_bar=[i[2] for i in ev.items], obs=ev.obs, pred=pred)
                     ).to_csv(out / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
