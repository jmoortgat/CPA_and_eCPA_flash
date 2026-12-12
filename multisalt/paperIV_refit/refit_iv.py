#!/usr/bin/env python3
"""Paper IV (ms-eCPA+) refit driver on the ms_ecpa_plus layer.

Replaces the earlier ``ecpa_ms`` fitting scripts for the Paper IV refit. It reuses the Papers II/III
refit machinery of ms-eCPA (``fitting/``) wherever that machinery applies:

* objective = exact AAD, as ``fitting.refit.OBJECTIVE_AAD_EXACT``:
  for row i of block f, r_i = sqrt((B_f/N_f) * min(|pred/obs - 1|, 1)),
  so sum(r_i^2) = sum_f B_f * AAD_f. A row the model cannot solve is charged
  the cap (relative deviation 1, i.e. 100 %), exactly as in fitting/refit.py.
  Every block budget B_f = 1 (the Papers II/III default: each property block
  contributes its AAD once, independent of its row count).
* the reported number is the same AAD (non-converged rows excluded and
  counted separately), as ``fitting.refit.aad_percent``;
* gas rows are predicted by ``fitting.predict`` (same flash ladder, same
  degenerate-split guard) on the Fortran backend, with the engine replaced
  by the ms-eCPA+ build (``ms_ecpa_plus.fortran.PlusEngine``);
* z-space reparameterisation in [1, 2], trf, diff_step 1e-3, as run_stage.

Data: GasBrineBench v1.1.1 only. Rows tagged ``test-only`` (mixed brines and
other validation-only rows) and ``lle-regime`` are excluded from every fitted
block, as is quality ``U``. N2/H2/O2/C2H6/C3H8 brine data are never loaded
(held out as the transfer test). Koschel dh_sol is held out (test-only).

Stage 1 (gas-free): phi_osm 298 K (Pitzer-Mayorga), phi_osm 373 K
(Schlaikjer), brine density (Al Ghafri, T <= 423 K fitted, 448-473 K
reported as a T-shell holdout), Haas psat ratio, eps_r. Fits the water-ion
vector (sigma, R_Born, dU_w), alpha0_Mg, B_Pen, dU(Na,SO4), Ehyd_R, S_hyd and
the Na/Cl T-coefficients: indices 0-26, 51-55 of the Paper IV 56-vector.
Stage 2: CO2 and CH4 brine solubility (+ brine y_H2O rows that are
fit-eligible; there are none in v1.1.1, all brine y_H2O rows are test-only),
fitting the gas-ion energies. CO2 and CH4 are fitted as separate sub-stages,
as in the Papers II/III refit (STAGES_NO_YH2O): a gas's ion energies do not
reach the other gas's rows, so the joint and separate fits have the same
optimum.

Colligative observables use the ms-eCPA+ total-mole route: osmotic
coefficient and psat ratio on the Fortran backend (ecpa_phi_osm,
ecpa_psat_brine); density and eps_r on the Python route
(ms_ecpa_plus.colligative), which is bit-identical to the harness that
produced the reported Paper IV numbers (the Fortran rho_brine is the kernel
route, a different convention).

CLI
  gate   --cand NAME=X.json[:BIN.json] ... --out DIR
  stage1 --start X.json --out DIR [--jitter SEED] [--max-nfev N]
  stage2 --start X.json --out DIR [--gas co2|ch4] [--loso-gas G --loso-index I]
  score  --x X.json --out FILE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
CODE = HERE.parent                                   # multisalt/
# ms_ecpa_plus raises on CO2X_MODE != 0 without the CO2 association hook,
# which this repository's ms_ecpa provides.
MS_ECPA = Path(os.environ.get("MS_ECPA_ROOT", CODE)).resolve()   # this repository
os.environ.setdefault("MS_ECPA_ROOT", str(MS_ECPA))
for p in (str(CODE), str(MS_ECPA)):   # ms-eCPA first: its fitting/
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import ms_ecpa_plus as MP                             # noqa: E402
from ms_ecpa_plus import colligative as C             # noqa: E402
import ms_ecpa.parameters as P                        # noqa: E402
from ms_ecpa import gbb                               # noqa: E402
from fitting import predict as pr                     # noqa: E402
from fitting import blocks as FB                      # noqa: E402
sys.path.insert(0, str(HERE))
import validation_iv as V                             # noqa: E402

BRACKETS = json.loads((HERE / "brackets_phase4.json").read_text())
NAMES = BRACKETS["names"]
LO = np.asarray(BRACKETS["lo"], float)
HI = np.asarray(BRACKETS["hi"], float)
NPAR = 56
STAGE1_IDX = np.r_[0:27, 51:56]
#: Na-SO4 ion-ion Huron-Vidal energy dU(Na,SO4)/R, FIXED (not fitted) from
#: round 3 on; the data do not identify it (profile flat from 0 to -4000 K).
#: Round 4 (author decision 2026-09-25): 0 K. Marcus & Hefter, Chem. Rev. 106
#: (2006) 4585, Table 1 p. 4602: Delta_IP G(NaSO4-) = +0.5 kJ/mol in water at
#: 298.15 K (from Kratsis, Hefter, May, Sipos, Aust. J. Chem. 53 (2000) 363),
#: i.e. K_A ~ 0.8 M^-1 and Delta G/R ~ +60 K, no net association; the review
#: calls the older K ~ 5 conductivity values "mainly of historical interest"
#: (p. 4617). Round 3 used -0.500 kK from K0 = 5.3 (Blum 1977 thesis), one of
#: those older values. The value lives in stage 1 only: stage 2 / joint never
#: fit index 25 and keep whatever their start carries.
#: Units: kK, as the vector (index 25).
DU_NASO4_FIXED_KK = 0.0
IDX_DU_NASO4 = 25
GAS_IDX = {"co2": np.r_[27:33, 33:39], "ch4": np.r_[39:45, 45:51]}
BIN_NAMES = ("Ak13", "Bk13", "Ck13", "AS13", "BS13", "CS13",
             "Ak12", "Bk12", "Ck12")
#: Published (Papers II/III) binary/solvation values, captured at import.
BIN_PUB = {k: float(getattr(P, k)) for k in BIN_NAMES}

IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
T_SHELL = 423.5          # density rows with T <= this are fitted
SO4_MAX = 2.2            # Na2SO4 298 K phi cap (Rard-Miller range), as fit
BUDGET = 1.0             # B_f for every block (Papers II/III default)
AAD_CAP = 1.0            # fitting/refit.PENALTY_REL
AAD_FLOOR = 1e-8         # fitting/refit.AAD_FLOOR

STAGE1_ALL = ("phi298", "phi373", "rho_fit", "psat", "eps")
#: Blocks in the stage-1 objective. Round 1 fitted all five; round 2
#: (--epsr-report-only, decided 2026-09-25) keeps eps_r scored but unfitted.
STAGE1_BLOCKS = STAGE1_ALL
STAGE2_BLOCKS = {"co2": ("co2_solubility", "co2_yh2o_brine"),
                 "ch4": ("ch4_solubility", "ch4_yh2o_brine")}
#: Model variants (Paper IV Sec. 4.2 comparison; regenerated 2026-09-26).
#: final = ms-eCPA+ (all switches on). baseline = hydration terms on the raw
#: volume and the 1/rho_w,sat(T) calibration (only the dipole/polarization
#: densities translated); A = + hydration terms at V_pen; B = + van 't Hoff
#: law; C = both (= final switches). For baseline/A/B/C, s is held at 1; for
#: every non-final variant the Na/Cl T-coefficients are held at the ms-eCPA
#: values. Cs = C with s free. msecpa = every switch off, pristine ms-eCPA
#: parameters (the vector passed is ignored).
VARIANTS = {"final": dict(vpen=True, vanthoff=True),
            "baseline": dict(vpen=False, vanthoff=False),
            "A": dict(vpen=True, vanthoff=False),
            "B": dict(vpen=False, vanthoff=True),
            "C": dict(vpen=True, vanthoff=True),
            "Cs": dict(vpen=True, vanthoff=True),
            "As": dict(vpen=True, vanthoff=False),
            "msecpa": None}
VARIANT = "final"
#: Round 5 (author decision 2026-09-26): no van 't Hoff law. --fixed-ehyd
#: holds E_hyd/R at 0 AND switches HYDRATION_VANTHOFF off, so Delta_wj =
#: S_hyd / rho_w,sat(T) -- the Maribo-Mogensen calibration. (With the switch
#: left on, E_hyd = 0 would instead make Delta_wj T-independent,
#: S_hyd / rho_w,sat(T_ref), which is not that calibration.) Everything
#: else is the final ms-eCPA+ form: s and the Na/Cl T-coefficients stay free.
NO_VANTHOFF = False
#: Cubic of the model: "srk" (ms-eCPA+, default; every SRK path unchanged)
#: or "pr" (ms-eCPA+-PR: the Peng-Robinson fork ms_ecpa_plus.pr with
#: the same hydration layer; set by --cubic pr, see set_cubic). In PR mode
#: the 56-vector and the binary values are bound into ms_ecpa.parameters as
#: usual and then copied into the PR fork (pr.sync_from_srk), which keeps its
#: own cubic/water parameters (pr.CUBIC_NAMES, water set from $PR_WATER).
CUBIC = "srk"
IDX_EHYD, IDX_S, IDX_TCOEF = 26, 51, np.r_[52:56]

REPORT_ONLY = ("rho_shell", "rho", "co2_binary", "ch4_binary",
               "co2_yh2o", "ch4_yh2o")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def _salt_of(r):
    m = {k: float(np.nan_to_num(r[k])) for k in IONS}
    if m["m_SO4"] > 0:
        return "Na2SO4", m["m_SO4"]
    if m["m_Ca"] > 0:
        return "CaCl2", m["m_Ca"]
    if m["m_Mg"] > 0:
        return "MgCl2", m["m_Mg"]
    if m["m_K"] > 0:
        return "KCl", m["m_K"]
    return "NaCl", m["m_Na"]


def _clean(d):
    d = d[~d["quality"].isin(["U"])]
    d = d[~d["tag"].isin(["test-only", "lle-regime"])]
    d = d[(d["T_K"] >= 273.0) & (d["T_K"] <= 633.0)]
    if "P_bar" in d:
        d = d[d["P_bar"].isna() | (d["P_bar"] <= 3500.0)]
    return d.reset_index(drop=True)


def _sf(d):
    return d[IONS].fillna(0.0).abs().sum(axis=1) == 0


def _group(src):
    return src.astype(str).str.replace(r"\s*/.*$", "", regex=True).str.strip()


def build_data(smoke=0, validation=False):
    root = gbb.ensure()
    data = root / "data"
    prov = {"gbb_root": str(root), "files": {}}
    raw = {}
    for f in ("phi_osm", "rho", "psat_ratio", "eps_r", "solubility", "y_h2o"):
        path = data / f"{f}.csv"
        prov["files"][f] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        raw[f] = pd.read_csv(path)
    import subprocess
    for k, pth in (("ms_ecpa", MS_ECPA), ("multisalt", CODE)):
        prov[f"{k}_root"] = str(pth)
        prov[f"{k}_commit"] = subprocess.run(
            ["git", "-C", str(pth), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True).stdout.strip()
    try:
        prov["gbb_commit"] = subprocess.run(
            ["git", "-C", str(root), "describe", "--tags", "--always"],
            capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    B = {}
    phi = _clean(raw["phi_osm"])
    phi = phi.assign(salt=[_salt_of(r)[0] for _, r in phi.iterrows()],
                     m=[_salt_of(r)[1] for _, r in phi.iterrows()])
    p298 = phi[np.isclose(phi["T_K"], 298.15)]
    p298 = p298[~((p298["salt"] == "Na2SO4") & (p298["m"] > SO4_MAX + 1e-9))]
    B["phi298"] = p298
    B["phi373"] = phi[~np.isclose(phi["T_K"], 298.15)]
    rho = _clean(raw["rho"])
    rho = rho.assign(salt=[_salt_of(r)[0] for _, r in rho.iterrows()],
                     m=[_salt_of(r)[1] for _, r in rho.iterrows()])
    B["rho"] = rho
    B["rho_fit"] = rho[rho["T_K"] <= T_SHELL]
    B["rho_shell"] = rho[rho["T_K"] > T_SHELL]
    ps = _clean(raw["psat_ratio"])
    B["psat"] = ps.assign(m=ps["m_Na"].astype(float))
    ep = _clean(raw["eps_r"])
    B["eps"] = ep.assign(m=ep["m_Na"].astype(float))
    sol, yh = _clean(raw["solubility"]), _clean(raw["y_h2o"])
    for gas in ("co2", "ch4"):
        prop = "xc_saltfree" if gas == "co2" else "solubility_molality"
        s = sol[(sol["gas"] == gas) & (sol["property"] == prop)]
        B[f"{gas}_solubility"] = s[~_sf(s)]
        B[f"{gas}_binary"] = s[_sf(s)]
        y = yh[yh["gas"] == gas]
        B[f"{gas}_yh2o_brine"] = y[~_sf(y)]
        B[f"{gas}_yh2o"] = y
    if validation:
        B.update(V.build(root))
    for k in list(B):
        d = B[k].reset_index(drop=True).copy()
        d["source_group"] = _group(d["source"])
        if smoke and len(d) > smoke:
            d = d.iloc[np.linspace(0, len(d) - 1, smoke).astype(int)]
            d = d.reset_index(drop=True)
        B[k] = d
    prov["n"] = {k: int(len(v)) for k, v in B.items()}
    return B, prov


# ---------------------------------------------------------------------------
# parameter binding (python + fortran), per process
# ---------------------------------------------------------------------------

_ENG = None
_KIJ_TRANSFER = {}      # refitted gas-water kij of the slot-swapped transfer gases
_DATA = None
_BOUND = None


def set_cubic(name, water=None):
    """Select the cubic for this process (before any bind/Evaluator)."""
    global CUBIC
    CUBIC = str(name).lower()
    if CUBIC == "srk":
        return
    if CUBIC != "pr":
        raise SystemExit(f"unknown cubic {name!r}")
    if water:
        os.environ["PR_WATER"] = water
    from ms_ecpa_plus import pr as PRF
    pkg = PRF.load()
    PRF.install_plus(pkg)
    MP.PR_FOLLOWS_SRK = True
    C.set_cubic("pr")
    V.CUBIC = "pr"
    V.PR_PARAMS = pkg.parameters


def _engine():
    global _ENG
    if _ENG is None:
        from ms_ecpa_plus.fortran import PlusEngine
        if CUBIC == "pr":
            from ms_ecpa_plus import pr as PRF
            _ENG = PlusEngine(libpath=str(PRF.plus_lib()))
        else:
            _ENG = PlusEngine()
        pr._ENGINE = _ENG          # fitting.predict now drives ms-eCPA+
    return _ENG


_NHYD_BASE = np.array([6.0, 5.0, 6.0, 8.0, 8.0, 5.0])   # ms_ecpa_plus.parameters.Nhyd (Na, Cl, K, Ca, Mg, SO4)


def bind(x, binvals=None):
    """Bind the 56-vector (+ binary/solvation values) into Python and the
    Fortran engine of THIS process."""
    global _BOUND
    key = (tuple(np.asarray(x, float)), tuple(sorted((binvals or {}).items())))
    if _BOUND == key:
        return
    C.tmb()
    MP.restore()
    if VARIANT != "msecpa":
        MP.apply_checkpoint_vector(np.asarray(x, float))
        MP.enable(**VARIANTS[VARIANT])
        if NO_VANTHOFF:
            MP.parameters.HYDRATION_VANTHOFF = False
            MP._refresh_colligative()
        # Test of Paper IV: factor on the number of hydration sites of the
        # anions (Cl, SO4). Unset or 1 = the model of the paper.
        _fa = float(os.environ.get("PAPERIV_NHYD_ANION_SCALE", "1") or 1)
        if _fa != 1.0:
            MP.parameters.Nhyd = _NHYD_BASE * np.array([1.0, _fa, 1.0, 1.0, 1.0, _fa])
            MP._refresh_colligative()
    bv = dict(BIN_PUB)
    bv.update({k: v for k, v in (binvals or {}).items() if k in BIN_NAMES})
    FB.bind_python({k: np.atleast_1d(v) for k, v in bv.items()})
    # CO2-water association scheme (absent keys = four-site)
    _bv = binvals or {}
    MP.parameters.CO2X_MODE = int(_bv.get("CO2X_MODE", 0))
    MP.parameters.CO2X_B = np.array([_bv.get(f"CO2X_B{i}", 0.0) for i in range(3)])
    MP.parameters.CO2X_EPS = float(_bv.get("CO2X_EPS", 0.0))
    global _KIJ_TRANSFER
    _KIJ_TRANSFER = {g: tuple(_bv[f"kij_{g}_{i}"] for i in range(3))
                     for g in V.GAS if f"kij_{g}_0" in _bv}
    from ms_ecpa_plus.fortran import plus_values
    if CUBIC == "pr":
        from ms_ecpa_plus import pr as PRF
        PRF.sync_from_srk()
        d = PRF.collect_par()
    else:
        import gen_params
        d = gen_params.collect()
    d.update(plus_values())
    eng = _engine()
    for k, v in d.items():
        eng.set_param(k, v)
    _BOUND = key


def _psat_aux(T):
    Tc, pc = 647.096, 22.064e6
    tau = 1.0 - T / Tc
    a = (-7.85951783, 1.84408259, -11.7866497, 22.6807411,
         -15.9618719, 1.80122502)
    e = (1.0, 1.5, 3.0, 3.5, 4.0, 7.5)
    return pc * np.exp((Tc / T) * sum(ai * tau ** ei for ai, ei in zip(a, e)))


# ---------------------------------------------------------------------------
# prediction units (run in workers)
# ---------------------------------------------------------------------------

def _predict_unit(block, idx):
    d = _DATA[block].iloc[idx]
    eng = _engine()
    out = np.full(len(d), np.nan)
    if block in ("phi298", "phi373"):
        for k, (_, r) in enumerate(d.iterrows()):
            try:
                out[k] = eng.phi_osm(r["salt"], float(r["m"]), float(r["T_K"]),
                                     float(r["P_bar"]) * 1e5)
            except Exception:
                pass
    elif block.startswith("rho"):
        for k, (_, r) in enumerate(d.iterrows()):
            try:
                out[k] = C.rho_brine(r["salt"], float(r["m"]), float(r["T_K"]),
                                     float(r["P_bar"]))
            except Exception:
                pass
    elif block == "psat":
        for k, (_, r) in enumerate(d.iterrows()):
            T = float(r["T_K"])
            p0 = _psat_aux(T)
            try:
                out[k] = (eng.psat_brine(T, float(r["m"]), p0)
                          / eng.psat_brine(T, 0.0, p0))
            except Exception:
                pass
    elif block == "eps":
        for k, (_, r) in enumerate(d.iterrows()):
            try:
                out[k] = C.eps_r("NaCl", float(r["m"]), float(r["T_K"]),
                                 float(r["P_bar"]) * 1e5)
            except Exception:
                pass
    elif block == "dh_sol":
        for k, (_, r) in enumerate(d.iterrows()):
            mi = np.nan_to_num(np.array([r[c] for c in IONS], float))
            try:
                out[k] = V.dh_sol(eng, float(r["T_K"]), float(r["P_bar"]), mi)
            except Exception:
                pass
        return out
    elif block.startswith("tr_"):
        global _BOUND
        gas = block[3:]
        from ms_ecpa import transfer as TR
        kij = _KIJ_TRANSFER.get(gas, V.GAS[gas]["kij"])
        try:
            for k, (_, r) in enumerate(d.iterrows()):
                mi = np.nan_to_num(np.array([r[c] for c in IONS], float))
                if not V.supported(gas, mi):
                    out[k] = -1.0                   # unsupported marker
                    continue
                try:
                    out[k] = TR.evaluate_engine(eng, gas, float(r["T_K"]), float(r["P_bar"]),
                                                mi, P.R, P.Mw, kij=kij,
                                                abm=V._cubic_abm)[0]
                except RuntimeError:
                    out[k] = np.nan
        finally:
            _BOUND = None                           # engine slot was re-bound
        return out
    else:
        name = {"val_co2_mixed": "co2_solubility", "val_co2_single": "co2_solubility",
                "val_ch4_mixed": "ch4_solubility", "val_ch4_single": "ch4_solubility",
                "val_co2_yh2o": "co2_yh2o", "val_ch4_yh2o": "ch4_yh2o"}.get(block, block)
        for k, (_, r) in enumerate(d.iterrows()):
            try:
                out[k] = pr.predict_family(name, r, "fortran")
            except Exception:
                pass
    out[~np.isfinite(out)] = np.nan
    return out


def _task(args):
    block, idx, x, binvals = args
    bind(x, binvals)
    return block, idx, _predict_unit(block, idx)


class Evaluator:
    def __init__(self, data, workers=None):
        global _DATA
        _DATA = data
        self.data = data
        n = workers or int(os.environ.get("MS_ECPA_WORKERS", "0") or 0)
        if not n:
            n = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                 else (os.cpu_count() or 1))
        self.nw = max(1, int(n))
        self.pool = (ProcessPoolExecutor(self.nw, mp_context=mp.get_context("fork"))
                     if self.nw > 1 else None)

    def predict(self, blocks, x, binvals=None, masks=None):
        """{block: prediction array} for the named blocks at x."""
        units = []
        for b in blocks:
            n = len(self.data[b])
            if n == 0:
                continue
            idx_all = np.arange(n)
            if masks and b in masks:
                idx_all = idx_all[np.asarray(masks[b], bool)]
            k = max(1, min(len(idx_all), 3 * self.nw if n > 50 else self.nw))
            for c in np.array_split(idx_all, k):
                if len(c):
                    units.append((b, c, list(map(float, x)), binvals))
        out = {b: np.full(len(self.data[b]), np.nan) for b in blocks}
        if self.pool is None:
            res = map(_task, units)
        else:
            res = self.pool.map(_task, units, chunksize=1)
        for b, idx, v in res:
            out[b][idx] = v
        return out

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


def rel_dev(pred, obs):
    return np.abs(pred - obs) / np.maximum(np.abs(obs), 1e-300)


def aad(pred, obs, mask=None):
    ok = np.isfinite(pred) & (np.abs(obs) > 0)
    if mask is not None:
        ok &= mask
    n = int(ok.sum())
    tot = int(len(obs) if mask is None else mask.sum())
    if n == 0:
        return float("nan"), 0, tot
    return float(100 * np.mean(rel_dev(pred[ok], obs[ok]))), n, tot


def residuals(pred, obs, budget=BUDGET, mask=None):
    """Exact-AAD residuals (fitting.refit.family_residuals, exact_aad)."""
    if mask is not None:
        pred, obs = pred[mask], obs[mask]
    n = len(obs)
    if n == 0:
        return np.zeros(0)
    rel = np.where(np.isfinite(pred), rel_dev(pred, obs), AAD_CAP)
    rel = np.minimum(rel, AAD_CAP)
    return np.sqrt((budget / n) * np.maximum(rel, AAD_FLOOR))


def score(ev, x, blocks, binvals=None):
    preds = ev.predict(blocks, x, binvals)
    rows = {}
    for b in blocks:
        obs = ev.data[b]["value"].to_numpy(float)
        a, n, tot = aad(preds[b], obs)
        rows[b] = {"aad_pct": a, "n_conv": n, "n": tot}
    return rows, preds


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------

def to_z(x, lo, hi):
    return 1.0 + (np.clip(x, lo, hi) - lo) / (hi - lo)


def from_z(z, lo, hi):
    return lo + (np.clip(z, 1.0, 2.0) - 1.0) * (hi - lo)


def fit_stage(ev, x0, idx, blocks, out_json, *, binvals=None, masks=None,
              max_nfev=None, label="stage"):
    """Exact-AAD least squares on the active indices; checkpoints the best
    point on every improvement (resumable: restart from out_json)."""
    from scipy.optimize import least_squares
    x0 = np.asarray(x0, float).copy()
    lo, hi = LO[idx], HI[idx]
    z0 = to_z(x0[idx], lo, hi)
    obs = {b: ev.data[b]["value"].to_numpy(float) for b in blocks}
    best = {"cost": np.inf}
    t0 = time.perf_counter()
    n_eval = [0]

    def full(z):
        x = x0.copy()
        x[idx] = from_z(z, lo, hi)
        return x

    def fun(z):
        x = full(z)
        preds = ev.predict(blocks, x, binvals, masks)
        r = []
        per = {}
        for b in blocks:
            m = None if not masks or b not in masks else np.asarray(masks[b], bool)
            r.append(residuals(preds[b], obs[b], mask=m))
            per[b] = aad(preds[b], obs[b], m)[0]
        r = np.concatenate(r)
        cost = float(np.dot(r, r))
        n_eval[0] += 1
        if cost < best["cost"]:
            best.update(cost=cost, x=x.tolist(), aad=per, n_eval=n_eval[0])
            Path(out_json).write_text(json.dumps(
                {"label": label, "best": best, "names": NAMES,
                 "active": [int(i) for i in idx], "blocks": list(blocks),
                 "wall_s": time.perf_counter() - t0}, indent=1))
        if n_eval[0] % 10 == 1:
            print(f"  [{label}] eval {n_eval[0]:5d} sum(B*AAD)={cost*100:.4f}"
                  f"  best={best['cost']*100:.4f}  "
                  + " ".join(f"{b}={v:.3f}" for b, v in per.items())
                  + f"  {time.perf_counter()-t0:.0f}s", flush=True)
        return r

    res = least_squares(fun, z0, bounds=(1.0, 2.0), method="trf",
                        diff_step=1e-3, x_scale=1.0, max_nfev=max_nfev,
                        loss="linear")
    xf = full(res.x)
    zf = to_z(xf[idx], lo, hi)
    edge = [NAMES[i] for i, z in zip(idx, zf)
            if abs(z - 1) < 1e-6 or abs(z - 2) < 1e-6]
    info = {"status": int(res.status), "nfev": int(res.nfev),
            "message": str(res.message), "at_bracket_edge": edge,
            "wall_s": time.perf_counter() - t0}
    d = json.loads(Path(out_json).read_text())
    d["final"] = {"x": xf.tolist(), "cost": float(2 * res.cost), **info}
    Path(out_json).write_text(json.dumps(d, indent=1))
    print(f"  [{label}] done status={res.status} nfev={res.nfev} "
          f"edge={edge}", flush=True)
    return np.asarray(best["x"], float), info


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _pad56(x):
    """A 52-vector (phase4 'alls' variants: S_hyd, no T-coefficients) gets
    the pristine ms-eCPA Na/Cl alfa/Talfa appended, which is what those
    variants evaluated with."""
    x = np.asarray(x, float)
    if len(x) == 52:
        pr_ = MP._snapshot()
        x = np.r_[x, pr_["alfa1i"][0], pr_["Talfa1i"][0],
                  pr_["alfa1i"][1], pr_["Talfa1i"][1]]
    return x


def msecpa_vector():
    """The pristine ms-eCPA parameters as a 56-vector (s = 1, E_hyd = 0,
    dU(Na,SO4) = 0). Values outside a bracket are clipped when fitted."""
    pr_ = MP._snapshot()
    R = P.R
    x = np.zeros(NPAR)
    x[0:6] = pr_["Sgi"] * 1e10
    x[6:12] = pr_["Rbi"] * 1e10
    x[12:18] = pr_["Uref1i"] / (1000.0 * R)
    x[18] = pr_["poli"][4] * 1e40
    x[19:25] = pr_["B_Peni"]
    x[27:33] = pr_["A_U3i"] / 1000.0
    x[33:39] = pr_["B_U3i"] / 1000.0
    x[39:45] = pr_["A_U2i"] / 1000.0
    x[45:51] = pr_["B_U2i"] / 1000.0
    x[51] = 1.0
    x[52:56] = [pr_["alfa1i"][0], pr_["Talfa1i"][0],
                pr_["alfa1i"][1], pr_["Talfa1i"][1]]
    return x


def load_x(spec):
    """X.json -> 56-vector; accepts checkpoint (x_best), stage output
    (best.x / final.x) or a bare list; 'msecpa' gives msecpa_vector()."""
    if spec == "msecpa":
        return msecpa_vector()
    d = json.loads(Path(spec).read_text())
    if isinstance(d, list):
        return _pad56(d)
    for path in (("x_best",), ("best", "x"), ("x",)):
        o = d
        try:
            for p in path:
                o = o[p]
            return _pad56(o)
        except (KeyError, TypeError):
            continue
    raise ValueError(f"no 56-vector in {spec}")


def load_bin(spec):
    if not spec:
        return None
    d = json.loads(Path(spec).read_text())
    out = {k: float(np.ravel(d[k])[0]) for k in BIN_NAMES if k in d}
    # scheme / transfer keys: CO2X_MODE, CO2X_B0..2, CO2X_EPS, kij_<gas>_0..2
    for k, v in d.items():
        if k.startswith("CO2X_") or k.startswith("kij_"):
            out[k] = float(np.ravel(v)[0])
    return out


OLD_PAPER_IV = {   # validate_allst_a.json (legacy data subset, legacy route)
    "phi298": 2.241, "phi373": 3.043, "rho": 0.729, "psat": 0.406,
    "eps": 19.906, "co2_solubility": 6.491, "ch4_solubility": 7.311}


def objective_table(rows):
    s1 = sum(rows[b]["aad_pct"] for b in STAGE1_BLOCKS if b in rows
             and np.isfinite(rows[b]["aad_pct"]))
    s2 = sum(rows[b]["aad_pct"] for g in STAGE2_BLOCKS for b in STAGE2_BLOCKS[g]
             if b in rows and rows[b]["n"] and np.isfinite(rows[b]["aad_pct"]))
    return {"stage1_sum_aad": s1, "stage2_sum_aad": s2, "total_sum_aad": s1 + s2,
            "stage1_blocks": list(STAGE1_BLOCKS)}


ALL_SCORED = STAGE1_ALL + ("rho_shell", "rho") + \
    STAGE2_BLOCKS["co2"] + STAGE2_BLOCKS["ch4"] + \
    ("co2_binary", "ch4_binary", "co2_yh2o", "ch4_yh2o")


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def cmd_score(a, ev):
    x = load_x(a.x)
    rows, _ = score(ev, x, ALL_SCORED, load_bin(a.bin))
    out = {"x_file": a.x, "bin_file": a.bin, "aad": rows,
           "objective": objective_table(rows), "old_paper_iv": OLD_PAPER_IV}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for b, r in rows.items():
        print(f"  {b:16s} {r['aad_pct']:8.3f} %  conv {r['n_conv']}/{r['n']}")
    print(out["objective"])


def cmd_gate(a, ev):
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    table = {}
    for c in a.cand:
        name, rest = c.split("=", 1)
        xf, _, bf = rest.partition(":")
        t0 = time.perf_counter()
        rows, _ = score(ev, load_x(xf), ALL_SCORED, load_bin(bf or None))
        table[name] = {"x_file": xf, "bin_file": bf or None, "aad": rows,
                       "objective": objective_table(rows),
                       "wall_s": time.perf_counter() - t0}
        print(f"[gate] {name}: {table[name]['objective']}  "
              f"({table[name]['wall_s']:.0f}s)", flush=True)
        (outd / "gate.json").write_text(json.dumps(table, indent=1))
    best = min(table, key=lambda k: table[k]["objective"]["total_sum_aad"])
    table["_best"] = best
    (outd / "gate.json").write_text(json.dumps(table, indent=1))
    print("[gate] best:", best)


def cmd_stage1(a, ev):
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    x0 = load_x(a.start)
    tag = "start"
    if a.jitter:
        rng = np.random.default_rng(a.jitter)
        z = to_z(x0[STAGE1_IDX], LO[STAGE1_IDX], HI[STAGE1_IDX])
        z = np.clip(z + rng.normal(0, 0.05, z.size), 1.02, 1.98)
        x0[STAGE1_IDX] = from_z(z, LO[STAGE1_IDX], HI[STAGE1_IDX])
        tag = f"jitter{a.jitter}"
    if a.tag:
        tag = f"{a.tag}_{tag}"
    binv = load_bin(a.bin)
    idx1 = STAGE1_IDX
    if a.fixed_du:
        x0[IDX_DU_NASO4] = DU_NASO4_FIXED_KK
        idx1 = idx1[idx1 != IDX_DU_NASO4]
    if NO_VANTHOFF:
        x0[IDX_EHYD] = 0.0
        idx1 = idx1[idx1 != IDX_EHYD]
    fixed = {}
    for spec in (a.fix or []):
        # --fix NAME=VALUE (vector units, e.g. dU_NaSO4_kK=-3.0); the value
        # may lie outside the bracket, it is held, not fitted.
        nm, val = spec.split("=")
        i = NAMES.index(nm)
        x0[i] = float(val)
        fixed[nm] = float(val)
        idx1 = idx1[idx1 != i]
    if fixed:
        tag = tag + "_fix_" + "_".join(f"{k}{v:g}" for k, v in fixed.items())
    if VARIANT != "final":
        pr_ = MP._snapshot()
        x0[IDX_TCOEF] = [pr_["alfa1i"][0], pr_["Talfa1i"][0],
                         pr_["alfa1i"][1], pr_["Talfa1i"][1]]
        drop = list(IDX_TCOEF)
        if VARIANT in ("baseline", "A", "B", "C"):
            x0[IDX_S] = 1.0
            drop.append(IDX_S)
        if not VARIANTS[VARIANT]["vanthoff"]:
            x0[IDX_EHYD] = 0.0
            drop.append(IDX_EHYD)
        idx1 = np.asarray([i for i in idx1 if i not in drop], int)
        tag = f"{VARIANT}_{tag}"
    if a.blocks:
        tag = tag + "_only_" + "_".join(STAGE1_BLOCKS)
    before, _ = score(ev, x0, ALL_SCORED[:7], binv)
    xb, info = fit_stage(ev, x0, idx1, STAGE1_BLOCKS,
                         outd / f"stage1_{tag}_progress.json", binvals=binv,
                         max_nfev=a.max_nfev, label=f"s1-{tag}")
    after, _ = score(ev, xb, ALL_SCORED, binv)
    Path(outd / f"stage1_{tag}.json").write_text(json.dumps(
        {"start": a.start, "jitter": a.jitter, "bin_file": a.bin, "x": xb.tolist(),
         "fixed": fixed, "variant": VARIANT,
         "active": [NAMES[i] for i in idx1],
         "names": NAMES, "before": before, "after": after, "fit": info,
         "objective": objective_table(after), "old_paper_iv": OLD_PAPER_IV},
        indent=1))
    for b in after:
        print(f"  {b:16s} {before.get(b, {}).get('aad_pct', float('nan')):8.3f}"
              f" -> {after[b]['aad_pct']:8.3f}")


def cmd_stage2(a, ev):
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    x = load_x(a.start)
    binv = load_bin(a.bin)
    gases = [a.gas] if a.gas else ["co2", "ch4"]
    masks, held, tag = None, None, "full"
    if a.loso_gas:
        gases = [a.loso_gas]
        fam = f"{a.loso_gas}_solubility"
        srcs = sorted(ev.data[fam]["source_group"].unique())
        src = srcs[a.loso_index]
        tag = f"loso_{a.loso_gas}_{a.loso_index:02d}{a.tag}"
        masks = {b: (ev.data[b]["source_group"] != src).to_numpy()
                 for b in STAGE2_BLOCKS[a.loso_gas]}
        held = {b: ~m for b, m in masks.items()}
        print(f"[loso] holding out {src!r}: "
              + ", ".join(f"{b}={int(h.sum())}" for b, h in held.items()),
              flush=True)
    info = {}
    frozen = []
    for g in gases:
        blocks = tuple(b for b in STAGE2_BLOCKS[g] if len(ev.data[b]))
        idx = GAS_IDX[g]
        if a.freeze_unidentified and masks is not None:
            # An ion with no brine row left in the training set has no data
            # to fix its gas-ion energies; hold them at the starting (full-fit)
            # values instead of letting them drift (see Stoessell diagnosis).
            keep = []
            for i in idx:
                ion = IONS[(i - 27) % 6]
                has = any(((ev.data[b][ion].fillna(0) > 0).to_numpy()
                           & np.asarray(masks[b], bool)).any() for b in blocks)
                (keep if has else frozen).append(i)
            idx = np.asarray(keep, int)
        x, info[g] = fit_stage(ev, x, idx, blocks,
                               outd / f"stage2_{tag}_{g}_progress.json",
                               binvals=binv, masks=masks, max_nfev=a.max_nfev,
                               label=f"s2-{tag}-{g}")
    res = {"start": a.start, "x": x.tolist(), "names": NAMES, "fit": info,
           "frozen_unidentified": [NAMES[i] for i in frozen],
           "bin_file": a.bin, "old_paper_iv": OLD_PAPER_IV}
    if held is not None:
        preds = ev.predict(list(held), x, binv)
        res["heldout_source"] = src
        res["heldout"] = {b: dict(zip(("aad_pct", "n_conv", "n"),
                                      aad(preds[b], ev.data[b]["value"].to_numpy(float),
                                          held[b]))) for b in held}
        res["train"] = {b: dict(zip(("aad_pct", "n_conv", "n"),
                                    aad(preds[b], ev.data[b]["value"].to_numpy(float),
                                        masks[b]))) for b in held}
    else:
        rows, _ = score(ev, x, ALL_SCORED, binv)
        res["after"] = rows
        res["objective"] = objective_table(rows)
    Path(outd / f"stage2_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in res if k in ("heldout", "objective")},
                     indent=1))


def cmd_select(argv):
    """select DIR OUT.json: copy the stage-1 result with the lowest fitted
    objective (sum of stage-1 block AADs) to OUT.json. No model needed."""
    d, out = Path(argv[0]), Path(argv[1])
    cands = sorted(d.glob("stage1_*.json"))
    cands = [c for c in cands if not c.name.endswith("_progress.json")]
    if not cands:
        raise SystemExit(f"no stage-1 results in {d}")
    sc = {c.name: json.loads(c.read_text())["objective"]["stage1_sum_aad"]
          for c in cands}
    best = min(sc, key=sc.get)
    res = json.loads((d / best).read_text())
    res["selected_from"] = sc
    out.write_text(json.dumps(res, indent=1))
    print("stage-1 objectives:", sc, "-> selected", best)


def cmd_select_final(argv):
    """select-final OUT.json RESULT.json ...: of several completed chains
    (stage-2 / joint results with an 'objective'), copy the one with the
    lowest total fitted objective (stage-1 + stage-2 block AADs) to OUT.json.
    Missing files (failed chains) are skipped and listed. No model needed."""
    out, files = Path(argv[0]), [Path(f) for f in argv[1:]]
    sc, missing = {}, []
    for f in files:
        if not f.exists():
            missing.append(str(f))
            continue
        sc[str(f)] = json.loads(f.read_text())["objective"]["total_sum_aad"]
    if not sc:
        raise SystemExit(f"no chain results among {argv[1:]}")
    best = min(sc, key=sc.get)
    res = json.loads(Path(best).read_text())
    res["selected_from"] = sc
    res["selected"] = best
    res["missing"] = missing
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("chain objectives:", sc, "-> selected", best, "missing", missing)


def cmd_validate(a, ev):
    """Report-only validation of one parameter set (never fitted)."""
    x = load_x(a.x)
    binv = load_bin(a.bin)
    preds = ev.predict(V.BLOCKS, x, binv)
    rows = {}
    for b in V.BLOCKS:
        d = ev.data[b]
        p = preds[b]
        obs = d["value"].to_numpy(float) if len(d) else np.zeros(0)
        if b.startswith("tr_"):
            unsup = p == -1.0
            p = np.where(unsup, np.nan, p)
        else:
            unsup = np.zeros(len(d), bool)
        ok = np.isfinite(p)
        r = {"n": int(len(d)), "n_unsupported": int(unsup.sum()),
             "n_unsolved": int((~ok & ~unsup).sum()), "n_scored": int(ok.sum())}
        if ok.any():
            if b in V.ABS_BLOCKS:
                dev = p[ok] - obs[ok]
                r.update(mad_kJ_mol=float(np.mean(np.abs(dev))),
                         bias_kJ_mol=float(np.mean(dev)))
            else:
                r["aad_pct"] = float(100 * np.mean(np.abs(p[ok] / obs[ok] - 1)))
                sg = d.loc[ok, "source_group"].to_numpy()
                rel = np.abs(p[ok] / obs[ok] - 1)
                r["by_source"] = {s_: [float(100 * rel[sg == s_].mean()),
                                       int((sg == s_).sum())]
                                  for s_ in sorted(set(sg))}
        rows[b] = r
        print(f"  {b:16s} {r}", flush=True)
    Path(a.out).write_text(json.dumps(
        {"x_file": a.x, "bin_file": a.bin, "validation": rows,
         "predictions": {b: [None if not np.isfinite(v) else float(v)
                             for v in preds[b]] for b in V.BLOCKS}}, indent=1))


#: Joint CH4 refit (author-approved 2026-09-25): CH4 gas-ion energies plus
#: the Na and SO4 water-ion parameters (sigma, R_Born, dU_w, B_Pen), the
#: global hydration scale S_hyd and energy E_hyd, and the Na T-coefficients,
#: against every stage-1 block AND CH4 brine solubility, so a CH4 gain
#: cannot silently cost the colligative/density fit.
JOINT_CH4_IDX = np.r_[[0, 5, 6, 11, 12, 17, 19, 24, 26, 51, 52, 53],
                      GAS_IDX["ch4"]]


def cmd_joint(a, ev):
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    x0 = load_x(a.start)
    binv = load_bin(a.bin)
    blocks = STAGE1_BLOCKS + ("ch4_solubility",)
    before, _ = score(ev, x0, ALL_SCORED, binv)
    jidx = JOINT_CH4_IDX
    if NO_VANTHOFF:
        x0[IDX_EHYD] = 0.0
        jidx = jidx[jidx != IDX_EHYD]
    xb, info = fit_stage(ev, x0, jidx, blocks,
                         outd / "joint_ch4_progress.json", binvals=binv,
                         max_nfev=a.max_nfev, label="joint-ch4")
    after, _ = score(ev, xb, ALL_SCORED, binv)
    Path(outd / "joint_ch4.json").write_text(json.dumps(
        {"start": a.start, "x": xb.tolist(), "names": NAMES,
         "active": [NAMES[i] for i in jidx], "no_vanthoff": NO_VANTHOFF, "blocks": list(blocks),
         "before": before, "after": after, "fit": info,
         "objective": objective_table(after)}, indent=1))
    for b in after:
        print(f"  {b:16s} {before[b]['aad_pct']:8.3f} -> {after[b]['aad_pct']:8.3f}")


def cmd_predict(a, ev):
    """Per-row predictions of the named blocks at one parameter set (and
    variant) -> CSV with the data columns plus 'pred' and 'block'."""
    x = load_x(a.x)
    blocks = [b for b in a.blocks.split(",") if b]
    preds = ev.predict(blocks, x, load_bin(a.bin))
    frames = []
    for b in blocks:
        d = ev.data[b].copy()
        d["pred"] = preds[b] if len(d) else []
        d["block"] = b
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out.attrs = {}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write(f"# x={a.x} variant={VARIANT} blocks={a.blocks}\n")
        out.to_csv(fh, index=False)
    print("wrote", a.out, len(out))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "select":
        return cmd_select(argv[1:])
    if argv and argv[0] == "select-final":
        return cmd_select_final(argv[1:])
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("gate", "stage1", "stage2", "score", "validate", "joint",
              "predict"):
        s = sub.add_parser(n)
        s.add_argument("--smoke", type=int, default=0,
                       help="subsample every block to at most N rows")
        s.add_argument("--workers", type=int, default=0)
        s.add_argument("--bin", default=None,
                       help="JSON with binary/solvation values (default: published)")
        if n == "gate":
            s.add_argument("--cand", nargs="+", required=True)
            s.add_argument("--out", required=True)
        s.add_argument("--fixed-ehyd", type=float, default=None,
                       help="round 5: only 0 is accepted; E_hyd/R = 0 with the "
                            "van 't Hoff law off (Maribo-Mogensen 1/rho_w,sat(T))")
        s.add_argument("--fixed-du", action="store_true",
                       help="round 3: dU(Na,SO4)/R fixed at DU_NASO4_FIXED_KK")
        s.add_argument("--epsr-report-only", action="store_true",
                       help="round 2: eps_r scored but not in the objective")
        if n in ("score", "validate", "predict"):
            s.add_argument("--x", required=True)
            s.add_argument("--out", required=True)
        s.add_argument("--variant", choices=tuple(VARIANTS), default="final",
                       help="model variant (see VARIANTS)")
        s.add_argument("--cubic", choices=("srk", "pr"), default="srk",
                       help="srk = ms-eCPA+ (default); pr = ms-eCPA+-PR")
        s.add_argument("--pr-water", default=None,
                       help="PR water set file name in ms_ecpa_plus/pr/params "
                            "(default pr_water.json = set A)")
        s.add_argument("--gas-kij", default=None,
                       help="JSON {gas: [A, B, C]} overriding the transfer-gas "
                            "k12(T) of validation_iv.GAS (PR binary fits)")
        if n == "predict":
            s.add_argument("--blocks", required=True,
                           help="comma-separated block names")
            s.add_argument("--with-validation", action="store_true")
        if n in ("stage1", "stage2", "joint"):
            s.add_argument("--start", required=True)
            s.add_argument("--out", required=True)
            s.add_argument("--max-nfev", type=int, default=None)
        if n == "stage1":
            s.add_argument("--jitter", type=int, default=0)
            s.add_argument("--tag", default="")
            s.add_argument("--fix", nargs="*", default=None)
            s.add_argument("--blocks", default=None,
                           help="comma-separated stage-1 objective blocks "
                                "(single-property refits)")
        if n == "stage2":
            s.add_argument("--gas", choices=("co2", "ch4"), default=None)
            s.add_argument("--loso-gas", choices=("co2", "ch4"), default=None)
            s.add_argument("--loso-index", type=int, default=0)
            s.add_argument("--freeze-unidentified", action="store_true",
                           help="LOSO: hold gas-ion energies of ions absent "
                                "from the training fold at the start values")
            s.add_argument("--tag", default="")
            s.add_argument("--fix", nargs="*", default=None)
    a = ap.parse_args(argv)
    set_cubic(a.cubic, a.pr_water)
    if a.gas_kij:
        for g, k in json.loads(Path(a.gas_kij).read_text()).items():
            V.GAS[g]["kij"] = tuple(float(v) for v in k)
    global STAGE1_BLOCKS, VARIANT
    VARIANT = a.variant
    global NO_VANTHOFF
    if a.fixed_ehyd is not None:
        if a.fixed_ehyd != 0.0:
            raise SystemExit("--fixed-ehyd: only 0 (law off) is implemented")
        if VARIANT != "final":
            raise SystemExit("--fixed-ehyd applies to the final form only")
        NO_VANTHOFF = True
    if a.epsr_report_only:
        STAGE1_BLOCKS = tuple(b for b in STAGE1_ALL if b != "eps")
    if getattr(a, "blocks", None) and a.cmd == "stage1":
        STAGE1_BLOCKS = tuple(a.blocks.replace("+", ",").split(","))
    data, prov = build_data(a.smoke, validation=(
        a.cmd == "validate" or getattr(a, "with_validation", False)))
    prov["variant"] = VARIANT
    prov["cubic"] = CUBIC
    if CUBIC == "pr":
        from ms_ecpa_plus import pr as PRF
        Pp = PRF.load().parameters
        prov["pr_water"] = Pp.WATER_SOURCE
        prov["pr_cubic_values"] = {k: float(getattr(Pp, k)) for k in PRF.CUBIC_NAMES}
        prov["gas_kij"] = {g: list(V.GAS[g]["kij"]) for g in V.GAS}
    prov["stage1_objective_blocks"] = list(STAGE1_BLOCKS)
    print("data:", json.dumps(prov), flush=True)
    ev = Evaluator(data, a.workers or None)
    print("workers:", ev.nw, flush=True)
    try:
        {"gate": cmd_gate, "stage1": cmd_stage1, "stage2": cmd_stage2,
         "score": cmd_score, "validate": cmd_validate,
         "joint": cmd_joint, "predict": cmd_predict}[a.cmd](a, ev)
    finally:
        ev.close()


if __name__ == "__main__":
    main()
