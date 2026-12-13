"""The one way the PR paper's scripts get a model: ms-eCPA+ (SRK) or ms-eCPA+(PR), the Born(T)
versions with the final parameters of the paper.

    import model_bind as MB
    ent, E = MB.bind("srk")          # the model and its compiled engine, parameters bound
    MB.provenance()                  # dict stored in every results file

The model is ms_ecpa_plus.model.load("ms-eCPA+ Born(T)") or load("ms-eCPA+(PR) Born(T)"),
whose parameters are params/published/ms_ecpa_plus[_pr]/final.json (the all-data fits in
../fits). ``ent`` offers the calls the scripts make, with the conventions of the fits:
solubility(gas, T [K], P [bar], mi) in mol/kg water, y_h2o(gas, T, P, mi), phi_osm(T, P, mi)
for single salts, psat_brine(T, mi) in bar, rho_brine(T, P, mi) in kg/m3, dh_sol("co2", T,
P [MPa], mi) in kJ/mol; a call that has no solution raises RuntimeError. SRK and PR need
separate processes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
KERNEL = PAPER.parent                    # multisalt/: ms_ecpa, ms_ecpa_plus, params, paperIV_refit
if str(KERNEL) not in sys.path:
    sys.path.insert(0, str(KERNEL))
NAME = {"srk": "ms-eCPA+ Born(T)", "pr": "ms-eCPA+(PR) Born(T)"}
FIT = {"srk": "srk", "pr": "pr"}
_STATE = {}


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _sha(repo):
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


class FreeParam:
    def __init__(self, name, lo, hi):
        self.name, self.lo, self.hi = name, lo, hi


class Entrant:
    """The final model with the call signatures of the fits."""

    def __init__(self, model):
        from ms_ecpa_plus.model import load
        self.model = model
        self.M = load(NAME[model])

    def _bind(self):
        return self.M._bind()

    @staticmethod
    def _mi6(mi):
        mi = np.nan_to_num(np.asarray(mi, float))
        if mi.shape != (6,):
            raise ValueError("mi must be the 6-ion molality vector")
        return mi

    def _transfer(self, gas, T, P, mi, want_y):
        from ms_ecpa import transfer as TR
        M = self.M
        eng = M._bind()
        try:
            m, y = TR.evaluate_engine(eng, gas, float(T), float(P), np.asarray(mi, float),
                                      M._R.P.R, M._R.P.Mw, abm=M._V._cubic_abm,
                                      **M._transfer[gas])
        except RuntimeError:
            return float("nan")
        return float(y if want_y else m)

    def solubility(self, gas, T_K, P_bar, mi):
        mi, M = self._mi6(mi), self.M
        if gas in ("co2", "ch4"):
            M._bind()
            xsf = M._FP.solubility(float(T_K), float(P_bar), mi, gas, "fortran")
            if not np.isfinite(xsf):
                raise RuntimeError(f"{gas} flash: no split at T={T_K} K, P={P_bar} bar")
            if gas == "co2":
                return float(xsf * (1.0 / M.Mw) / (1.0 - xsf))
            return float(xsf / ((1.0 - xsf) * M._R.P.Mw))
        if gas in M._transfer:
            v = self._transfer(gas, T_K, P_bar, mi, want_y=False)
            if not np.isfinite(v) or v <= 0:
                raise RuntimeError(f"{gas} transfer flash unsolved at T={T_K} K, P={P_bar} bar")
            return v
        raise ValueError(f"gas {gas!r} has no parameters")

    def y_h2o(self, gas, T_K, P_bar, mi):
        mi, M = self._mi6(mi), self.M
        if gas in ("co2", "ch4"):
            M._bind()
            yw = M._FP.y_h2o(float(T_K), float(P_bar), mi, gas, "fortran")
            if not np.isfinite(yw):
                raise RuntimeError(f"{gas} flash: no gas-phase water at T={T_K} K, P={P_bar} bar")
            return float(yw)
        if gas in M._transfer:
            v = self._transfer(gas, T_K, P_bar, mi, want_y=True)
            if not np.isfinite(v):
                raise RuntimeError(f"{gas} transfer flash unsolved at T={T_K} K, P={P_bar} bar")
            return v
        raise ValueError(f"gas {gas!r} has no parameters")

    def rho_brine(self, T_K, P_bar, mi):
        v = self.M.density(float(T_K), float(P_bar), self._mi6(mi))
        if not np.isfinite(v):
            raise RuntimeError(f"rho_brine failed T={T_K} P={P_bar}")
        return float(v)

    def phi_osm(self, T_K, P_bar, mi):
        from ms_ecpa_plus.final import _single_salt
        ss = _single_salt(self._mi6(mi))
        if ss is None:
            raise ValueError("phi_osm: single salts only")
        eng = self._bind()
        v = eng.phi_osm(ss[0], ss[1], float(T_K), float(P_bar) * 1e5)
        if not np.isfinite(v):
            raise RuntimeError(f"phi_osm failed {ss} T={T_K}")
        return float(v)

    def psat_brine(self, T_K, mi):
        v = self.M.psat(float(T_K), self._mi6(mi))
        if not np.isfinite(v) or v <= 0:
            raise RuntimeError(f"psat_brine failed T={T_K}")
        return float(v)

    def dh_sol(self, gas, T_K, P_MPa, mi):
        if gas != "co2":
            raise ValueError("dh_sol: CO2 only")
        v = self.M.dissolution_enthalpy(float(T_K), float(P_MPa) * 10.0, self._mi6(mi))
        if not np.isfinite(v):
            raise RuntimeError(f"dh_sol failed T={T_K} P={P_MPa} MPa")
        return float(v)

    def free_param_spec(self):
        """The fitted parameters with the brackets of the fit (../fits/<model>.json)."""
        import fits
        return [FreeParam(b["name"], b["lo"], b["hi"]) for b in fits.record(FIT[self.model])["brackets"]]


def bind(model):
    """(model, engine) of `model` ('srk' or 'pr') at the final parameters."""
    if _STATE.get("model") not in (None, model):
        raise RuntimeError("SRK and PR need separate processes")
    if "ent" not in _STATE:
        _STATE.update(model=model, ent=Entrant(model))
    ent = _STATE["ent"]
    return ent, ent._bind()


def provenance():
    """What every results file records: model, parameters, code and data versions."""
    import gbb12
    from ms_ecpa_plus.final import FILES
    m = _STATE.get("model")
    pf = FILES[m]
    return dict(model=m, name=NAME[m], params_file=str(pf.relative_to(KERNEL)),
                params_md5=_md5(pf), fit_md5=json.loads(pf.read_text())["source"]["checkpoint_md5"],
                code_sha=_sha(KERNEL), data=f"GasBrineBench {gbb12.PINNED_REF} "
                                             f"({gbb12.PINNED_COMMIT[:7]})")
