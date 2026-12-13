"""The final ms-eCPA+ and ms-eCPA+(PR): the Born(T) versions of the PR paper and Paper V.

    from ms_ecpa_plus.model import load
    pr = load("ms-eCPA+(PR) Born(T)")     # or "ms-eCPA+ Born(T)" for the SRK model
    m, y_w = pr.solubility("co2", 323.15, 100.0, salt("CaCl2", 2.0))

Parameters: params/published/ms_ecpa_plus[_pr]/final.json (written by
params/published/make_final.py from the final all-data refit). They are bound exactly as the
fits bound them: ms_ecpa_plus/refit/refit_iv.bind with the Paper IV route settings of the final
model (van 't Hoff law off, hydration variant "final"), then the Born(T) laws of Ca2+ and Mg2+
(ms_ecpa_plus.born). Every property follows the same route as in the fits and in the papers'
tables. Libraries: build libecpa_plus (``bash ms_ecpa_plus/fortran/build.sh``) for the SRK
model and libecpa_plus_pr (``PLUS=1 bash ms_ecpa_plus/pr/fortran/build.sh``) for the PR model.

One process holds one cubic: the SRK and the PR model cannot be loaded in the same Python
process (the route code keeps the cubic in module state). Use two processes to compare them.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from .model import Model, ROOT, PUBLISHED

FILES = {"srk": PUBLISHED / "ms_ecpa_plus" / "final.json",
         "pr": PUBLISHED / "ms_ecpa_plus_pr" / "final.json"}
PR_WATER = "pr_water_epsSRK.json"
BORN_ION_INDEX = {"Ca": 3, "Mg": 4}
_LOADED = {}


def _routes(cubic):
    """refit_iv, validation_iv and fitting.predict, configured for `cubic` (once per process)."""
    if _LOADED:
        if _LOADED["cubic"] != cubic:
            raise RuntimeError(f"this process already holds the {_LOADED['cubic'].upper()} "
                               f"model; load the {cubic.upper()} model in a separate process")
        return _LOADED["R"], _LOADED["V"], _LOADED["FP"]
    os.environ.setdefault("MS_ECPA_ROOT", str(ROOT))
    os.environ.setdefault("MS_ECPA_BACKEND", "python")
    p = str(ROOT / "ms_ecpa_plus" / "refit")
    if p not in sys.path:
        sys.path.insert(0, p)
    import refit_iv as R
    if getattr(R, "CUBIC", "srk") != "srk" or getattr(R, "_ENG", None) is not None:
        raise RuntimeError("refit_iv is already configured in this process")
    if cubic == "pr":
        R.set_cubic("pr", PR_WATER)
    R.NO_VANTHOFF = True
    R.VARIANT = "final"
    import validation_iv as V
    from fitting import predict as FP
    _LOADED.update(cubic=cubic, R=R, V=V, FP=FP)
    return R, V, FP


_SALT_PATTERN = {"NaCl": np.array([1.0, 1.0, 0, 0, 0, 0]),
                 "KCl": np.array([0, 1.0, 1.0, 0, 0, 0]),
                 "CaCl2": np.array([0, 2.0, 0, 1.0, 0, 0]),
                 "MgCl2": np.array([0, 2.0, 0, 0, 1.0, 0]),
                 "Na2SO4": np.array([2.0, 0, 0, 0, 0, 1.0])}


def _single_salt(mi):
    """(salt, molality) when mi is one of the five single salts, else None."""
    for name, pat in _SALT_PATTERN.items():
        m = mi.max() / pat.max()
        if np.allclose(mi, m * pat, rtol=1e-9, atol=1e-12):
            return name, float(m)
    return None


class FinalModel(Model):
    """ms-eCPA+ Born(T) or ms-eCPA+(PR) Born(T). Create with ms_ecpa_plus.model.load."""

    def __init__(self, cubic):
        cubic = cubic.lower()
        rec = json.loads(FILES[cubic].read_text())
        R, V, FP = _routes(cubic)
        assert list(rec["x56"]["names"]) == list(R.NAMES), "56-vector order"
        self.cubic = cubic
        self._R, self._V, self._FP = R, V, FP
        self._x56 = np.asarray(rec["x56"]["x"], float)
        self._binv = dict(rec["binaries"])
        if cubic == "pr":
            # the PR fits carried the published PR transfer kij as binary keys
            kij = json.loads((PUBLISHED / "ms_ecpa_plus_pr" / "transfer_kij.json").read_text())
            self._binv.update({f"kij_{g}_{i}": float(kij[g][i]) for g in kij for i in range(3)})
        self._transfer = {g: {"kij": tuple(t["kij"]),
                              **{k: t[k] for k in ("s_nacl", "s_k") if k in t}}
                          for g, t in rec["transfer"].items()}
        self._born = {BORN_ION_INDEX[ion]: tuple(float(v[k]) for k in ("b1", "b2", "dA", "dC"))
                      for ion, v in rec["born_laws"].items()}
        self.record = rec
        eng = self._bind()
        super().__init__(rec["model"], eng, x=self._x56, binaries=self._binv)

    def _bind(self):
        """Bind the parameters into the Python modules and the compiled engine (cached)."""
        from . import born
        from . import model as M
        R = self._R
        if M._ACTIVE is not self:          # another model rebound the Python modules
            R._BOUND = None
            R._born_applied = None
            M._ACTIVE = self
        R.bind(self._x56, self._binv)
        eng = R._engine()
        key = (R._BOUND, id(eng))
        if getattr(R, "_born_applied", None) != key:
            born.apply(self._born, eng, pr=(self.cubic == "pr"))
            R._born_applied = key
        return eng

    def activate(self):
        self._bind()

    # ------------------------------------------------------------ phase split
    def flash(self, T, P, z, mi):
        self._bind()
        return super().flash(T, P, z, mi)

    def solubility(self, gas, T, P, mi=None):
        """(molality of the gas in the aqueous phase [mol/kg water], mole fraction of water
        in the gas-rich phase). CO2 and CH4: the feed ladder of the fits
        (fitting.predict); N2, H2, C2H6, C3H8: transferred from CH4 with the fitted
        transfer parameters. NaN when the model predicts no split."""
        gas = gas.lower()
        mi = np.zeros(6) if mi is None else np.nan_to_num(np.asarray(mi, float))
        eng = self._bind()
        if gas in ("co2", "ch4"):
            xsf = self._FP.solubility(float(T), float(P), mi, gas, "fortran")
            yw = self._FP.y_h2o(float(T), float(P), mi, gas, "fortran")
            # the operation order of the papers' tables (CO2: x n_w / (1 - x), n_w = 1/Mw)
            if not np.isfinite(xsf):
                m = float("nan")
            elif gas == "co2":
                m = xsf * (1.0 / self.Mw) / (1.0 - xsf)
            else:
                m = xsf / ((1.0 - xsf) * self.Mw)
            return float(m), float(yw)
        if gas not in self._transfer:
            raise ValueError(f"no parameters for {gas!r}")
        from ms_ecpa import transfer as TR
        try:
            return TR.evaluate_engine(eng, gas, float(T), float(P), mi, self._R.P.R,
                                      self._R.P.Mw, abm=self._V._cubic_abm,
                                      **self._transfer[gas])
        except RuntimeError:
            return float("nan"), float("nan")

    # ------------------------------------------------------------ gas-free brine
    def phi_osm(self, salt_name, m, T=298.15, P=1.0):
        self._bind()
        return super().phi_osm(salt_name, m, T, P)

    def psat(self, T, mi=None):
        """Vapor pressure of the brine [bar]."""
        eng = self._bind()
        mi = np.zeros(6) if mi is None else np.nan_to_num(np.asarray(mi, float))
        return float(eng.psat_brine_mi(float(T), mi, self._R._psat_aux(float(T))))

    def density(self, T, P, mi=None):
        """Mass density of the gas-free brine [kg/m3]: the single-salt route for water and
        single salts (as in the fits), the six-ion route for mixed brines."""
        from . import colligative as C
        self._bind()
        mi = np.zeros(6) if mi is None else np.nan_to_num(np.asarray(mi, float))
        ss = ("NaCl", 0.0) if mi.sum() == 0 else _single_salt(mi)
        if ss is None:
            return float(C.rho_brine_mi(mi, float(T), float(P)))
        return float(C.rho_brine(ss[0], ss[1], float(T), float(P)))

    def permittivity(self, m, T=298.15, P=1.0, salt_name="NaCl"):
        self._bind()
        return super().permittivity(m, T, P, salt_name)

    def bound_water(self, T, P, mi):
        self._bind()
        return super().bound_water(T, P, mi)

    # ------------------------------------------------------------ fugacity, enthalpy
    def lnphi_aq(self, x_aq, mi, T, P):
        self._bind()
        return super().lnphi_aq(x_aq, mi, T, P)

    def lnphi_gas(self, y, T, P):
        self._bind()
        return super().lnphi_gas(y, T, P)

    def dissolution_enthalpy(self, T, P, mi=None, xc=1e-4, dT=0.2):
        """Enthalpy of dissolution of CO2 at high dilution [kJ/mol], by the route of the
        papers (Koschel comparison): central difference dT = 0.2 K at xc = 1e-4."""
        if (xc, dT) != (1e-4, 0.2):
            return super().dissolution_enthalpy(T, P, mi, xc, dT)
        eng = self._bind()
        mi = np.zeros(6) if mi is None else np.nan_to_num(np.asarray(mi, float))
        return float(self._V.dh_sol(eng, float(T), float(P), mi))

    def parameters(self):
        self._bind()
        out = super().parameters()
        out["Born(T) laws (b1, b2, dA, dC)"] = {ion: self._born[i]
                                                for ion, i in BORN_ION_INDEX.items()}
        out["transfer"] = self._transfer
        return out
