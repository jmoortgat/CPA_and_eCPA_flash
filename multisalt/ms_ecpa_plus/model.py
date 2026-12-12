"""The published models as objects with one method per property.

    from ms_ecpa_plus.model import load
    plus = load("ms-eCPA+")          # explicit ion hydration, one-site CO2
    base = load("ms-eCPA")           # the earlier model, same library
    m, y_w = plus.solubility("co2", 323.15, 100.0, brine(Na=1, Cl=1))

Both models run on the compiled library ``libecpa_plus`` (build it once with
``bash ms_ecpa_plus/fortran/build.sh``). With every hydration switch off that
library is ms-eCPA, so one build serves both models. Each model owns its own
engine, so the two can be used side by side.

The final parameters of the PR paper and the gas-brine EoS benchmark load the same way,
``load("ms-eCPA+ Born(T)")`` and ``load("ms-eCPA+(PR) Born(T)")``; see
:mod:`ms_ecpa_plus.final` (one cubic per process).

The brine density, the static permittivity and the bound-water fractions are
evaluated by the Python route of :mod:`ms_ecpa_plus.colligative`. That route reads
the module-level parameters, which hold one model at a time; each of these methods
first binds its own model (:meth:`Model.activate`).

Units: T in K, P in bar, molalities in mol per kg of water. Ion vectors are ordered
Na+, Cl-, K+, Ca2+, Mg2+, SO4 2-. Three-component vectors are ordered H2O, CH4, CO2.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import ms_ecpa.parameters as P
from ms_ecpa import transfer as _TR

import ms_ecpa_plus as MP
from . import colligative as C
from . import parameters as _prm

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "params" / "published"
IONS = ("Na", "Cl", "K", "Ca", "Mg", "SO4")
#: neutral salts as (ion index, stoichiometric number) pairs
SALTS = {"NaCl": ((0, 1), (1, 1)), "KCl": ((2, 1), (1, 1)),
         "CaCl2": ((3, 1), (1, 2)), "MgCl2": ((4, 1), (1, 2)),
         "Na2SO4": ((0, 2), (5, 1)), "K2SO4": ((2, 2), (5, 1)),
         "MgSO4": ((4, 1), (5, 1))}
Z_FEED = (0.05, 0.10, 0.02, 0.20, 0.30)       # feed gas fractions tried in turn
_BIN_NAMES = ("Ak13", "Bk13", "Ck13", "AS13", "BS13", "CS13", "Ak12", "Bk12", "Ck12")
_BIN_PRISTINE = {k: float(getattr(P, k)) for k in _BIN_NAMES}
_ACTIVE = None


def brine(Na=0.0, Cl=0.0, K=0.0, Ca=0.0, Mg=0.0, SO4=0.0):
    """Ion molalities [mol/kg water] in package order. Must be electroneutral."""
    mi = np.array([Na, Cl, K, Ca, Mg, SO4], dtype=float)
    q = mi @ np.array([1, -1, 1, 2, 2, -2.0])
    if abs(q) > 1e-9 * max(1.0, mi.sum()):
        raise ValueError(f"brine is not electroneutral (net charge {q:g} mol/kg)")
    return mi


def salt(name, m):
    """Ion molalities of a single salt at molality m, e.g. salt("CaCl2", 1.5)."""
    mi = np.zeros(6)
    for j, nu in SALTS[name]:
        mi[j] += nu * float(m)
    return mi


def psat_water(T):
    """IAPWS-95 auxiliary equation for the saturation pressure of water [Pa]. It only
    places the search bracket of the brine vapor pressure."""
    Tc, pc = 647.096, 22.064e6
    tau = 1.0 - T / Tc
    a = (-7.85951783, 1.84408259, -11.7866497, 22.6807411, -15.9618719, 1.80122502)
    e = (1.0, 1.5, 3.0, 3.5, 4.0, 7.5)
    return pc * np.exp((Tc / T) * sum(ai * tau ** ei for ai, ei in zip(a, e)))


class Model:
    """One published model. Create with :func:`load`."""

    def __init__(self, name, engine, x=None, binaries=None):
        self.name = name
        self.eng = engine
        self._x = None if x is None else np.asarray(x, float)
        self._bin = dict(binaries or {})
        self.R = float(engine.get_param("R")[0])
        self.Mw = float(engine.get_param("Mw")[0])

    def __repr__(self):
        return f"<Model {self.name}>"

    # ------------------------------------------------------------ Python state
    def activate(self):
        """Bind this model into the Python modules (needed by the Python routes)."""
        global _ACTIVE
        if _ACTIVE is self:
            return
        from . import final as _final
        if _final._LOADED.get("cubic") == "pr":
            raise RuntimeError("this process holds the PR model; load the SRK models "
                               "in a separate process")
        from fitting import blocks as FB
        C.tmb()
        MP.restore()
        bv = dict(_BIN_PRISTINE)
        if self._x is not None:
            MP.apply_checkpoint_vector(self._x)
            MP.enable(vanthoff=False)       # Delta_wj = s / rho_w,sat(T)
            bv.update({k: v for k, v in self._bin.items() if k in _BIN_NAMES})
        FB.bind_python({k: np.atleast_1d(v) for k, v in bv.items()})
        _prm.CO2X_MODE = int(self._bin.get("CO2X_MODE", 0))
        _prm.CO2X_B = np.array([self._bin.get(f"CO2X_B{i}", 0.0) for i in range(3)])
        _prm.CO2X_EPS = float(self._bin.get("CO2X_EPS", 0.0))
        MP._refresh_colligative()
        _ACTIVE = self

    # ------------------------------------------------------------ phase split
    def flash(self, T, P, z, mi):
        """Stability test and two-phase flash. z = feed mole fractions of (H2O, CH4,
        CO2), without the ions. Returns a dict: phases (1 or 2), tpd_min, and for two
        phases x_aq (true mole fractions, ions included in the total), y_gas, mi_aq,
        K, beta, Z_aq, Z_gas."""
        r = self.eng.stability_flash(float(T), float(P), np.asarray(z, float),
                                     np.asarray(mi, float))
        out = {"phases": int(r["phases"]), "tpd_min": float(r["tpd_min"])}
        f = r["flash"]
        if out["phases"] == 2 and r["has_flash"] and f.get("converged"):
            out.update({k: (np.array(v) if np.ndim(v) else v) for k, v in f.items()})
        elif out["phases"] == 2:
            out["phases"] = 0                      # split found but not converged
        return out

    def _split(self, slot, T, P, mi):
        for zg in Z_FEED:
            z = np.zeros(3)
            z[0], z[slot] = 1.0 - zg, zg
            f = self.flash(T, P, z, mi)
            if f["phases"] != 2:
                continue
            xw, xg = float(f["x_aq"][0]), float(f["x_aq"][slot])
            if xw + xg <= 0 or abs(xg / (xw + xg) - zg) < 1e-3 * zg:
                continue                           # the feed copied, not a split
            return xg / (xw * self.Mw), float(f["y_gas"][0])
        return float("nan"), float("nan")

    def solubility(self, gas, T, P, mi=None):
        """(molality of the gas in the aqueous phase [mol/kg water], mole fraction of
        water in the gas-rich phase) at T [K], P [bar] for the brine mi.

        gas: "co2" or "ch4" (fitted), or "n2", "h2", "c2h6", "c3h8" (the CH4 slot
        is re-bound to the gas, with ion energies transferred from CH4; H2 uses the
        energies of Coelho et al. 2025). NaN when the model predicts a single phase.
        Raises ms_ecpa.transfer.Unsupported for a brine outside a transfer gas's
        range (N2, H2: NaCl; C2H6, C3H8: NaCl and KCl)."""
        gas = gas.lower()
        mi = np.zeros(6) if mi is None else np.asarray(mi, float)
        if gas in ("co2", "ch4"):
            return self._split(2 if gas == "co2" else 1, T, P, mi)
        if gas not in ("n2", "h2", "c2h6", "c3h8"):
            raise ValueError(f"no parameters for {gas!r}")
        try:
            return _TR.evaluate_engine(self.eng, gas, float(T), float(P), mi,
                                       self.R, self.Mw)
        except RuntimeError:
            return float("nan"), float("nan")

    # ------------------------------------------------------------ gas-free brine
    def phi_osm(self, salt_name, m, T=298.15, P=1.0):
        """Osmotic coefficient of a single-salt brine."""
        return self.eng.phi_osm(salt_name, float(m), float(T), float(P) * 1e5)

    def water_activity(self, salt_name, m, T=298.15, P=1.0):
        nu = sum(n for _, n in SALTS[salt_name])
        return float(np.exp(-self.phi_osm(salt_name, m, T, P) * nu * m * self.Mw))

    def psat(self, T, mi=None):
        """Vapor pressure of the brine [bar]."""
        mi = np.zeros(6) if mi is None else np.asarray(mi, float)
        return self.eng.psat_brine_mi(float(T), mi, psat_water(float(T)))

    def density(self, T, P, mi=None):
        """Mass density of the gas-free brine [kg/m3] (Python route)."""
        self.activate()
        mi = np.zeros(6) if mi is None else np.asarray(mi, float)
        return float(C.rho_brine_mi(mi, float(T), float(P)))

    def permittivity(self, m, T=298.15, P=1.0, salt_name="NaCl"):
        """Static relative permittivity of a single-salt brine (Python route)."""
        self.activate()
        return float(C.eps_r(salt_name, float(m), float(T), float(P) * 1e5))

    def bound_water(self, T, P, mi):
        """Water bound to the ions at T, P in the gas-free brine mi.

        Returns (free, n_bound): the fraction of water molecules that are not bound
        to an ion, and the mean number of water molecules bound per ion (six values).
        For ms-eCPA, which has no bound water, it returns (1, zeros)."""
        self.activate()
        mi = np.asarray(mi, float)
        if not _prm.HYDRATION_EPSR or mi.sum() == 0:
            return 1.0, np.zeros(6)
        t = C.tmb()
        n = np.concatenate(([t.N_W], mi))
        V = C.solve_V(n, float(T), float(P) * 1e5)
        ch = n / (V + np.dot(n[1:], C._pen(float(T))))
        free, free_sites = C._theta(ch[0], ch[1:], C._delta(float(T)))
        return float(free), 2.0 * _prm.Nhyd * (1.0 - free_sites)

    # ------------------------------------------------------------ fugacity, enthalpy
    def lnphi_aq(self, x_aq, mi, T, P):
        """ln of the fugacity coefficients (H2O, CH4, CO2) in the brine. x_aq are the
        true mole fractions, which sum to less than 1 because of the ions."""
        return np.array(self.eng.lnphi_aq(np.asarray(x_aq, float), np.asarray(mi, float),
                                          float(T), float(P) * 1e5)[0])

    def lnphi_gas(self, y, T, P):
        return np.array(self.eng.lnphi_gas(np.asarray(y, float), float(T),
                                           float(P) * 1e5)[0])

    def dissolution_enthalpy(self, T, P, mi=None, xc=1e-4, dT=0.2):
        """Enthalpy of dissolution of CO2 at high dilution [kJ/mol]:
        Delta H = -R T^2 d/dT (ln phi_CO2 in the brine - ln phi of pure CO2) at fixed
        P and composition, by a central difference."""
        mi = np.zeros(6) if mi is None else np.asarray(mi, float)
        xw = (1.0 - xc) / (1.0 + self.Mw * mi.sum() * (1.0 - xc))
        x = np.array([xw, 0.0, xc * (1.0 - self.Mw * mi.sum() * xw)])
        y = np.array([0.0, 0.0, 1.0])
        d = [self.lnphi_aq(x, mi, T + s * dT, P)[2] - self.lnphi_gas(y, T + s * dT, P)[2]
             for s in (1, -1)]
        return float(-self.R * T * T * (d[0] - d[1]) / (2 * dT) / 1000.0)

    # ------------------------------------------------------------ parameters
    def parameters(self):
        """The ion parameters as a dict of name -> six values (Na, Cl, K, Ca, Mg, SO4),
        plus the hydration scale s and the hydration numbers."""
        g = self.eng.get_param
        out = {"sigma [A]": np.array(g("Sgi")) * 1e10,
               "R_Born [A]": np.array(g("Rbi")) * 1e10,
               "dU_w/R [K]": np.array(g("Uref1i")) / self.R,
               "B_Pen [cm3/mol]": np.array(g("B_Peni")),
               "N_hyd": np.array(g("Nhyd")),
               "s": float(g("S_hyd")[0])}
        return out


def load(name="ms-eCPA+", library=None):
    """Load a published model.

    "ms-eCPA+"               Paper IV parameters (default)
    "ms-eCPA"                Papers II/III parameters
    "ms-eCPA+ Born(T)"       final SRK parameters (PR paper, gas-brine EoS benchmark)
    "ms-eCPA+(PR) Born(T)"   final PR parameters (PR paper, gas-brine EoS benchmark);
                             "ms-eCPA+(PR)" is the same model

    The Born(T) models run on refit_iv's process-wide engine (see ms_ecpa_plus.final);
    the SRK and the PR model need separate processes."""
    key = name.lower().replace(" ", "")
    if key in ("ms-ecpa+born(t)", "ms-ecpa+(srk)born(t)"):
        from .final import FinalModel
        return FinalModel("srk")
    if key in ("ms-ecpa+(pr)born(t)", "ms-ecpa+(pr)"):
        from .final import FinalModel
        return FinalModel("pr")
    from .fortran import PlusEngine, LIB
    lib = Path(library) if library else LIB
    if not lib.exists():
        raise FileNotFoundError(
            f"{lib} not found. Build it with: bash ms_ecpa_plus/fortran/build.sh")
    if key in ("ms-ecpa+", "ms_ecpa_plus", "plus"):
        d = PUBLISHED / "ms_ecpa_plus"
        return Model("ms-eCPA+", PlusEngine(lib, d / "ms_ecpa_plus.par"),
                     x=json.loads((d / "x56.json").read_text())["x"],
                     binaries=json.loads((d / "binaries.json").read_text()))
    if key in ("ms-ecpa", "ms_ecpa", "base"):
        return Model("ms-eCPA", PlusEngine(lib, PUBLISHED / "ms_ecpa" / "ms_ecpa.par"))
    raise ValueError(f"unknown model {name!r}; use 'ms-eCPA+', 'ms-eCPA', "
                     "'ms-eCPA+ Born(T)' or 'ms-eCPA+(PR) Born(T)'")
