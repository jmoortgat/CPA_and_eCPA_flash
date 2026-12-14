"""Parameter sets for the Paper IV water-content / critical-curve figures.

Each set is (variant, 56-vector spec, binary/solvation JSON, label, style).
  PUB  ms-eCPA as published (Papers II/III), four-site CO2 scheme, every
       ms-eCPA+ switch off (refit_iv VARIANT 'msecpa').
  V2   ms-eCPA+, CO2 one acceptor site, m-CR1 energy eps_w/2, beta(T).
  V6   ms-eCPA+, CO2 one acceptor site, constant beta and fitted energy.
  S13  ms-eCPA+ with the four-site scheme refit with y_H2O (control only).
For V2/V6/S13 the brine sets are the final chain sets
  RES/<chain>/allst_a/joint/stage2/stage2_full.json
with the binary file RES/bin_v2_<key>_pubkij.json (published transfer-gas
kij, refit CH4 kij). PUB and V2 are the sets of the paper; PUB/V2 here use the
published parameter files (paths.FINAL_X, paths.FINAL_BIN).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths                                           # noqa: E402  (sys.path, ECPA_GBB)
import refit_iv as R                                   # noqa: E402

WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73",
        "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
CHAIN = {"V2": "chain_V2", "V6": "chain", "S13": "chain_S13"}
STYLE = {  # label, colour, line style, marker
    "PUB": ("ms-eCPA", WONG[0], "-", "o"),
    "V2": ("ms-eCPA+", WONG[5], "--", "s"),
    "V6": ("ms-eCPA+ V6", WONG[6], "-.", "^"),
    "S13": ("four-site refit (control)", WONG[3], ":", "D"),
}


class ParamSet:
    def __init__(self, key, res):
        res = Path(res)
        self.key = key
        self.label, self.color, self.ls, self.marker = STYLE[key]
        if key == "PUB":
            self.variant, self.xspec, self.binv, self.has_brine = "msecpa", "msecpa", None, True
            self.src = "published ms-eCPA parameters"
            return
        self.variant = "final"
        self.binv = R.load_bin(str(res / f"bin_v2_{key}_pubkij.json"))
        st = res / CHAIN[key] / "allst_a" / "joint" / "stage2" / "stage2_full.json"
        self.has_brine = st.exists()
        self.xspec = str(st)
        rel = lambda p: str(Path(p).resolve().relative_to(paths.PAPER))
        self.src = f"x={rel(st)}; bin={rel(res / f'bin_v2_{key}_pubkij.json')}; no_vanthoff"

    def bind(self):
        R.VARIANT = self.variant
        # ms-eCPA+ (R5 onwards): van 't Hoff law off, Delta_wj = s/rho_w,sat(T)
        R.NO_VANTHOFF = self.variant != "msecpa"
        R._BOUND = None
        R.bind(R.load_x(self.xspec), self.binv)


_CUR = None


def ensure(ps):
    """Bind ps in this process (cached by key)."""
    global _CUR
    if _CUR != (ps.key, ps.xspec):
        ps.bind()
        _CUR = (ps.key, ps.xspec)


def get_sets(keys, res):
    return [ParamSet(k, res) for k in keys]


def describe(sets):
    return {s.key: {"label": s.label, "variant": s.variant, "src": s.src,
                    "has_brine": s.has_brine,
                    "bin": s.binv} for s in sets}


def dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: (
        o.tolist() if isinstance(o, np.ndarray) else float(o))))
