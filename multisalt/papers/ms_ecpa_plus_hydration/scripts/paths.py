"""Folders of the Paper IV scripts, and the database version they use.

Every script of this folder imports this module first. It

* puts ``multisalt/`` (ms_ecpa, ms_ecpa_plus) and ``multisalt/ms_ecpa_plus/refit/``
  (refit_iv, binary_iv, validation_iv) on the import path;
* names the folders of the stored fits (``FITS``), of the model results
  (``CACHE``), of the reference data (``DATA``) and of the outputs (``FIG``, ``TAB``;
  ``PAPERIV_FIG`` and ``PAPERIV_TAB`` override them);
* points ``ECPA_GBB`` at GasBrineBench v1.1.1, the database version of the paper,
  unless ``ECPA_GBB`` is already set. The copy in the cache of ``ms_ecpa.gbb``
  is used, and fetched if it is missing or at another revision.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent                                   # multisalt/papers/ms_ecpa_plus_hydration
MULTISALT = PAPER.parents[1]                          # multisalt/
REFIT = MULTISALT / "ms_ecpa_plus" / "refit"
for p in (HERE, REFIT, MULTISALT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("MS_ECPA_ROOT", str(MULTISALT))

FITS = PAPER / "fits"
RES = FITS / "paperIV_refit_2026_09"                  # gas-free stage and model variants
V2R = FITS / "paperIV_v2_2026_09"                     # brine chains, CO2 schemes, binaries
CACHE = PAPER / "results_cache"
DATA = PAPER / "data"
FIG = Path(os.environ.get("PAPERIV_FIG", PAPER / "figures"))
TAB = Path(os.environ.get("PAPERIV_TAB", PAPER / "tables"))

#: the published ms-eCPA+ parameters (identical to the final fit of the paper)
PUB = MULTISALT / "params" / "published" / "ms_ecpa_plus"
FINAL_X = PUB / "x56.json"
FINAL_BIN = PUB / "binaries.json"
#: the final brine chain as stored (same 56 values as FINAL_X)
CHAIN_FINAL = V2R / "chain_V2" / "allst_a" / "joint" / "stage2" / "stage2_full.json"


def pin_gbb():
    """Set ECPA_GBB to GasBrineBench v1.1.1 (fetched into the cache if needed)."""
    if os.environ.get("ECPA_GBB"):
        return Path(os.environ["ECPA_GBB"])
    from ms_ecpa import gbb
    root = gbb.cache_dir()
    if not (gbb.is_checkout(root) and gbb.local_rev(root) == gbb.PINNED_COMMIT):
        gbb.acquire(root, gbb.PINNED_REF)
    os.environ["ECPA_GBB"] = str(root)
    return root


pin_gbb()
