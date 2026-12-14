"""Checks of the Paper IV folder.

1. The published parameters (params/published/ms_ecpa_plus/x56.json, binaries.json) are those
   of the final fit stored in fits/.
2. The tables regenerate from results_cache/ and fits/, with the published values of the rows
   that do not depend on the rounding of the physical constants.
Run: python -m pytest papers/ms_ecpa_plus_hydration/tests (from multisalt/).
"""
import json
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
SCRIPTS = PAPER / "scripts"
PUB = ROOT / "params" / "published" / "ms_ecpa_plus"
V2R = PAPER / "fits" / "paperIV_v2_2026_09"

TABLES = ["tab_targets", "tab_validation", "tab_params", "tab_gasparams", "tab_bincoef",
          "tab_si_bpen", "tab_si_schemes", "tab_persalt", "tab_frontier", "tab_brine_y",
          "tab_configs", "tab_free_params", "tab_gas", "tab_binary"]


def test_published_parameters_are_the_final_fit():
    x = json.loads((PUB / "x56.json").read_text())
    fit = json.loads((V2R / "chain_V2" / "allst_a" / "joint" / "stage2" / "stage2_full.json").read_text())
    assert x["names"] == fit["names"] and x["x"] == fit["x"]
    assert json.loads((PUB / "binaries.json").read_text()) == json.loads((V2R / "bin_v2_V2_pubkij.json").read_text())


def test_tables_regenerate(tmp_path):
    for s in ("make_tables.py", "make_tab_bincoef.py"):
        subprocess.run([sys.executable, str(SCRIPTS / s), str(tmp_path)], check=True, cwd=SCRIPTS,
                       capture_output=True)
    for t in TABLES:
        assert (tmp_path / f"{t}.tex").exists(), t
    val = (tmp_path / "tab_validation.tex").read_text()
    # rows of Table 2 that do not change with the constants
    assert "& 209 & 1.66\\% & 1.20\\% \\\\" in val
    assert "& 22 & 0.56 & 0.82 \\\\" in val
    assert "& 1833 & --- & 6.45\\% (7.06\\%) \\\\" in val
    assert "& 445 & --- & 10.35\\% (8.30\\%) \\\\" in val
    num = json.loads((tmp_path / "numbers.json").read_text())
    assert num["loso_ch4_split"]["pooled_held_out"]["n"] == 445
