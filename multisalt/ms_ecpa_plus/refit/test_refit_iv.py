"""Regression checks for the Paper IV refit driver.

    python -m pytest -q ms_ecpa_plus/refit      (from multisalt/)

Data rules and the objective. The published Paper IV parameters are checked
against the paper's numbers in params/published/PAPER_IV_CHECK.md (regenerate
with ``refit_iv.py predict --variant final --fixed-ehyd 0``).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refit_iv as R  # noqa: E402



@pytest.fixture(scope="module")
def ev():
    data, _ = R.build_data()
    e = R.Evaluator(data, 4)
    yield e
    e.close()


def test_data_rules(ev):
    for b in ("co2_solubility", "ch4_solubility", "co2_yh2o_brine", "ch4_yh2o_brine"):
        d = ev.data[b]
        assert not d["tag"].isin(["test-only", "lle-regime"]).any()
        assert not d["quality"].eq("U").any()
    assert ev.data["rho_fit"]["T_K"].max() <= R.T_SHELL
    assert ev.data["rho_shell"]["T_K"].min() > R.T_SHELL


def test_exact_aad_objective():
    obs = np.array([1.0, 2.0, 4.0])
    pred = np.array([1.1, np.nan, 4.0])
    r = R.residuals(pred, obs)
    # sum r^2 = mean(min(rel,1)) with the non-converged row charged 1
    assert abs(np.dot(r, r) - (0.1 + 1.0 + 1e-8) / 3) < 1e-12
