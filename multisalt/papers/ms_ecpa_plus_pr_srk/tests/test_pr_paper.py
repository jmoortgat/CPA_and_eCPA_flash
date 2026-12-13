"""Checks of the PR paper folder.

1. The fit records hold exactly the published final parameters (params/published/.../final.json).
2. With GasBrineBench v1.2.0 available (ECPA_GBB_V12 or the cache of gbb12.py), the summaries
   rebuilt from the stored fits equal the stored compare.json and controls.json.
Run: python -m pytest papers/ms_ecpa_plus_pr_srk/tests (from multisalt/).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
SCRIPTS = PAPER / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _published(sub):
    fin = json.loads((ROOT / "params" / "published" / sub / "final.json").read_text())
    v = dict(zip(fin["x56"]["names"], fin["x56"]["x"]))
    v.update({k: x for k, x in fin["binaries"].items() if k != "CO2X_MODE"})
    for g, t in fin["transfer"].items():
        v.update({f"tr_{g}_k{i}": k for i, k in enumerate(t["kij"])})
        if "s_nacl" in t:
            v[f"tr_{g}_snacl"] = t["s_nacl"]
        if "s_k" in t:
            v[f"tr_{g}_sk"] = t["s_k"]
    for ion, b in fin["born_laws"].items():
        v.update({f"born_{k}_{ion}": b[k] for k in ("b1", "b2", "dA", "dC")})
    return fin, v


@pytest.mark.parametrize("model,sub", [("srk", "ms_ecpa_plus"), ("pr", "ms_ecpa_plus_pr")])
def test_fit_records_are_the_published_parameters(model, sub):
    import fits
    rec = fits.record(model)
    fin, v = _published(sub)
    assert rec["exported_from"]["checkpoint_md5"] == fin["source"]["checkpoint_md5"]
    assert rec["x_best"] == {n: v[n] for n in rec["x_best"]}
    assert [b["name"] for b in rec["brackets"]] == rec["param_names"]


def _gbb_available():
    import gbb12
    if os.environ.get("ECPA_GBB_V12"):
        return True
    return (gbb12._cache() / "data" / "solubility.csv").exists()


def _same(a, b, skip=("config", "runs", "provenance")):
    if isinstance(a, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a if k not in skip)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b


@pytest.mark.skipif(not _gbb_available(), reason="GasBrineBench v1.2.0 not available locally")
@pytest.mark.parametrize("script,out,args", [
    ("make_compare.py", "compare.json", ["summarize"]),
    ("controls_compare.py", "controls.json", []),
])
def test_summaries_reproduce(tmp_path, script, out, args):
    for m in ("srk", "pr"):        # make_compare reads the model-only files next to its output
        (tmp_path / f"model_{m}.json").write_text((PAPER / "results_cache" / f"model_{m}.json").read_text())
    subprocess.run([sys.executable, str(SCRIPTS / script), *args, str(tmp_path / out)],
                   check=True, cwd=SCRIPTS, capture_output=True)
    new = json.loads((tmp_path / out).read_text())
    ref = json.loads((PAPER / "results_cache" / out).read_text())
    assert _same(new, ref)


def test_fold_records():
    """Ten fold fits per model; only the PR fold-2 fit differs between the two fold sets."""
    import fits
    for m in ("srk", "pr"):
        a, b = fits.fold_records(m, False), fits.fold_records(m, True)
        assert [f["fold"] for f in a] == list(range(10))
        diff = [k for k in range(10) if a[k]["x_best"] != b[k]["x_best"]]
        assert diff == ([2] if m == "pr" else [])
