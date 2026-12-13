#!/usr/bin/env python3
"""Write the fit records of this folder from the output of the benchmark's refit runs.

The two final models and the five control fits of the PR paper were fitted with the refit
driver of the gas-brine EoS benchmark (bench/run_refit.py; the same data, objective and ten
laboratory folds for every model) and each fit was rescored on every data point of
GasBrineBench v1.2.0. This script keeps, for each of the seven models:

  <label>.json                the all-data fit (parameters, objective, rows fitted), with
                              the paths, host and job names of the cluster run removed;
  <label>_predictions.parquet the model values: for the all-data fit (fold = -1) at every
                              data point, for each of the ten fold fits (fold = 0..9) at the
                              points that fold held out (the only ones the paper scores);
                              columns fold, pos (row number in gbb12.load_rows), status,
                              pred, dev, dev_kind.
Each record also holds the ten fold fits ("folds": parameters, objective, rows fitted). For
ms-eCPA+(PR), "fold2_rerun" is the second fit of fold 2 in the control run (FINAL_v12_r3);
the paper's fold-spread and Born-radius tables used it, while its cross-validation scores
use "folds"[2]. The other folds of the two runs are identical (checked here).

pred and dev are stored as the numbers the paper's scripts read from the score files
(pandas read_csv, then to_numeric). Nothing else of the score files is needed: the data
columns are those of gbb12.load_rows, checked here row by row.

The records of the two final models also get the bracket of every free parameter, from the
benchmark entrant that fitted them (free_param_spec), for the parameter tables.

usage: BENCH_CODE=<benchmark>/code python3 export_fits.py FINAL_DIR CONTROLS_DIR KCONST_DIR
  (FINAL_v12, FINAL_v12_r3 and FINAL_v12_kconst2 of the cluster runs)
"""
import glob
import os
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import cvlib  # noqa: E402
import gbb12  # noqa: E402

START = "warm"
#: label -> (run folder index, benchmark entrant)
RUNS = {"srk": (0, "ecpa_plus_v2_born_f"), "pr": (0, "ecpa_plus_pr_born_f"),
        "srk_noborn": (1, "ecpa_plus_v2_noborn_f"), "pr_noborn": (1, "ecpa_plus_pr_noborn_f"),
        "srk_sym": (1, "ecpa_plus_v2_born_sym_f"),
        "srk_kconst": (2, "ecpa_plus_v2_born_kconst_f"),
        "pr_kconst": (2, "ecpa_plus_pr_born_kconst_f")}
DROP = ("host", "slurm_job_id", "slurm_nodelist", "interpreter", "python")


def _clean(v):
    """Cluster paths -> '<run>/...' ; host and job fields removed."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items() if k not in DROP}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    if isinstance(v, str):
        return re.sub(r"/(home|Users|scratch|work)/[^\s\"']*?/Claude_code/[^/\s\"']+/", "<run>/", v)
    return v


def _fold(run, ent, k):
    """The fold-k fit: parameters, objective and number of rows fitted."""
    ck = run / f"refit_{ent}_G2_{START}_f{k}.json"
    raw = ck.read_bytes()
    c = json.loads(raw)
    return dict(fold=k, x_best=c["x_best"], z_best=c["z_best"], cost=c["cost"],
                n_rows_fit=c["n_rows_fit"], n_rows_total=c["n_rows_total"],
                aad_best=c["aad_best"], ls=c["ls"], nfev_total=c["nfev_total"], checkpoint=f"{run.name}/{ck.name}",
                checkpoint_md5=hashlib.md5(raw).hexdigest())


def _score(run, ent, fold):
    sub = ent + ("" if fold is None else f"_f{fold}") + f"_{START}"
    f = glob.glob(str(run / "G2_rescore" / sub / "*_score.csv"))
    assert len(f) == 1, f"{run}/{sub}"
    return pd.read_csv(f[0], keep_default_na=False, low_memory=False)


def main(dirs):
    rows = gbb12.load_rows()
    gmap, fmap = cvlib.source_group_map(), cvlib.fold_map()
    for label, (i, ent) in RUNS.items():
        run = dirs[i]
        ck = run / f"refit_{ent}_G2_{START}.json"
        raw = ck.read_bytes()
        rec = _clean(json.loads(raw))
        rec["exported_from"] = dict(entrant=ent, checkpoint=ck.name,
                                    checkpoint_md5=hashlib.md5(raw).hexdigest())
        if label in ("srk", "pr"):          # one process per cubic (as the entrants require)
            code = ("import json,sys; sys.path.insert(0, sys.argv[1]); "
                    "from bench.models import get_model; "
                    "print(json.dumps([dict(name=f.name, lo=f.lo, hi=f.hi) "
                    "for f in get_model(sys.argv[2]).free_param_spec()]))")
            out = subprocess.run([sys.executable, "-c", code, os.environ["BENCH_CODE"], ent],
                                 check=True, capture_output=True, text=True).stdout
            rec["brackets"] = json.loads(out.strip().splitlines()[-1])
            assert [b["name"] for b in rec["brackets"]] == rec["param_names"], label
        rec["folds"] = [_fold(run, ent, k) for k in range(10)]
        if label == "pr":
            # The SI fold-spread and Born-radius tables read the fold fits of the control run,
            # whose PR fold-2 fit is a separate (rerun) fit; every other fold is identical.
            rer = _fold(dirs[1], ent, 2)
            assert rer["x_best"] != rec["folds"][2]["x_best"]
            rec["fold2_rerun"] = rer
        for k in range(10):
            if label in ("srk", "pr"):
                c = _fold(dirs[1], ent, k)
                same = c["x_best"] == rec["folds"][k]["x_best"]
                assert same or (label, k) == ("pr", 2), (label, k)
        text = json.dumps(rec, indent=1)
        left = re.findall(r"/(?:home|Users)/[^\s\"]+", text)
        assert not left, left[:3]
        (HERE / f"{label}.json").write_text(text + "\n")
        parts, cvc = [], None
        for fold in [None] + list(range(10)):
            d = _score(run, ent, fold)
            assert (d.row_id.astype(str).to_numpy() == rows.row_id.to_numpy()).all(), (label, fold)
            keep = np.ones(len(d), bool)
            if fold is not None:
                p = cvlib._prep(d, gmap)
                if cvc is None:
                    cvc = cvlib.cv_cells(p)
                keep = np.zeros(len(d), bool)
                keep[p.index[cvlib.heldout_mask(p, fold, fmap, cvc).to_numpy()]] = True
            d = d[keep]
            parts.append(pd.DataFrame({
                "fold": np.int8(-1 if fold is None else fold),
                "pos": np.flatnonzero(keep).astype(np.int32),
                "status": d.status.astype(str),
                "pred": pd.to_numeric(d.pred, errors="coerce").astype(float),
                "dev": pd.to_numeric(d.dev, errors="coerce").astype(float),
                "dev_kind": d.dev_kind.astype(str)}))
        out = pd.concat(parts, ignore_index=True)
        rec["exported_from"]["row_ids_md5"] = hashlib.md5(
            "|".join(rows.row_id).encode()).hexdigest()
        (HERE / f"{label}.json").write_text(json.dumps(rec, indent=1) + "\n")
        out.to_parquet(HERE / f"{label}_predictions.parquet", index=False, compression="zstd")
        print(label, ck.name, rec["exported_from"]["checkpoint_md5"], len(out))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main([Path(a) for a in sys.argv[1:]])
