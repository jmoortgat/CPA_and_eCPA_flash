"""The fits of the PR paper: parameters, objective and the model value at every data point.

    import fits
    rec = fits.record("srk")          # all-data fit of ms-eCPA+ (SRK): x_best, cost, rows fitted
    d = fits.score_frame("pr")        # every GasBrineBench v1.2.0 row with status, pred, dev
    d = fits.score_frame("pr", 3)     # fold 3 fit: values at the points fold 3 held out

Labels: srk, pr (the final models) and the controls srk_noborn, pr_noborn (no Born(T) law),
srk_sym (SRK with the pure-component treatment of the PR model), srk_kconst, pr_kconst
(k13, beta13 and k12 held constant). Records and values are in ../fits (see export_fits.py).
A fold frame holds every row; rows the fold did not hold out have status "not-held-out".
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import gbb12

FITS = Path(__file__).resolve().parents[1] / "fits"
LABELS = ("srk", "pr", "srk_noborn", "pr_noborn", "srk_sym", "srk_kconst", "pr_kconst")
_ROWS = {}
_PRED = {}


def record(label):
    """The all-data fit of `label` (dict: x_best, param_names, cost, n_rows_fit, ...)."""
    return json.loads((FITS / f"{label}.json").read_text())


def record_path(label):
    return FITS / f"{label}.json"


def _rows():
    if "d" not in _ROWS:
        d = gbb12.load_rows()
        want = record("srk")["exported_from"]["row_ids_md5"]
        have = hashlib.md5("|".join(d.row_id).encode()).hexdigest()
        if have != want:
            raise RuntimeError("the rows of GasBrineBench differ from those of the fits")
        _ROWS["d"] = d
    return _ROWS["d"]


def score_frame(label, fold=None):
    """Data rows with the model columns status, pred, dev, dev_kind of one fit."""
    if label not in _PRED:
        _PRED[label] = pd.read_parquet(FITS / f"{label}_predictions.parquet")
    p = _PRED[label]
    p = p[p.fold == (-1 if fold is None else fold)]
    d = _rows().copy()
    n = len(d)
    status = np.full(n, "not-held-out", dtype=object)
    pred, dev = np.full(n, np.nan), np.full(n, np.nan)
    kind = np.full(n, "", dtype=object)
    pos = p.pos.to_numpy()
    status[pos], pred[pos], dev[pos] = p.status.to_numpy(), p.pred.to_numpy(), p.dev.to_numpy()
    kind[pos] = p.dev_kind.to_numpy()
    d["status"], d["pred"], d["dev"], d["dev_kind"] = status, pred, dev, kind
    return d


def fold_records(label, as_published=True):
    """The ten fold fits of `label` (list of dicts: fold, x_best, z_best, cost, n_rows_fit, ...).

    The paper's cross-validation scores use these fits. Its fold-spread and Born-radius tables
    (SI) read the fold fits of the control run, which differ only in fold 2 of ms-eCPA+(PR)
    (a second fit of that fold); as_published=True returns that set for those tables.
    """
    rec = record(label)
    out = list(rec["folds"])
    if as_published and "fold2_rerun" in rec:
        out[2] = rec["fold2_rerun"]
    return out
