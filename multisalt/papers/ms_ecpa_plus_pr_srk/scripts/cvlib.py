"""The laboratory folds of the fits (ten-fold cross-validation by source group).

Rows from one publication share a laboratory, an apparatus and usually one (T, P) grid, so a
fold holds out whole laboratories (source groups), not rows. A (property family, gas) cell is
cross-validated when at least MIN_GROUPS groups measured it; rows of other cells stay in every
training set. The group of each source and the fold of each group are those of the fits:
../fits/source_groups.csv and ../fits/cv_folds_k10.csv.

    import cvlib as CP
    gmap, fmap = CP.cv.source_group_map(), CP.cv.fold_map()
    df = CP.A._prep(frame, gmap)
    held = CP.A.heldout_mask(df, fold, fmap, cvc)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

FITS = Path(__file__).resolve().parents[1] / "fits"
MIN_GROUPS = 5
GROUPS_CSV = FITS / "source_groups.csv"
FOLDS_CSV = FITS / "cv_folds_k10.csv"
#: the two solubility bases are one measurement and share a fold
_FAM = {"solubility_molality": "solubility", "xc_saltfree": "solubility"}


def source_group_map(path=GROUPS_CSV):
    with open(path, newline="") as f:
        return {r["source"]: r["group"] for r in csv.DictReader(f)}


def fold_map(path=FOLDS_CSV):
    with open(path, newline="") as f:
        return {r["group"]: int(r["fold"]) for r in csv.DictReader(f)}


def _prep(df, gmap):
    """Scored rows with their group and cell family (quality U and lle-regime rows dropped)."""
    df = df[(df.quality != "U") & (df.tag != "lle-regime")].copy()
    df["dev"] = pd.to_numeric(df.dev, errors="coerce")
    df["group"] = df.source.map(gmap)
    if df.group.isna().any():
        raise KeyError("sources without a group: "
                       + ", ".join(sorted(set(df[df.group.isna()].source))))
    df["cell_fam"] = df.property.map(lambda p: _FAM.get(p, p))
    df["gas"] = df.gas.fillna("")
    return df


def heldout_mask(df, fold, fmap, cvc):
    """True for the rows that fold `fold` held out (cross-validated cells only)."""
    cell = list(zip(df.cell_fam, df.gas))
    in_cv = pd.Series([c in cvc for c in cell], index=df.index)
    return in_cv & (df.group.map(fmap) == fold)


def cv_cells(df):
    """Cross-validated cells of a frame prepared by _prep."""
    cg = df.groupby(["cell_fam", "gas"]).group.nunique()
    return {c for c, n in cg.items() if n >= MIN_GROUPS}


# the paper's scripts address these as CP.A._prep, CP.A.heldout_mask and CP.cv.fold_map
A = cv = sys.modules[__name__]
