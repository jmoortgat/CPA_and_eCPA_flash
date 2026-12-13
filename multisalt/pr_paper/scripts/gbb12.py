"""GasBrineBench v1.2.0, the database of the PR paper, and the row conventions of its fits.

The fits and every data comparison of the paper used GasBrineBench v1.2.0 (commit a2ed9a7).
This module finds that version, checks it, and loads its rows the way the fits did:

    import gbb12
    d = gbb12.load_rows(["y_h2o"])        # default view, with row_id and the reliable flag
    gbb12.DATA_DIR                        # its data/ folder

Where the database comes from, in this order:
  1. ECPA_GBB_V12: a path to a checkout (or an export) of GasBrineBench at v1.2.0;
  2. the cache, ~/.cache/ecpa/GasBrineBench-v1.2.0 (ECPA_GBB_CACHE sets the parent folder);
  3. a shallow clone of tag v1.2.0 into the cache.
The eight CSV files are checked against the md5 sums the fits recorded; a different file
stops the run. Papers II and III use v1.1.1 through ms_ecpa.gbb; the two do not mix.

Row conventions (as in the fits): rows that carry a flag of the database's default exclusion
list are dropped; rows tagged lle-regime are dropped; ``reliable`` marks the rows of the
database's own load(reliable=True); ``row_id`` is the md5 of the raw CSV fields.
"""
from __future__ import annotations

import ast
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_URL = "https://github.com/jmoortgat/GasBrineBench.git"
PINNED_REF = "v1.2.0"
PINNED_COMMIT = "a2ed9a7bb1ba5dd9f3dd2366c93d845de5c38c03"
#: md5 of the data files the fits read (GasBrineBench v1.2.0)
MD5 = {"solubility.csv": "ceea8ca17ba2d61b0760e0ad3e6e2907",
       "y_h2o.csv": "cd13bff27b5c8fab413de8b558383cdc",
       "rho.csv": "28afc5806d1afc1614fac5412122a281",
       "phi_osm.csv": "786f1243674f527c658ea3bfabb0c8b2",
       "psat_ratio.csv": "77624ef4280c52708d502d642e309f0d",
       "dh_sol.csv": "e091e392d23200ad27c46b881575c52b",
       "eps_r.csv": "8fa2611bfc0a6b71919237c7219781ec",
       "ternary.csv": "a994890db862179fc75910342a57de7a"}
#: the families whose positions define the reliable rows (as recorded for the fits)
FAMILIES = ["solubility", "y_h2o", "rho", "phi_osm", "psat_ratio", "dh_sol", "eps_r",
            "ternary"]
#: the CSV families the fits scored
DATA_FILES = ("solubility.csv", "y_h2o.csv", "rho.csv", "phi_osm.csv", "psat_ratio.csv",
              "dh_sol.csv")
IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
NUMERIC = ["T_K", "P_bar", "value", "uncertainty"] + IONS
ID_FIELDS = ["dataset_id", "source", "gas", "property", "T_K", "P_bar"] + IONS + ["value"]
EXCLUDED_TAGS = ("lle-regime",)
#: fit-only targets: calculated or digitized reference values that the fits used but that
#: are not scored as measurements
FIT_ONLY_SOURCES = ("PitzerMayorga1973_TI_TVI", "Schlaikjer2018_Fig3_digitized",
                    "Haas1976_USGS1421A_T1_4_9_18")
FIT_ONLY_FLAGS = ("calculated-not-measured", "figure-digitized")

_STATE = {}


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _cache():
    base = Path(os.environ.get("ECPA_GBB_CACHE", Path.home() / ".cache" / "ecpa")).expanduser()
    return base / f"GasBrineBench-{PINNED_REF}"


def _fetch(dest):
    scratch = dest.with_name(dest.name + ".fetching")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "clone", "--depth", "1", "--branch", PINNED_REF, REPO_URL,
                        str(scratch)], capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))
    if r.returncode != 0:
        shutil.rmtree(scratch, ignore_errors=True)
        raise RuntimeError(f"could not fetch GasBrineBench {PINNED_REF}: {r.stderr.strip()[:600]}")
    shutil.rmtree(dest, ignore_errors=True)
    scratch.rename(dest)


def root() -> Path:
    """The checked GasBrineBench v1.2.0 folder (holds data/, gasbrinebench/, tools/)."""
    if "root" in _STATE:
        return _STATE["root"]
    env = os.environ.get("ECPA_GBB_V12")
    p = Path(env).expanduser() if env else _cache()
    if not env and not (p / "data" / "solubility.csv").exists():
        _fetch(p)
    bad = [f for f, h in MD5.items() if not (p / "data" / f).exists() or _md5(p / "data" / f) != h]
    if bad:
        raise RuntimeError(f"{p} is not GasBrineBench {PINNED_REF}: {', '.join(bad)} differ")
    _STATE["root"] = p
    return p


def describe() -> str:
    return f"GasBrineBench {PINNED_REF} ({PINNED_COMMIT[:7]}) at {root()}"


def __getattr__(name):            # DATA_DIR resolves (and fetches) on first use
    if name == "DATA_DIR":
        return root() / "data"
    raise AttributeError(name)


def excluded_flags():
    """The database's DEFAULT_EXCLUDED_FLAGS (gasbrinebench/vocab.py of v1.2.0)."""
    src = (root() / "gasbrinebench" / "vocab.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "DEFAULT_EXCLUDED_FLAGS"
                                                for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise RuntimeError("gasbrinebench/vocab.py has no DEFAULT_EXCLUDED_FLAGS")


def flagged_out(flags, excluded):
    return bool(flags) and any(f.strip() in excluded for f in flags.split(";"))


def fit_only(source, flags=""):
    """True for a fit-only target row."""
    if source not in FIT_ONLY_SOURCES:
        return False
    fl = [f.strip() for f in (flags or "").split(";") if f.strip()]
    return all(f in FIT_ONLY_FLAGS for f in fl)


def reliable_rows():
    """{(file name, position in the file)} of the database's own load(reliable=True)."""
    if "reliable" in _STATE:
        return _STATE["reliable"]
    r = root()
    sys.path.insert(0, str(r))
    try:
        for k in [k for k in sys.modules if k == "gasbrinebench" or k.startswith("gasbrinebench.")]:
            del sys.modules[k]
        import gasbrinebench.loader as L
        orig = L.load_family

        def with_pos(name, *a, **k):
            df = orig(name, *a, **k)
            df["_pos"] = range(len(df))
            return df
        L.load_family = with_pos
        try:
            rel = L.load(FAMILIES, where=r / "data", reliable=True, derive=False)
        finally:
            L.load_family = orig
    finally:
        sys.path.remove(str(r))
    _STATE["reliable"] = {(f"{f}.csv", int(p)) for f, p in zip(rel["family"], rel["_pos"])}
    return _STATE["reliable"]


def load_rows(props=None, exclude_tags=EXCLUDED_TAGS) -> pd.DataFrame:
    """Rows of the six scored families, in file order, as the fits loaded them."""
    data = root() / "data"
    frames = []
    for fname in DATA_FILES:
        fr = pd.read_csv(data / fname, dtype=str, keep_default_na=False)
        fr["_file"], fr["_pos"] = fname, range(len(fr))
        frames.append(fr)
    df = pd.concat(frames, ignore_index=True)
    df["row_id"] = [hashlib.md5("|".join(v).encode()).hexdigest()[:16]
                    for v in df[ID_FIELDS].itertuples(index=False, name=None)]
    rel = reliable_rows()
    df["reliable"] = [(f, int(p)) in rel for f, p in zip(df["_file"], df["_pos"])]
    df = df.drop(columns=["_file", "_pos"])
    excl = excluded_flags()
    df = df[~df["flags"].fillna("").map(lambda s: flagged_out(s, excl))].reset_index(drop=True)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace("", None), errors="raise")
    if props is not None:
        df = df[df["property"].isin(set(props))].reset_index(drop=True)
    if exclude_tags:
        df = df[~df["tag"].isin(set(exclude_tags))].reset_index(drop=True)
    return df


def consensus_rows() -> pd.DataFrame:
    """data/consensus/consensus_rows.csv of v1.2.0 (the scatter between sources)."""
    return pd.read_csv(root() / "data" / "consensus" / "consensus_rows.csv", low_memory=False)


def make_sources():
    """tools/make_sources.py of v1.2.0 as a module (its table of source-label corrections)."""
    import types
    f = root() / "tools" / "make_sources.py"
    ms = types.ModuleType("gbb_make_sources")
    ms.__file__ = str(f)
    exec(compile(f.read_text(), str(f), "exec"), ms.__dict__)
    return ms
