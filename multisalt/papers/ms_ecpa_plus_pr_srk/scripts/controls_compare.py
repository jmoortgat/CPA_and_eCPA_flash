#!/usr/bin/env python3
"""The two controls of the PR paper against the final models, on the same reliable data.

  Born(T) ablation: ms-eCPA+ and ms-eCPA+(PR) fitted without the temperature-dependent Born
      radius and volume shift of Ca2+ and Mg2+ (entrants ecpa_plus_v2_noborn_f, ecpa_plus_pr_noborn_f)
  symmetric control: ms-eCPA+ (SRK) with the pure-component treatment of the PR model, i.e. water
      refitted to the PR water objective and CO2 from its critical properties
      (entrant ecpa_plus_v2_born_sym_f; bench/controls/srk_pure.py)
  temperature-independent control: both models with k13, beta13 and k12 held constant
      (entrants ecpa_plus_v2_born_kconst_f, ecpa_plus_pr_born_kconst_f; bench/controls/kconst.py)

Each is fitted by the same protocol as the final models (same data, objective, folds).  Scores:
the fit to all data, rescored on every reliable data point; held-out: the ten fold fits.

The fits and the model values at every data point are in ../fits (fits.py).
usage: python3 controls_compare.py ../results_cache/controls.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_compare as MC  # noqa: E402  (bootstrap and fold logic of the paper's comparison)
import cvlib as CP         # noqa: E402
import fits                # noqa: E402

RUNS = {  # label -> (fit folder, entrant of the benchmark that fitted it)
    "srk": ("FINAL_v12", "ecpa_plus_v2_born_f"),
    "pr": ("FINAL_v12", "ecpa_plus_pr_born_f"),
    "srk_noborn": ("FINAL_v12_r3", "ecpa_plus_v2_noborn_f"),
    "pr_noborn": ("FINAL_v12_r3", "ecpa_plus_pr_noborn_f"),
    "srk_sym": ("FINAL_v12_r3", "ecpa_plus_v2_born_sym_f"),
    "srk_kconst": ("FINAL_v12_kconst2", "ecpa_plus_v2_born_kconst_f"),
    "pr_kconst": ("FINAL_v12_kconst2", "ecpa_plus_pr_born_kconst_f"),
}
PAIRS = {"srk_noborn": "srk", "pr_noborn": "pr", "srk_sym": "srk", "srk_kconst": "srk", "pr_kconst": "pr"}   # control -> its base model
LATE = ("srk_kconst", "pr_kconst")


def _load(label, fold=None):
    d = fits.score_frame(label, fold)
    d = d[d["reliable"].astype(str).str.lower() == "true"].drop_duplicates(["row_id", "property"])
    for c in MC.IONS + ["T_K", "P_bar", "value", "pred"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["salt"] = [MC._salt(r) for _, r in d[MC.IONS].iterrows()]
    return d


def _cells(d):
    P, G = d.property.to_numpy(), d.gas.to_numpy()
    sf = (d.salt == "salt-free").to_numpy()
    T, Pb = d.T_K.to_numpy(float), d.P_bar.to_numpy(float)
    crit = (G == "co2") & (T >= 520) & (Pb >= 435)
    div = d[["m_Ca", "m_Mg"]].sum(axis=1).to_numpy() > 0
    return {   # name -> (mask, absolute?)
        "osmotic coefficient": (P == "phi_osm", True),
        "osmotic coefficient, CaCl2 and MgCl2": ((P == "phi_osm") & div, True),
        "vapor-pressure ratio": (P == "psat_ratio", True),
        "density": (P == "rho", False),
        "CO2 x, salt-free": ((P == "xc_saltfree") & (G == "co2") & sf & ~crit, False),
        "CO2 y_H2O, salt-free": ((P == "y_h2o") & (G == "co2") & sf & ~crit, False),
        "CO2 in brine": ((P == "solubility_molality") & (G == "co2") & ~sf, False),
        "CO2 in CaCl2 and MgCl2 brines": ((P == "solubility_molality") & (G == "co2") & div, False),
        "CH4 x, salt-free": ((P == "xc_saltfree") & (G == "ch4") & sf, False),
        "CH4 y_H2O, salt-free": ((P == "y_h2o") & (G == "ch4") & sf, False),
        "CH4 in brine": ((P == "solubility_molality") & (G == "ch4") & ~sf, False),
        **{f"{g.upper()} solubility": ((P == "solubility_molality") & (G == g), False)
           for g in ("n2", "h2", "c2h6", "c3h8")},
    }


def _err(d, ab):
    e = np.abs(d.pred.to_numpy(float) - d.value.to_numpy(float))
    return e if ab else 100 * e / np.abs(d.value.to_numpy(float))


def main(out):
    D = {k: _load(k) for k in RUNS}
    # common rows: every run returned a converged value.  The kconst controls were added in the
    # revision; they are scored on the common rows where they also converged (their own n), so
    # the numbers of the other runs stay those of the original comparison.
    OKS = {k: set(d.row_id[d.status == "ok"] + "|" + d.property[d.status == "ok"]) for k, d in D.items()}
    ok = set.intersection(*[v for k, v in OKS.items() if k not in LATE])
    key = lambda k, d: (d.row_id + "|" + d.property).isin(ok & OKS[k] if k in LATE else ok).to_numpy()
    gmap = CP.cv.source_group_map()
    res = {"runs": {k: f"{v[0]}/{v[1]}" for k, v in RUNS.items()}, "all_data": {}, "paired": {}}
    for name in _cells(D["srk"]):
        row = {}
        E = {}
        for k, d in D.items():
            d = d[key(k, d)].reset_index(drop=True)
            m, ab = _cells(d)[name]
            e = pd.Series(_err(d[m], ab), index=(d.row_id[m] + "|" + d.property[m]).to_numpy())
            E[k] = e
            row[k] = float(e.mean()) if len(e) else None
        row["n"] = int(len(E["srk"]))
        for k in LATE:
            row[f"n_{k}"] = int(len(E[k]))
        row["absolute"] = bool(_cells(D["srk"])[name][1])
        res["all_data"][name] = row
        src = D["srk"].set_index(D["srk"].row_id + "|" + D["srk"].property).source
        for c, b in PAIRS.items():
            if len(E[c]) >= 5:
                ids = E[c].index
                grp = np.array([gmap.get(s, s) for s in src.loc[ids]])
                res["paired"].setdefault(name, {})[c] = MC._boot(E[c].to_numpy() - E[b].loc[ids].to_numpy(), grp)
    # held-out gas solubility (ten folds), as the paper's _cv
    A, cvm = CP.A, CP.cv
    fmap = cvm.fold_map()
    res["held_out"] = {}
    for k in RUNS:
        parts, cvc = [], None
        for f in range(10):
            df = A._prep(fits.score_frame(k, f), gmap)
            if cvc is None:
                cg = df.groupby(["cell_fam", "gas"]).group.nunique()
                cvc = {c for c, n in cg.items() if n >= cvm.MIN_GROUPS}
            df = df[A.heldout_mask(df, f, fmap, cvc) & (df.status == "ok") & df.dev.notna()]
            df = df[df["reliable"].astype(str).str.lower() == "true"]
            parts.append(df)
        h = pd.concat(parts)
        for gas in ("co2", "ch4"):
            for prop in ("solubility_molality", "y_h2o"):
                s = h[(h.gas == gas) & (h.property == prop)]
                res["held_out"].setdefault(f"{gas.upper()} {prop}", {})[k] = dict(
                    aad=float(s.dev.abs().mean()), n=int(len(s)))
    # objective of each all-data fit
    res["objective"] = {k: float(fits.record(k)["cost"]) for k in RUNS}
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
