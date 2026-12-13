#!/usr/bin/env python3
"""CO2 dissolution enthalpy at the Koschel et al. data points, on the corrected route.

The per-point values stored with the fits (../fits) were computed before a correction of the
enthalpy route (the aqueous phase now carries the true mole fractions with the ions, not the
salt-free ones). This script recomputes those points with the final model and writes
../results_cache/dh_sol_truex_<model>.json; make_compare.py summarize uses these values in
place of the stored ones. For the salt-free points the two routes agree.

usage: python3 dh_sol_rows.py {srk|pr} OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fits  # noqa: E402
import model_bind as MB  # noqa: E402

IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]


def main(model, out):
    ent, _ = MB.bind(model)
    d = fits.score_frame(model)
    d = d[(d.property == "dh_sol") & (d.gas == "co2") & (d.status == "ok")]
    rows = []
    for r in d.itertuples():
        mi = np.array([getattr(r, c) for c in IONS], float)
        new = ent.M.dissolution_enthalpy(float(r.T_K), float(r.P_bar), mi)
        rows.append(dict(row_id=r.row_id, T=float(r.T_K), p=float(r.P_bar), m=float(r.m_Na),
                         exp=float(r.value), old=float(r.pred), new=float(new)))
    old = np.array([x["old"] - x["exp"] for x in rows])
    new = np.array([x["new"] - x["exp"] for x in rows])
    res = dict(model=model, n=len(rows), mad_old=float(np.abs(old).mean()), bias_old=float(old.mean()),
               mad_new=float(np.abs(new).mean()), bias_new=float(new.mean()),
               max_shift=float(np.abs(new - old).max()), rows=rows, provenance=MB.provenance())
    Path(out).write_text(json.dumps(res))
    print(f"{model}: n={len(rows)} MAD {res['mad_old']:.3f} -> {res['mad_new']:.3f} kJ/mol")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
