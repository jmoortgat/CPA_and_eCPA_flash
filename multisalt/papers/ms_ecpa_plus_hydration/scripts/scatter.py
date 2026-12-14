#!/usr/bin/env python3
"""Inter-laboratory scatter of the salt-free gas-water data (Paper IV).

Method: the gas-brine EoS benchmark (interlab.py, copied from its
bench/noise_floor.py), function pairwise_spreads: rows of the same gas, same 6-ion composition and T within
1 K; for every source with >= 2 points on that isotherm, its values are
interpolated linearly in P inside its own pressure range and compared with
every other source's points there; each pair gives the relative
half-spread |a - b| / mean(a, b). Reported: median, mean, number of
comparisons and of distinct source pairs.

Data: GasBrineBench v1.1.1 (refit_iv.build_data rules: quality U, test-only
and lle-regime excluded), salt-free rows, inside the validity range of the
paper (CO2 rows with T >= 520 K and P >= 435 bar excluded). Properties:
x (CO2 as salt-free mole fraction, CH4 as molality, as scored) and y_H2O.
Also the brine gas-solubility slices of the dumbbell figure (as
fig_gas_dumbbell.py).

usage: scatter.py [OUT.json]   (default: results_cache/scatter.json)
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import paths                                          # noqa: E402  (sys.path, ECPA_GBB)
from interlab import pairwise_spreads                 # noqa: E402
import refit_iv as R                                  # noqa: E402

IONS = ("m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4")
T_VAL, P_VAL = 520.0, 435.0


def summary(d, gas):
    d = d[~((d.T_K >= T_VAL) & (d.P_bar >= P_VAL))]
    rows = [{"source": r.source_group, "gas": gas, "T": float(r.T_K),
             "P": float(r.P_bar), "m": float(r.value), "urel": None,
             "mi": tuple(round(float(r[c]) if r[c] == r[c] else 0.0, 3) for c in IONS)}
            for _, r in d.iterrows()]
    comps = pairwise_spreads(rows)
    if not comps:
        return {"n_rows": len(rows), "n_comparisons": 0}
    sp = [c["rel_spread"] for c in comps]
    pairs = {tuple(sorted((c["src_interp"], c["src_point"]))) for c in comps}
    return {"n_rows": len(rows), "n_comparisons": len(comps),
            "n_source_pairs": len(pairs), "median_pct": 100 * statistics.median(sp),
            "mean_pct": 100 * statistics.fmean(sp)}


def main():
    data, prov = R.build_data()
    out = {"gbb": prov.get("gbb_commit"), "method": "interlab.pairwise_spreads (gas-brine EoS benchmark)"}
    for gas in ("co2", "ch4"):
        out[f"{gas}_x_saltfree"] = summary(data[f"{gas}_binary"], gas)
        y = data[f"{gas}_yh2o"]
        out[f"{gas}_y_saltfree"] = summary(y[R._sf(y)], gas)
    (Path(sys.argv[1]) if len(sys.argv) > 1 else paths.CACHE / "scatter.json").write_text(
        json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
