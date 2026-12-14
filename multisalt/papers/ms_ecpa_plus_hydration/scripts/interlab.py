"""Spread between laboratories at matched states, as in the gas-brine EoS benchmark.

Copied from ``bench/noise_floor.py`` (``pairwise_spreads``) and
``bench/core/conventions.py`` (``xc_saltfree_to_molality``) of the benchmark repository
(github.com/jmoortgat/gas-brine-eos-benchmark, v1.0.0, doi:10.5281/zenodo.25162179;
J. Moortgat, Fuel 2026, 142685), so that this folder does not need that repository.

Method: rows are grouped by gas, ion molalities and 1-K temperature bin. Within a group,
for every source with at least two pressures, its molality is interpolated linearly in
pressure at every point of another source inside its pressure range. Each pair gives a
relative spread |a - b| / mean(a, b).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

M_W = 0.01801528          # kg/mol, water


def xc_saltfree_to_molality(xc: float) -> float:
    """Salt-free mole fraction of the gas -> molality (mol per kg water)."""
    n_w = 1.0 / M_W
    return xc * n_w / (1.0 - xc)


def pairwise_spreads(rows, t_bin=1.0):
    """Matched comparisons between sources (list of dicts with rel_spread)."""
    groups = defaultdict(list)
    for r in rows:
        key = (r["gas"], r["mi"], round(r["T"] / t_bin))
        groups[key].append(r)
    out = []
    for (gas, mi, _), grp in groups.items():
        by_src = defaultdict(list)
        for r in grp:
            by_src[r["source"]].append(r)
        if len(by_src) < 2:
            continue
        srcs = sorted(by_src)
        for sa in srcs:
            a = sorted(by_src[sa], key=lambda r: r["P"])
            if len(a) < 2:
                continue
            Pa = np.array([r["P"] for r in a])
            Ma = np.array([r["m"] for r in a])
            if len(np.unique(Pa)) < 2:
                continue
            for sb in srcs:
                if sb == sa:
                    continue
                for r in by_src[sb]:
                    if not (Pa.min() <= r["P"] <= Pa.max()):
                        continue
                    ma = float(np.interp(r["P"], Pa, Ma))
                    mb = r["m"]
                    mean = 0.5 * (ma + mb)
                    if mean <= 0:
                        continue
                    out.append({
                        "gas": gas, "brine": any(v > 0 for v in mi),
                        "molality": sum(mi[:2]) if any(mi) else 0.0,
                        "T": r["T"], "P": r["P"],
                        "src_interp": sa, "src_point": sb,
                        "rel_spread": abs(ma - mb) / mean,
                    })
    return out
