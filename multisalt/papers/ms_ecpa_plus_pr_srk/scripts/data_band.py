"""Experimental-uncertainty bands for the figures: the scatter BETWEEN sources, from the
GasBrineBench v1.2.0 inter-source consensus (data/consensus/consensus_rows.csv; see its
README).  For each data point with independent neighbours, rel_dev(_smooth) is
its relative deviation from the other sources at about the same state; the robust scale of these
(1.4826 MAD) is how well laboratories agree.

    import data_band as DB
    s, n, how = DB.scale("y_h2o", "co2", T_lo, T_hi, saltfree=True)    # relative half-width
    P, lo, hi = DB.band(P_data, y_data, s)                               # smooth band through data
Band = smooth fit of ln(value) vs ln(P) through all sources' points of the panel (quadratic or
cubic), times (1 +- s).  s comes from the panel's own consensus rows when there are at least
MIN_ROWS of them, else from the property's pooled scale (all compared rows of that property).
"""
import numpy as np
import pandas as pd

import gbb12
MIN_ROWS = 8
IONS = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
_C = {}


def _consensus():
    if "c" not in _C:
        c = gbb12.consensus_rows()
        sha = gbb12.PINNED_COMMIT
        c["dev"] = c["rel_dev"].where(c["rel_dev"].notna(), c["rel_dev_smooth"])   # strict first
        _C["c"], _C["sha"] = c[c["dev"].notna()], sha
    return _C["c"]


def _robust(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def scale(prop, gas, T_lo, T_hi, saltfree=None, mi=None, mi_tol=0.15):
    """(relative half-width s, rows used, 'panel'|'pooled').  prop: consensus property name
    (solubility_molality, y_h2o, rho, psat_ratio, dh_sol, ...)."""
    c = _consensus()
    a = c[(c.property == prop) & ((c.gas.fillna("") == gas) if gas else True)]
    pooled = _robust(a.dev)
    s = a[(a.T_K >= T_lo) & (a.T_K <= T_hi)]
    tot = s[IONS].fillna(0).sum(axis=1)
    if saltfree is True:
        s = s[tot == 0]
    if mi is not None:
        s = s[(s.m_Na - mi).abs() <= mi_tol]
    if len(s) >= MIN_ROWS:
        return _robust(s.dev), int(len(s)), "panel"
    return pooled, int(len(a)), "pooled"


def band(P, y, s, n_grid=120, logy=True):
    """Smooth band through the data (all sources) times (1 +- s)."""
    P, y = np.asarray(P, float), np.asarray(y, float)
    ok = np.isfinite(P) & np.isfinite(y) & (P > 0) & (y > 0)
    P, y = P[ok], y[ok]
    if len(P) < 4:
        return None
    deg = 3 if len(P) >= 12 else 2
    x = np.log(P)
    c = np.polyfit(x, np.log(y) if logy else y, deg)
    g = np.linspace(x.min(), x.max(), n_grid)
    m = np.exp(np.polyval(c, g)) if logy else np.polyval(c, g)
    return np.exp(g), m * (1 - s), m * (1 + s)


def pooled_scales():
    """{property: pooled robust inter-source scale} over all compared rows (README values)."""
    c = _consensus()
    return {p: _robust(g.dev) for p, g in c.groupby("property")}


def panel_band(prop, gas, T_lo, T_hi, P_data, y_data, saltfree=None, mi=None, mi_tol=0.15,
               win=0.7, min_local=3, n_grid=120):
    """Pressure-dependent band: smooth fit through the data, half-width at each pressure = the
    robust inter-source scale of the consensus rows within +-win in ln P (at least min_local
    rows), else the property's pooled scale.  Returns (P, lo, hi, info) or None."""
    s_panel, n_panel, how = scale(prop, gas, T_lo, T_hi, saltfree, mi, mi_tol)
    b = band(P_data, y_data, 0.0, n_grid)
    if b is None:
        return None
    P, mid, _ = b
    c = _consensus()
    a = c[(c.property == prop) & ((c.gas.fillna("") == gas) if gas else True)
          & (c.T_K >= T_lo) & (c.T_K <= T_hi)]
    tot = a[IONS].fillna(0).sum(axis=1)
    if saltfree is True:
        a = a[tot == 0]
    if mi is not None:
        a = a[(a.m_Na - mi).abs() <= mi_tol]
    lp = np.log(a.P_bar.to_numpy(float))
    # where too few consensus rows lie near a pressure, the property's pooled scale applies
    s = np.full(len(P), pooled_scales()[prop])
    for i, p in enumerate(np.log(P)):
        k = np.abs(lp - p) <= win
        if k.sum() >= min_local:
            s[i] = _robust(a.dev.to_numpy(float)[k])
    return P, mid * np.maximum(1 - s, 0.02), mid * (1 + s), dict(panel=s_panel, n=n_panel, how=how)


def curve_band(prop, gas, T_lo, T_hi, P_curve, y_curve, saltfree=None, mi=None, mi_tol=0.15,
               win=0.7, min_local=3, smooth=11):
    """Band around a given smooth curve (in the figures: the mean of the two model curves),
    y * exp(+-s(P)), where s(P) is the robust inter-source scale of the consensus rows within
    +-win in ln P (at least min_local rows; else the property's pooled scale), smoothed by a
    running median of `smooth` grid points.  The width comes from the data only; the curve
    only places the band.  Returns (P, lo, hi)."""
    P = np.asarray(P_curve, float)
    y = np.asarray(y_curve, float)
    ok = np.isfinite(P) & np.isfinite(y) & (P > 0) & (y > 0)
    P, y = P[ok], y[ok]
    c = _consensus()
    a = c[(c.property == prop) & ((c.gas.fillna("") == gas) if gas else True)
          & (c.T_K >= T_lo) & (c.T_K <= T_hi)]
    tot = a[IONS].fillna(0).sum(axis=1)
    if saltfree is True:
        a = a[tot == 0]
    if mi is not None:
        a = a[(a.m_Na - mi).abs() <= mi_tol]
    lp, dv = np.log(a.P_bar.to_numpy(float)), a.dev.to_numpy(float)
    s = np.full(len(P), pooled_scales()[prop])
    for i, p in enumerate(np.log(P)):
        k = np.abs(lp - p) <= win
        if k.sum() >= min_local:
            s[i] = _robust(dv[k])
    h = smooth // 2
    s = np.array([np.median(s[max(0, i - h):i + h + 1]) for i in range(len(s))])
    return P, y * np.exp(-s), y * np.exp(s)
