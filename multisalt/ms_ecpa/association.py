"""General Wertheim site balance for the water + gas association of ms-eCPA.

The production kernel treats every associating gas as a copy of water: four
sites, two of each type, so that a species has one monomer fraction and the
water acceptor and donor fractions are equal. That is the scheme of Li and
Firoozabadi (AIChE J. 55 (2009) 1803), which ms-eCPA inherits.

This module evaluates the same association contribution for any assignment
of site counts, without that symmetry:

* water (slot 1) keeps two acceptor sites (A, the hydrogens) and two donor
  sites (D, the lone pairs), bonding to each other with strength Delta;
* each gas slot k (2 = CH4, 3 = CO2) carries nA_k acceptor and nD_k donor
  sites and does not self-associate. Its acceptor sites bond to water's
  donor sites with strength fA_k(T) * Delta, its donor sites to water's
  acceptor sites with strength fD_k(T) * Delta.

The kernels use it only when an extension supplies a scheme through
``extensions.association_scheme``; otherwise they run their original code.
With (nA, nD, fA, fD) = (2, 2, S, S) for a gas, the result equals the
production four-site expressions (checked in tests/test_association_hook.py).

Notation. Z-form quantities as in lnphi.py: ``DELTA = delta * P / (R T)`` so
that ``rho * delta = DELTA / Z``. Site fractions: ``a`` = water acceptor,
``d`` = water donor, ``XA[k]`` / ``XD[k]`` = gas acceptor / donor. All
functions accept complex arguments (complex-step differentiation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["AssociationScheme", "gas_fractions", "solve_donor",
           "solve_all", "SiteState", "site_state"]


@dataclass(frozen=True)
class AssociationScheme:
    """Site counts and cross-strength multipliers for gas slots 2 and 3.

    Index 0 of each pair is slot 2 (CH4), index 1 is slot 3 (CO2). ``fA``
    and ``fD`` are the values at the temperature the scheme was built for.
    """
    nA: tuple = (0.0, 0.0)
    nD: tuple = (0.0, 0.0)
    fA: tuple = (0.0, 0.0)
    fD: tuple = (0.0, 0.0)


def gas_fractions(a, d, Z, x1, DELTA, sch):
    """Explicit gas-site fractions given the water fractions (a, d)."""
    XA = [Z / (Z + 2 * x1 * d * sch.fA[i] * DELTA) for i in (0, 1)]
    XD = [Z / (Z + 2 * x1 * a * sch.fD[i] * DELTA) for i in (0, 1)]
    return XA, XD


def _donor_rhs(a, d, Z, xg, x1, DELTA, sch):
    XA, _ = gas_fractions(a, d, Z, x1, DELTA, sch)
    s = 2 * x1 * a
    for i in (0, 1):
        s = s + xg[i] * sch.nA[i] * sch.fA[i] * XA[i]
    return Z / (Z + DELTA * s)


def solve_donor(a, Z, xg, x1, DELTA, sch, d0=None, tol=1e-15, maxiter=100):
    """Water donor fraction d at given acceptor fraction a (scalar Newton).

    g(d) = d - Z / (Z + DELTA * S(d)) with S decreasing in d, so g is
    strictly increasing and has one root in (0, 1] for non-negative
    strengths. Complex-safe: the iteration count depends only on the real
    part of the update.
    """
    d = a if d0 is None else d0
    for _ in range(maxiter):
        XA, _ = gas_fractions(a, d, Z, x1, DELTA, sch)
        s = 2 * x1 * a
        ds = 0.0
        for i in (0, 1):
            s = s + xg[i] * sch.nA[i] * sch.fA[i] * XA[i]
            # dXA/dd = -XA^2 * 2 x1 fA DELTA / Z
            ds = ds - xg[i] * sch.nA[i] * sch.fA[i] * XA[i] ** 2 \
                * 2 * x1 * sch.fA[i] * DELTA / Z
        den = Z + DELTA * s
        g = d - Z / den
        dg = 1 + Z * DELTA * ds / den ** 2
        step = g / dg
        d = d - step
        if abs(np.real(step)) <= tol * max(1.0, abs(np.real(d))):
            break
    return d


def acceptor_rhs(a, d, Z, xg, x1, DELTA, sch):
    """New water acceptor fraction from the balance of water's A sites."""
    _, XD = gas_fractions(a, d, Z, x1, DELTA, sch)
    s = 2 * x1 * d
    for i in (0, 1):
        s = s + xg[i] * sch.nD[i] * sch.fD[i] * XD[i]
    return Z / (Z + DELTA * s)


def solve_all(Z, xg, x1, DELTA, sch, tol=1e-14, maxiter=400):
    """All site fractions at fixed Z by damped substitution from the
    no-bonding state (every fraction stays in (0, 1] for non-negative
    strengths). Used for seeds and branch checks, not in the Newton path."""
    a = 1.0
    d = 1.0
    for _ in range(maxiter):
        d = solve_donor(a, Z, xg, x1, DELTA, sch, d0=d)
        a_new = acceptor_rhs(a, d, Z, xg, x1, DELTA, sch)
        a_next = 0.5 * (a + a_new)
        done = abs(np.real(a_next - a)) <= tol
        a = a_next
        if done:
            break
    d = solve_donor(a, Z, xg, x1, DELTA, sch, d0=d)
    return a, d


@dataclass
class SiteState:
    """Association results at a converged (Z, a, d)."""
    a: object
    d: object
    XA: list
    XD: list
    h: object                 # sum_j x_j sum_s n_s (1 - X_s)
    lnX: tuple                # (sum_s n_s ln X_s) for slots 1, 2, 3


def site_state(a, d, Z, x, DELTA, sch):
    x1, x2, x3 = x
    xg = (x2, x3)
    XA, XD = gas_fractions(a, d, Z, x1, DELTA, sch)
    h = x1 * 2 * ((1 - a) + (1 - d))
    lnX = [2 * np.log(a) + 2 * np.log(d), 0.0, 0.0]
    for i in (0, 1):
        h = h + xg[i] * (sch.nA[i] * (1 - XA[i]) + sch.nD[i] * (1 - XD[i]))
        v = 0.0
        if sch.nA[i]:
            v = v + sch.nA[i] * np.log(XA[i])
        if sch.nD[i]:
            v = v + sch.nD[i] * np.log(XD[i])
        lnX[i + 1] = v
    return SiteState(a, d, XA, XD, h, tuple(lnX))


def fraction_derivatives(st, x, rho, delta, sch, VddeltadV, NddeltadN):
    """V d/dV and N d/dN_k (k = water, CH4, CO2) of the six site fractions.

    Implicit differentiation of F_s = X_s (1 + sum_t c_st X_t) - 1 = 0 with
    c_st = rho x_j(t) n_t f_st delta. Returns dicts keyed 'V', 1, 2, 3, each
    a tuple (da, dd, dXA2, dXA3, dXD2, dXD3). Complex-safe.
    """
    x1, x2, x3 = x
    xs = (x1, x2, x3)
    # site list: (species index 1..3, count n, value X)
    sites = [(1, 2.0, st.a), (1, 2.0, st.d),
             (2, sch.nA[0], st.XA[0]), (3, sch.nA[1], st.XA[1]),
             (2, sch.nD[0], st.XD[0]), (3, sch.nD[1], st.XD[1])]
    # bonding multiplier f[s][t]: A sites bond to D sites only
    f = np.zeros((6, 6))
    f[0, 1] = f[1, 0] = 1.0                       # water A - water D
    f[1, 2], f[2, 1] = sch.fA[0], sch.fA[0]       # water D - CH4 A
    f[1, 3], f[3, 1] = sch.fA[1], sch.fA[1]       # water D - CO2 A
    f[0, 4], f[4, 0] = sch.fD[0], sch.fD[0]       # water A - CH4 D
    f[0, 5], f[5, 0] = sch.fD[1], sch.fD[1]       # water A - CO2 D
    active = [s for s in range(6) if sites[s][1] != 0]
    dt = np.result_type(rho, delta, VddeltadV, *NddeltadN,
                        *[sites[s][2] for s in range(6)], float)
    X = np.array([sites[s][2] for s in range(6)], dtype=dt)
    c = np.zeros((6, 6), dtype=dt)
    for s in range(6):
        for t in range(6):
            if f[s, t] != 0.0:
                j, n, _ = sites[t]
                c[s, t] = rho * xs[j - 1] * n * f[s, t] * delta
    J = np.zeros((6, 6), dtype=dt)
    for s in range(6):
        J[s, s] = 1 + np.sum(c[s, :] * X)
        for t in range(6):
            J[s, t] = J[s, t] + X[s] * c[s, t]
    idx = active
    Jr = J[np.ix_(idx, idx)]

    def solve(dc):
        rhs = np.array([X[s] * np.sum(dc[s, :] * X) for s in idx])
        sol = -np.linalg.solve(Jr, rhs)
        out = np.zeros(6, dtype=dt)
        out[idx] = sol
        return out

    res = {}
    dcV = c * (-1 + VddeltadV / delta)
    res["V"] = solve(dcV)
    for k in (1, 2, 3):
        dc = np.zeros((6, 6), dtype=dt)
        for s in range(6):
            for t in range(6):
                if c[s, t] != 0:
                    j = sites[t][0]
                    # N d(rho x_j)/dN_k at fixed V = rho * [j == k]
                    base = rho * sites[t][1] * f[s, t] * delta if j == k else 0.0
                    dc[s, t] = base + c[s, t] * NddeltadN[k - 1] / delta
        res[k] = solve(dc)
    # reorder to (a, d, XA2, XA3, XD2, XD3)
    return {key: tuple(v[i] for i in range(6)) for key, v in res.items()}


def permittivity_terms(st, x, rho, delta, sch):
    """Maribo-Mogensen bonding probabilities of water with this scheme.

    Pww = 2 rho x1 delta a d (either water site bonded to another water);
    Pwc_k = (1/2) rho x_k delta (nD_k fD_k a XD_k + nA_k fA_k d XA_k),
    the average over water's two site types of the probability of a bond to
    gas k. With (2, 2, S, S) these are the production Pww, Pwc, Pwh.
    Returns (Pww, (Pw2, Pw3)).
    """
    x1, x2, x3 = x
    Pww = 2 * rho * x1 * delta * st.a * st.d
    Pk = []
    for i, xk in ((0, x2), (1, x3)):
        Pk.append(0.5 * rho * xk * delta
                  * (sch.nD[i] * sch.fD[i] * st.a * st.XD[i]
                     + sch.nA[i] * sch.fA[i] * st.d * st.XA[i]))
    return Pww, tuple(Pk)


def permittivity_derivatives(st, x, rho, delta, sch, dX, VddeltadV, NddeltadN):
    """V- and N-derivatives of Pww and Pw = Pww + Pw2 + Pw3.

    Returns dict with keys 'VdPwwdV', 'VdPwdV', 'NdPwwdN' (tuple of 3),
    'NdPwdN' (tuple of 3). Written without division by x_k so that it holds
    at x_k = 0.
    """
    x1, x2, x3 = x
    xs = (x1, x2, x3)
    a, d = st.a, st.d
    XA, XD = st.XA, st.XD

    def pww_d(key, dd_rel_delta, dens):
        da, dd = dX[key][0], dX[key][1]
        return (dens * 2 * delta * a * d
                + 2 * rho * x1 * delta * (dd_rel_delta * a * d + da * d + a * dd))

    def pwk_d(i, key, dd_rel_delta, dens):
        da, dd = dX[key][0], dX[key][1]
        dXA, dXD = dX[key][2 + i], dX[key][4 + i]
        xk = xs[i + 1]
        g = (sch.nD[i] * sch.fD[i] * a * XD[i] + sch.nA[i] * sch.fA[i] * d * XA[i])
        dg = (sch.nD[i] * sch.fD[i] * (da * XD[i] + a * dXD)
              + sch.nA[i] * sch.fA[i] * (dd * XA[i] + d * dXA))
        return 0.5 * delta * (dens * g + rho * xk * (dd_rel_delta * g + dg))

    # V chain: V d(rho x_j)/dV = -rho x_j; V d delta/dV = VddeltadV
    out = {}
    rv = VddeltadV / delta
    VdPww = pww_d("V", rv, -rho * x1)
    VdPw = VdPww + sum(pwk_d(i, "V", rv, -rho * xs[i + 1]) for i in (0, 1))
    out["VdPwwdV"] = VdPww
    out["VdPwdV"] = VdPw
    NPww, NPw = [], []
    for k in (1, 2, 3):
        rn = NddeltadN[k - 1] / delta
        p = pww_d(k, rn, rho if k == 1 else 0.0)
        q = p + sum(pwk_d(i, k, rn, rho if k == i + 2 else 0.0) for i in (0, 1))
        NPww.append(p)
        NPw.append(q)
    out["NdPwwdN"] = tuple(NPww)
    out["NdPwdN"] = tuple(NPw)
    return out
