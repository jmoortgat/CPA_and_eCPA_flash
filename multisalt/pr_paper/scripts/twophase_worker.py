#!/usr/bin/env python3
"""Two-phase (total) compressibility, thermal expansion and total partial
molar volumes of gas-brine mixtures for one model (SRK or PR ms-eCPA+).

    python3 twophase_worker.py srk OUT.json [--quick]
    python3 twophase_worker.py pr  OUT.json [--quick]

Model: model_bind.py (the final Born(T) models); every results file
records the model, parameter file and code versions (key "provenance").

System: N_w mol water, N_g mol gas (CO2 or CH4), and n_s mol salt (fixed;
ions only in the aqueous phase, n_ion = nu * n_s). The salt molality m is
per kg of TOTAL water, n_s = m * Mw * N_w. The Fortran flash imposes the ion
molality of the aqueous phase ("as-aqueous"); it is therefore iterated on
mi = n_ion / (Mw n_w,aq) until the ion amounts equal the fixed totals.

Two routes, both at fixed ion amounts:
  (b) semi-analytic: the linear system of material balance + isofugacity
      (Appendix of the paper), with single-phase partial derivatives of
      ln f_k and V_alpha from central differences of the phase routines at
      a fixed volume root (warm start; the implicit variables Z, eps_r,
      chi are re-solved at each perturbed state).
  (c) flash finite differences: V_T of the converged flash at p +/- h,
      T +/- h, N_i +/- h.
Phase volumes: V_aq = Z_aq n_aq R T / p + sum n_ion c_ion(T) (Peneloux ion
shifts, as the density route), V_gas = Z_gas n_gas R T / p; n_aq includes
the ions. f_k = x_k phi_k p with true (ion-including) mole fractions.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

model, OUT = sys.argv[1], Path(sys.argv[2])
QUICK = "--quick" in sys.argv
# the one binding of the PR paper's scripts: the final Born(T) ms-eCPA+ / ms-eCPA+(PR)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_bind as MB  # noqa: E402
ENT, E = MB.bind(model)
from ms_ecpa_plus import colligative as C  # noqa: E402
import ms_ecpa.parameters as P  # noqa: E402

RG, MW = float(P.R), float(P.Mw)          # the codes' own R and M_w
SALT = {}
SALT["NaCl"] = np.array([1, 1, 0, 0, 0, 0.])
SALT["CaCl2"] = np.array([0, 2, 0, 1, 0, 0.])  # [Na, Cl, K, Ca, Mg, SO4]
SLOT = {"co2": 2, "ch4": 1}
#: temperatures of the two-phase comparison (figures: one column each)
TEMPS = (298.15, 348.15, 423.15)
#: temperature of the bubble-point (boundary) feeds
T_BUBBLE = 348.15


class Fail(RuntimeError):
    pass


def pen(T):
    return np.asarray(C._pen(float(T)), float)


# ---------------------------------------------------------------- phases
def aq_state(nA, nion, T, p, warm=None):
    """ln f (3, ln bar; -inf for absent), V [m3], root state."""
    nt = nA.sum() + nion.sum()
    x = nA / nt
    mi = nion / (MW * nA[0])
    lp, v, _ = E.lnphi_aq(x, mi, T, p * 1e5, v_init=warm)
    if not np.all(np.isfinite(lp)):
        raise Fail("aq")
    with np.errstate(divide="ignore"):
        lnf = np.log(x) + np.asarray(lp) + np.log(p)
    V = v[0] * nt * RG * T / (p * 1e5) + nion @ pen(T)
    return lnf, V, np.asarray(v)


def gas_state(nG, T, p, warm=None):
    nt = nG.sum()
    y = nG / nt
    if warm is None:
        lp, v = E.lnphi_gas(y, T, p * 1e5)
    else:
        lp, v = E.lnphi_gas(y, T, p * 1e5, Z_init=warm[0], chi_init=warm[1])
    if not np.all(np.isfinite(lp)):
        raise Fail("gas")
    with np.errstate(divide="ignore"):
        lnf = np.log(y) + np.asarray(lp) + np.log(p)
    return lnf, v[0] * nt * RG * T / (p * 1e5), np.asarray(v)


# ---------------------------------------------------------------- flash
def flash(T, p, N, nion):
    """Flash at fixed molecular totals N (3) and ion totals nion (6).
    Returns dict(nphase, nA, nG, VA, VG, VT, warmA, warmG)."""
    z = N / N.sum()
    mi = nion / (MW * N[0])
    for _ in range(30):
        f = _split(T, p, z, mi, N, nion)
        if f is not None:
            y = np.asarray(f["y_gas"])
            nGt = f["beta"] * N.sum()
            nG = y * nGt
            nA = N - nG
            mi_new = nion / (MW * nA[0])
            if np.max(np.abs(mi_new - mi)) <= 1e-14 * max(1.0, mi.max()):
                mi = mi_new
                break
            mi = mi_new
        else:
            mi = nion / (MW * N[0])
            nA, nG = N.copy(), np.zeros(3)
            break
    else:
        raise Fail("fixed point")
    if nG.sum() == 0.0:
        lnf, VA, wA = aq_state(nA, nion, T, p)
        return dict(nphase=1, nA=nA, nG=nG, VA=VA, VG=0.0, VT=VA, warmA=wA, warmG=None)
    ntA = nA.sum() + nion.sum()
    VA = f["Z_aq"] * ntA * RG * T / (p * 1e5) + nion @ pen(T)
    VG = f["Z_gas"] * nG.sum() * RG * T / (p * 1e5)
    return dict(nphase=2, nA=nA, nG=nG, VA=VA, VG=VG, VT=VA + VG,
                warmA=np.array([f["Z_aq"], f["eps_r"], f["chi_H2O_aq"]]),
                warmG=np.array([f["Z_gas"], f["chi_H2O_gas"]]))


def _split(T, p, z, mi, N, nion):
    """A converged two-phase split at (T, p, z, mi), or None.

    The engine's stability analysis (ms-eCPA a7e485a and later, liquid re-test and small
    splits) finds the splits of gas-poor feeds just above saturation by itself: on the
    boundary grid it agrees with the former fallback on 2231 of 2232 points (2026-10-04).
    TP_KV_FALLBACK=1 re-enables that fallback as a diagnostic only: where the engine reports
    one phase, the two-phase flash (flash_kv) is tried, and its split is accepted only if the
    feed is unstable to the ion-free gas phase it found,
        tm = sum_k y_k [ln f_k^gas(y) - ln f_k^feed] < 0."""
    r = E.stability_flash(T, p, z, mi)
    if r["phases"] == 2 and r["has_flash"] and r["flash"]["converged"]:
        return r["flash"]
    if os.environ.get("TP_KV_FALLBACK", "0") != "1":
        return None
    k = E.flash_kv(T, p, z, mi)
    if not (k.get("converged") and 1e-12 < float(k.get("beta", 0.0)) < 1.0 - 1e-12):
        k = _lever_split(T, p, z, mi)
        if k is None:
            return None
    y = np.asarray(k["y_gas"], float)
    comps = [j for j in range(3) if y[j] > 0]
    try:
        lf_feed = aq_state(N, nion, T, p)[0]
        lf_gas = gas_state(y, T, p)[0]
    except Fail:
        return None
    tm = float(sum(y[j] * (lf_gas[j] - lf_feed[j]) for j in comps))
    return k if tm < -1e-12 else None


def _lever_split(T, p, z, mi):
    """Split of a gas-poor feed from the saturated phase compositions (phase rule).

    At fixed T, p and aqueous salinity, the two coexisting phases of water + gas + salt have
    fixed compositions, whatever the amount of gas. The flash finds them reliably for a
    gas-rich feed (the solubility route); the lever rule then gives the phase amounts of the
    actual feed. Returns a flash-like dict with the gas fraction of the actual feed, or None
    when the feed lies outside the two-phase region (no positive amounts)."""
    g = int(np.argmax(z[1:])) + 1                 # the gas slot of this feed
    zx = np.zeros(3); zx[0] = 0.5; zx[g] = 0.5
    s = E.flash_kv(T, p, zx, mi)
    if not (s.get("converged") and 1e-9 < float(s.get("beta", 0.0)) < 1.0 - 1e-9):
        return None
    x = np.asarray(s["x_aq"], float)[:3]          # true mole fractions (ions count in the total)
    y = np.asarray(s["y_gas"], float)[:3]
    # balances per mole of molecular feed: z_c = a x_c + b y_c for c = water, gas
    A = np.array([[x[0], y[0]], [x[g], y[g]]])
    a, b = np.linalg.solve(A, np.array([z[0], z[g]]))
    if not (a > 0.0 and b > 0.0):
        return None
    out = dict(s)
    out["beta"] = float(b)          # gas-phase moles per mole of molecular feed (as the flash)
    out["converged"] = True
    out["lever"] = True
    return out


# ------------------------------------------------ single-phase derivatives
def phase_derivs(fun, n, T, p, warm, comps, h):
    """Central differences of (ln f_k, V) of one phase w.r.t. n_j (j in
    comps), p and T, at fixed root branch (warm start). Returns
    dlnf_dn[k, j], dV_dn[j], dlnf_dp[k], dV_dp, dlnf_dT[k], dV_dT."""
    nc = len(comps)
    L = np.zeros((nc, nc)); Vn = np.zeros(nc)
    for jj, j in enumerate(comps):
        d = h * n[j]
        a = n.copy(); a[j] += d
        b = n.copy(); b[j] -= d
        la, va = fun(a, T, p, warm)[:2]
        lb, vb = fun(b, T, p, warm)[:2]
        L[:, jj] = (la[comps] - lb[comps]) / (2 * d)
        Vn[jj] = (va - vb) / (2 * d)
    dp = h * p
    la, va = fun(n, T, p + dp, warm)[:2]; lb, vb = fun(n, T, p - dp, warm)[:2]
    Lp, Vp = (la[comps] - lb[comps]) / (2 * dp), (va - vb) / (2 * dp)
    dT = h * T
    la, va = fun(n, T + dT, p, warm)[:2]; lb, vb = fun(n, T - dT, p, warm)[:2]
    LT, VT = (la[comps] - lb[comps]) / (2 * dT), (va - vb) / (2 * dT)
    return L, Vn, Lp, Vp, LT, VT


def semi_analytic(T, p, N, nion, fl, h=1e-5):
    """Route (b). Returns dict with dVdp, dVdT, v (partial molar volumes of
    the molecular components present, and of the salt unit), and the
    thermodynamic-consistency check RT dlnf/dp vs dV/dn per phase."""
    comps = [k for k in range(3) if N[k] > 0]
    nA, nG = fl["nA"], fl["nG"]
    wA = fl["warmA"]
    fA = lambda n, T_, p_, w: aq_state(n, nion, T_, p_, w)          # noqa: E731
    LA, VnA, LpA, VpA, LTA, VTA = phase_derivs(fA, nA, T, p, wA, comps, h)
    # salt derivatives of the aqueous phase (ions scaled together)
    ds = h
    la, va = aq_state(nA, nion * (1 + ds), T, p, wA)[:2]
    lb, vb = aq_state(nA, nion * (1 - ds), T, p, wA)[:2]
    ns = nion.sum()
    LsA = (la[comps] - lb[comps]) / (2 * ds * ns)     # per mol of ions
    VsA = (va - vb) / (2 * ds * ns)
    cons = {"aq": float(np.max(np.abs(RG * T * LpA * 1e-5 - VnA) / np.abs(VnA)))}
    if fl["nphase"] == 1:
        v = {str(k): float(VnA[i]) for i, k in enumerate(comps)}
        v["ions"] = float(VsA)
        return dict(dVdp=float(VpA), dVdT=float(VTA), v=v, cons=cons)
    wG = fl["warmG"]
    LG, VnG, LpG, VpG, LTG, VTG = phase_derivs(gas_state, nG, T, p, wG, comps, h)
    cons["gas"] = float(np.max(np.abs(RG * T * LpG * 1e-5 - VnG) / np.abs(VnG)))
    # unknowns: dn_G,k for k in comps; n_A = N - n_G
    M = LA + LG
    dnG_dp = np.linalg.solve(M, LpA - LpG)
    dnG_dT = np.linalg.solve(M, LTA - LTG)
    dVdp = VpA + VpG + (VnG - VnA) @ dnG_dp
    dVdT = VTA + VTG + (VnG - VnA) @ dnG_dT
    v = {}
    for jj, j in enumerate(comps):          # dN_j = 1 enters the aqueous balance
        dnG = np.linalg.solve(M, LA[:, jj])
        v[str(j)] = float(VnA[jj] + (VnG - VnA) @ dnG)
    dnG = np.linalg.solve(M, LsA)
    v["ions"] = float(VsA + (VnG - VnA) @ dnG)
    return dict(dVdp=float(dVdp), dVdT=float(dVdT), v=v, cons=cons,
                dnG_dp=dnG_dp.tolist(), dnG_dT=dnG_dT.tolist())


def flash_fd(T, p, N, nion, h):
    """Route (c): central differences of the flash V_T."""
    def VT(T_, p_, N_, ni_):
        fl = flash(T_, p_, N_, ni_)
        return fl["VT"], fl["nphase"]
    out, ph = {}, set()
    a, pa = VT(T, p * (1 + h), N, nion); b, pb = VT(T, p * (1 - h), N, nion)
    out["dVdp"] = (a - b) / (2 * h * p); ph |= {pa, pb}
    a, pa = VT(T * (1 + h), p, N, nion); b, pb = VT(T * (1 - h), p, N, nion)
    out["dVdT"] = (a - b) / (2 * h * T); ph |= {pa, pb}
    v = {}
    for j in range(3):
        if N[j] <= 0:
            continue
        d = h * N[j]
        Na = N.copy(); Na[j] += d
        Nb = N.copy(); Nb[j] -= d
        a, pa = VT(T, p, Na, nion); b, pb = VT(T, p, Nb, nion)
        v[str(j)] = (a - b) / (2 * d); ph |= {pa, pb}
    ns = nion.sum()
    a, pa = VT(T, p, N, nion * (1 + h)); b, pb = VT(T, p, N, nion * (1 - h))
    v["ions"] = (a - b) / (2 * h * ns); ph |= {pa, pb}
    out["v"] = v
    out["same_phases"] = len(ph) == 1
    return out


def state(T, p, gas, salt, m, zg, h_sa=1e-5, h_fd=1e-4):
    N = np.zeros(3)
    N[0] = 1.0 - zg
    N[SLOT[gas]] = zg
    nion = SALT[salt] * m * MW * N[0]
    fl = flash(T, p, N, nion)
    sa = semi_analytic(T, p, N, nion, fl, h_sa)
    V = fl["VT"]
    r = dict(p=p, nphase=fl["nphase"], VT=V, VA=fl["VA"], VG=fl["VG"],
             unstable=bool(sa.get("unstable", False)),
             cf=-sa["dVdp"] / V * 10.0, aT=sa["dVdT"] / V,     # 1/MPa, 1/K
             v=sa["v"], cons=sa["cons"],
             nA=fl["nA"].tolist(), nG=fl["nG"].tolist(),
             euler=float((sum(N[int(k)] * vv for k, vv in sa["v"].items() if k != "ions")
                          + nion.sum() * sa["v"]["ions"] - V) / V))
    return r, N, nion


def main():
    t0 = time.time()
    res = {"model": model, "R": RG, "Mw": MW, "cases": [], "steps": [],
           "provenance": MB.provenance(), "kv_fallback": os.environ.get("TP_KV_FALLBACK", "0")}
    PG = np.unique(np.r_[np.geomspace(10, 600, 13 if QUICK else 60), [100.0, 300.0]])
    cases = [(g, "NaCl", m, T, zg) for g, zg in (("co2", 0.10), ("ch4", 0.05))
             for m in (0.0, 1.0, 4.0) for T in TEMPS]
    cases += [(g, "CaCl2", 2.0, T, zg) for g, zg in (("co2", 0.10), ("ch4", 0.05))
              for T in TEMPS]
    # low-gas feeds that cross the bubble point inside 10-600 bar
    cases += [(g, "NaCl", m, T, zg, "boundary") for g, zg in (("co2", 0.015), ("ch4", 0.002))
              for m in (0.0, 1.0) for T in (T_BUBBLE,)]
    if os.environ.get("TP_CASES") == "boundary":
        # feeds that are single-phase at high pressure and split into two
        # phases as the pressure drops, salt-free and in NaCl, at every temperature
        cases = [(g, "NaCl", m, T, zg, "boundary") for g, zg in (("co2", 0.015), ("ch4", 0.002))
                 for m in (0.0, 1.0, 4.0) for T in TEMPS]
    for c in cases:
        gas, salt, m, T, zg = c[:5]
        kind = c[5] if len(c) > 5 else "twophase"
        pts = []
        for p in PG:
            try:
                r, N, nion = state(T, float(p), gas, salt, m, zg)
            except Fail as e:
                pts.append(dict(p=float(p), fail=str(e)))
                continue
            # route (c) at the check pressures and on a coarse subset
            if kind == "twophase" and (np.isclose(p, 100.0) or np.isclose(p, 300.0)
                                       or not QUICK):
                fd = flash_fd(T, float(p), N, nion, 1e-5)
                r["fd"] = fd
            pts.append(r)
        res["cases"].append(dict(gas=gas, salt=salt, m=m, T=T, z=zg, kind=kind, pts=pts))
        print(model, gas, salt, m, T, kind, f"{time.time() - t0:.0f}s", flush=True)
    # step study at one state per gas (both routes)
    for gas, zg in (("co2", 0.10), ("ch4", 0.05)):
        for T, p in ((TEMPS[0], 100.0), (TEMPS[-1], 300.0)):
            N = np.zeros(3); N[0] = 1 - zg; N[SLOT[gas]] = zg
            nion = SALT["NaCl"] * 1.0 * MW * N[0]
            fl = flash(T, p, N, nion)
            ss = dict(gas=gas, T=T, p=p, sa={}, fd={})
            for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
                sa = semi_analytic(T, p, N, nion, fl, h)
                ss["sa"][f"{h:g}"] = dict(dVdp=sa["dVdp"], dVdT=sa["dVdT"], v=sa["v"])
            for h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
                fd = flash_fd(T, p, N, nion, h)
                ss["fd"][f"{h:g}"] = dict(dVdp=fd["dVdp"], dVdT=fd["dVdT"], v=fd["v"])
            res["steps"].append(ss)
    OUT.write_text(json.dumps(res))
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
