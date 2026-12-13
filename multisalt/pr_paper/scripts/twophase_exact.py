"""Exact single-phase derivatives for the two-phase compressibility,
thermal expansion and partial molar volumes (inner layer of Appendix tp).

Each phase kernel is lnf = G(v; theta), V = G_V(v; theta), with internal
variables v fixed by the closure equations R(v; theta) = 0:
  aqueous  v = (Z, eps_r, chi_1w)    gas  v = (Z, chi_1h)
  theta    = (n_j, salt amount, T, p).
G and R are explicit closed-form expressions (no iteration). By the
implicit function theorem
    dy/dtheta = G_theta - G_v R_v^{-1} R_theta .
All partials of G and R are taken by complex step on the explicit
expressions, Im f(z + i h)/h with h = 1e-30: no subtraction, so the
result is the exact derivative of the closed-form expression to
floating-point rounding. Nothing is differentiated through the Newton
solves or the flash.

Runs on the Python kernels of ms-eCPA (bound by model_bind.py
through twophase_worker), which reproduce the Fortran engine to 1e-15; checked per state.

Usage: python twophase_exact.py {srk|pr} OUT.json [--paper]
  default  : exact route vs the finite-difference inner route, per state
  --paper  : the paper's results file (twophase_worker.py format) with the
             exact route in place of the finite-difference inner route;
             the flash finite differences remain the independent check.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MODEL, OUT = sys.argv[1], Path(sys.argv[2])
_FLAGS = sys.argv[3:]
sys.argv = [sys.argv[0], MODEL, str(OUT) + ".unused"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twophase_worker as W  # noqa: E402  (binds the model, SRK or PR)
from ms_ecpa.newton import newton_solve  # noqa: E402

RG, MW, H = W.RG, W.MW, 1e-30
if MODEL == "pr":
    L = sys.modules["ms_ecpa_pr"].lnphi
else:
    import ms_ecpa.lnphi as L


def _complex_safe_co2_scheme():
    """co2_scheme casts T to float; rebuild it without the casts so a
    complex T passes through (same algebra)."""
    import ms_ecpa_plus.hydration as HY
    src = inspect.getsource(HY.co2_scheme)
    new = src.replace("    T = float(T)\n", "").replace("float(f)", "f")
    assert new != src and "float(T)" not in new
    exec(compile(new, HY.__file__, "exec"), HY.__dict__)
    # delta_wj(T) = S_hyd / rho_w_sat(T); ms_ecpa.water.rho_w_sat keeps only
    # Re(T). Same Wagner-Pruss auxiliary equation, complex-safe.
    import ms_ecpa.water as WA
    ref = WA.rho_w_sat(350.0)

    def rho_w_sat(T):
        Tc, rhoc = 647.096, 322.0
        assert np.real(T) < Tc - 1e-6
        tau = 1.0 - T / Tc
        r = (1.0 + 1.99274064 * tau ** (1 / 3) + 1.09965342 * tau ** (2 / 3)
             - 0.510839303 * tau ** (5 / 3) - 1.75493479 * tau ** (16 / 3)
             - 45.5170352 * tau ** (43 / 3) - 6.74694450e5 * tau ** (110 / 3))
        return r * rhoc / 0.018015268

    assert rho_w_sat(350.0) == ref
    HY.rho_w_sat = rho_w_sat
    # association.fraction_derivatives builds the bonding multipliers in a
    # real array, which drops Im of a T-dependent scheme strength fA(T).
    for name in ("ms_ecpa.association", "ms_ecpa_pr.association"):
        AS = sys.modules.get(name)
        if AS is None:
            continue
        src = inspect.getsource(AS.fraction_derivatives)
        old = "    f = np.zeros((6, 6))\n"
        assert src.count(old) == 1
        new = src.replace(old, "    f = np.zeros((6, 6), dtype=np.result_type("
                               "*sch.fA, *sch.fD, float))\n")
        exec(compile(new, AS.__file__, "exec"), AS.__dict__)


_complex_safe_co2_scheme()


def pen(T):
    return np.asarray(W.C._pen(T))


# ------------------------------------------------ explicit phase functions
def aq_explicit(v, n, nion, T, p):
    nt = n.sum() + nion.sum()
    x = n / nt
    mi = nion / (MW * n[0])
    P = p * 1e5
    R = np.asarray(L._aq_residual_3var(v, x, mi, T, P))
    lp = np.asarray(L._aq_lnphi_evaluate_3var(v, x, mi, T, P))
    with np.errstate(divide="ignore", invalid="ignore"):
        lnf = np.log(x) + lp + np.log(p)
    V = v[0] * nt * RG * T / P + nion @ pen(T)
    return R, lnf, V


def gas_explicit(v, n, T, p):
    nt = n.sum()
    y = n / nt
    P = p * 1e5
    R = np.asarray(L._gas_residual(v, y, T, P))
    lp = np.asarray(L._gas_lnphi_evaluate(v, y, T, P))
    with np.errstate(divide="ignore", invalid="ignore"):
        lnf = np.log(y) + lp + np.log(p)
    V = v[0] * nt * RG * T / P
    return R, lnf, V


def converge(phase, warm, n, nion, T, p):
    """Internal variables at the state, polished on the Python residual from
    the Fortran flash values."""
    if phase == "aq":
        f = lambda v: aq_explicit(v, n, nion, T, p)[0]      # noqa: E731
    else:
        f = lambda v: gas_explicit(v, n, T, p)[0]           # noqa: E731
    v = np.asarray(warm, float)
    if np.max(np.abs(f(v))) <= 1e-10:
        return v
    v, ok, _ = newton_solve(f, v, tol=1e-10, maxiter=40)
    if not ok or np.max(np.abs(v - warm) / np.abs(warm)) > 1e-6:
        raise W.Fail(f"{phase} polish")
    return v


def exact_derivs(phase, n, nion, T, p, warm, comps):
    """Same outputs as W.phase_derivs, plus salt derivatives (aqueous):
    L[k,j] = dlnf_k/dn_j, Vn, Lp, Vp, LT, VT, Ls, Vs."""
    v = converge(phase, warm, n, nion, T, p)
    nv = len(v)

    def ev(dv=None, dn=None, ds=0.0, dT=0.0, dp=0.0):
        vv = v.astype(complex) + (0 if dv is None else dv)
        nn = n.astype(complex) + (0 if dn is None else dn)
        if phase == "aq":
            ni = nion.astype(complex) * (1 + ds)
            return aq_explicit(vv, nn, ni, T + dT, p + dp)
        return gas_explicit(vv, nn, T + dT, p + dp)

    def d(res):
        R, lnf, V = res
        return np.imag(R) / H, np.imag(lnf[comps]) / H, np.imag(V) / H

    Rv = np.zeros((nv, nv)); Gv = np.zeros((len(comps), nv)); Vv = np.zeros(nv)
    for i in range(nv):
        e = np.zeros(nv, complex); e[i] = 1j * H
        Rv[:, i], Gv[:, i], Vv[i] = d(ev(dv=e))
    Rv_inv = np.linalg.inv(Rv)

    def total(res):
        Rt, Gt, Vt = d(res)
        w = Rv_inv @ Rt
        return Gt - Gv @ w, Vt - Vv @ w

    nc = len(comps)
    Lm = np.zeros((nc, nc)); Vn = np.zeros(nc)
    for jj, j in enumerate(comps):
        e = np.zeros(3, complex); e[j] = 1j * H
        Lm[:, jj], Vn[jj] = total(ev(dn=e))
    Lp, Vp = total(ev(dp=1j * H))
    LT, VT = total(ev(dT=1j * H))
    out = dict(L=Lm, Vn=Vn, Lp=Lp, Vp=Vp, LT=LT, VT=VT, v=v,
               cond=float(np.linalg.cond(Rv)))
    if phase == "aq":
        ns = nion.sum()
        Ls, Vs = total(ev(ds=1j * H))
        out.update(Ls=Ls / ns, Vs=Vs / ns)      # per mol of ions
    return out


def exact_twophase(T, p, N, nion, fl):
    """Route (a): the analytic phase-coupling system of W.semi_analytic with
    exact single-phase inputs."""
    comps = [k for k in range(3) if N[k] > 0]
    A = exact_derivs("aq", fl["nA"], nion, T, p, fl["warmA"], comps)
    # mechanical stability of each phase: (dV/dP)_{T,n} < 0
    unstable = bool(A["Vp"] >= 0)
    chk = dict(
        aq_sym=float(np.max(np.abs(A["L"] - A["L"].T)) / np.max(np.abs(A["L"]))),
        aq_maxwell=float(np.max(np.abs(RG * T * A["Lp"] * 1e-5 - A["Vn"]) / np.abs(A["Vn"]))),
        cond_aq=A["cond"])
    if fl["nphase"] == 1:
        v = {str(k): float(A["Vn"][i]) for i, k in enumerate(comps)}
        v["ions"] = float(A["Vs"])
        return dict(dVdp=float(A["Vp"]), dVdT=float(A["VT"]), v=v, chk=chk,
                    unstable=unstable)
    G = exact_derivs("gas", fl["nG"], None, T, p, fl["warmG"], comps)
    unstable = unstable or bool(G["Vp"] >= 0)
    # metastable gas-rich phase: below 310 K (CO2 vapour-liquid change) the
    # flash can return a stable root that is not the root of lowest Gibbs
    # energy at the phase composition; such states are flagged like unstable
    if T < 310.0 and not unstable:
        y = fl["nG"] / fl["nG"].sum()
        vb, okb = L._gas_nested_root(y, T, p * 1e5)
        if okb and abs(vb[0] - G["v"][0]) > 1e-6 * abs(vb[0]):
            unstable = True
    chk.update(
        gas_sym=float(np.max(np.abs(G["L"] - G["L"].T)) / np.max(np.abs(G["L"]))),
        gas_maxwell=float(np.max(np.abs(RG * T * G["Lp"] * 1e-5 - G["Vn"]) / np.abs(G["Vn"]))),
        cond_gas=G["cond"])
    M = A["L"] + G["L"]
    dnG_dp = np.linalg.solve(M, A["Lp"] - G["Lp"])
    dnG_dT = np.linalg.solve(M, A["LT"] - G["LT"])
    dV = G["Vn"] - A["Vn"]
    v = {}
    for jj, j in enumerate(comps):
        v[str(j)] = float(A["Vn"][jj] + dV @ np.linalg.solve(M, A["L"][:, jj]))
    v["ions"] = float(A["Vs"] + dV @ np.linalg.solve(M, A["Ls"]))
    return dict(dVdp=float(A["Vp"] + G["Vp"] + dV @ dnG_dp),
                dVdT=float(A["VT"] + G["VT"] + dV @ dnG_dT), v=v, chk=chk,
                unstable=unstable)


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def main():
    t0 = time.time()
    quick = "--quick" in _FLAGS
    PG = np.unique(np.r_[np.geomspace(10, 600, 13 if quick else 60), [100.0, 300.0]])
    cases = [(g, "NaCl", m, T, zg) for g, zg in (("co2", 0.10), ("ch4", 0.05))
             for m in (0.0, 1.0, 4.0) for T in (323.15, 373.15)]
    cases += [(g, "CaCl2", 2.0, T, zg) for g, zg in (("co2", 0.10), ("ch4", 0.05))
              for T in (323.15, 373.15)]
    rows = []
    for gas, salt, m, T, zg in cases:
        for p in PG:
            p = float(p)
            N = np.zeros(3); N[0] = 1.0 - zg; N[W.SLOT[gas]] = zg
            nion = W.SALT[salt] * m * W.MW * N[0]
            try:
                fl = W.flash(T, p, N, nion)
                ex = exact_twophase(T, p, N, nion, fl)
                sa = W.semi_analytic(T, p, N, nion, fl, 1e-5)
            except W.Fail as e:
                rows.append(dict(gas=gas, salt=salt, m=m, T=T, p=p, fail=str(e)))
                continue
            V = fl["VT"]
            eul = (sum(N[int(k)] * x for k, x in ex["v"].items() if k != "ions")
                   + nion.sum() * ex["v"]["ions"] - V) / V
            r = dict(gas=gas, salt=salt, m=m, T=T, p=p, nphase=fl["nphase"], VT=V,
                     cf=-ex["dVdp"] / V * 10.0, aT=ex["dVdT"] / V, v=ex["v"],
                     euler=float(eul), chk=ex["chk"],
                     d_sa=dict(dVdp=rel(sa["dVdp"], ex["dVdp"]),
                               dVdT=rel(sa["dVdT"], ex["dVdT"]),
                               v={k: rel(sa["v"][k], ex["v"][k]) for k in ex["v"]}))
            if np.isclose(p, 100.0) or np.isclose(p, 300.0):
                fd = W.flash_fd(T, p, N, nion, 1e-5)
                r["d_fd"] = dict(dVdp=rel(fd["dVdp"], ex["dVdp"]),
                                 dVdT=rel(fd["dVdT"], ex["dVdT"]),
                                 v={k: rel(fd["v"][k], ex["v"][k]) for k in ex["v"]},
                                 same_phases=fd["same_phases"])
            rows.append(r)
        print(MODEL, gas, salt, m, T, f"{time.time() - t0:.0f}s", flush=True)
    OUT.write_text(json.dumps(dict(model=MODEL, h=H, rows=rows, provenance=W.MB.provenance())))
    print("done", f"{time.time() - t0:.0f}s")


def other_root_tm(y, T, p, v_this):
    """Tangent-plane distance of the other mechanically stable root of the CO2-rich phase at
    its composition y: tm = sum_k y_k [ln phi_k(other) - ln phi_k(this)]; (None, None) if the
    phase has one root.  tm < 0: the solution with this root is metastable."""
    lp_this = np.asarray(L._gas_lnphi_evaluate(v_this, y, T, p * 1e5)).real
    B = (L.b1 * y[0] + L.b2 * y[1] + L.b3 * y[2]) * p * 1e5 / (RG * T)
    for zs in ((1.0, 0.8, 0.6) if v_this[0] < 0.4 else (1.3 * B, 1.6 * B, 2.0 * B)):
        try:
            lp, v = W.E.lnphi_gas(y, T, p * 1e5, Z_init=zs, chi_init=0.99)
        except Exception:  # noqa: BLE001
            continue
        lp, v = np.asarray(lp, float), np.asarray(v, float)
        if not (np.all(np.isfinite(lp)) and L._gas_mech_stable(v, y, T, p * 1e5)):
            continue
        if abs(v[0] - v_this[0]) > 1e-4 * v_this[0]:
            return float(np.dot(y, lp - lp_this)), v
    return None, None


def solve_on_root(T, p, N, nion, fl, vG0):
    """Two-phase solution with the CO2-rich phase on the root seeded by vG0: Newton on
    ln f_k,a = ln f_k,g at fixed totals, exact single-phase Jacobians (residual < 1e-10)."""
    nG, vA, vG = fl["nG"].copy(), fl["warmA"].copy(), np.asarray(vG0, float).copy()
    comps = [k for k in range(3) if N[k] > 0]
    for _ in range(60):
        nA = N - nG
        lfa, VA, vA = W.aq_state(nA, nion, T, p, vA)
        lfg, VG, vG = W.gas_state(nG, T, p, vG)
        if not L._gas_mech_stable(vG, nG / nG.sum(), T, p * 1e5):
            raise W.Fail("unstable gas root")
        r = lfa[comps] - lfg[comps]
        if np.max(np.abs(r)) < 1e-10:
            return dict(nphase=2, nA=nA, nG=nG, VA=VA, VG=VG, VT=VA + VG, warmA=vA, warmG=vG)
        A = exact_derivs("aq", nA, nion, T, p, vA, comps)
        G = exact_derivs("gas", nG, None, T, p, vG, comps)
        d = np.linalg.solve(A["L"] + G["L"], r)
        step = np.zeros(3); step[comps] = d
        lam = 1.0
        while np.any((nG + lam * step)[comps] <= 0) or np.any((N - nG - lam * step)[comps] <= 0):
            lam *= 0.5
        nG = nG + lam * step
    raise W.Fail("newton on the other root")


SWITCHED = []   # (T, p, tm before, tm after) of every solution moved to the stable root


def stable_flash(T, p, N, nion, _flash=W.flash):
    """W.flash, then (below 310 K, where the CO2-rich phase has a vapor and a liquid root) the
    tangent-plane test against the other root; a metastable solution is solved again on the
    other root, which must then pass the same test."""
    fl = _flash(T, p, N, nion)
    if fl["nphase"] != 2 or T >= 310.0:
        return fl
    tm, v_other = other_root_tm(fl["nG"] / fl["nG"].sum(), T, p, fl["warmG"])
    if tm is None or tm >= 0.0:
        return fl
    fl2 = solve_on_root(T, p, N, nion, fl, v_other)
    tm2, _ = other_root_tm(fl2["nG"] / fl2["nG"].sum(), T, p, fl2["warmG"])
    if tm2 is not None and tm2 < 0.0:
        raise W.Fail("no stable root of the CO2-rich phase")
    SWITCHED.append((T, p, tm, tm2))
    return fl2


def paper():
    """twophase_worker.main() with exact_twophase as route (b), on the stable root of the
    CO2-rich phase (stable_flash; revision 1, Reviewer 2.11)."""
    W.flash = stable_flash
    def sa(T, p, N, nion, fl, h=None):
        ex = exact_twophase(T, p, N, nion, fl)
        c = ex["chk"]
        cons = {k: c[k] for k in ("aq_maxwell", "gas_maxwell") if k in c}
        cons.update({k: c[k] for k in ("aq_sym", "gas_sym") if k in c})
        return dict(dVdp=ex["dVdp"], dVdT=ex["dVdT"], v=ex["v"], cons=cons,
                    unstable=ex["unstable"])
    W.semi_analytic = sa
    W.OUT = OUT
    W.main()
    res = json.loads(OUT.read_text())
    res["root_switched"] = [dict(T=t, p=pp, tm_flash=a, tm_stable=b) for t, pp, a, b in SWITCHED]
    OUT.write_text(json.dumps(res))
    print("solutions moved to the stable root:", len(SWITCHED), flush=True)


if __name__ == "__main__":
    paper() if "--paper" in _FLAGS else main()
