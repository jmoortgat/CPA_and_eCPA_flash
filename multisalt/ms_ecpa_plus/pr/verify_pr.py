"""Verification of the generalized-cubic kernel (SRK and PR).

Checks, all on salt-free states (the only states the PR fork is used for
until the hydration/ion layer is ported):

1. Kernel vs Helmholtz: an independent reduced residual Helmholtz energy
   F(T, V, n) = A^r/RT written from scratch here (generalized cubic with
   the kernel's Huron-Vidal mixing for the aqueous phase and vdW mixing
   for the gas phase, plus the 4-site Wertheim term with the simplified
   g(eta) = 1/(1 - 1.9 eta)) is differentiated by complex step,
       Z = 1 - (V/n) dF/dV,   ln phi_k = dF/dn_k - ln Z,
   at the kernel's own converged volume; the pressure must reproduce P and
   ln phi must reproduce the kernel's analytic ln phi.
2. Euler / Gibbs-Duhem: sum_k x_k ln phi_k = F/n + Z - 1 - ln Z (Euler,
   from the same F) and sum_k x_k d ln phi_k / dx_j = 0 at fixed T, P
   (kernel only, central differences along feasible directions).
3. External PR+Wertheim algebra: the Paper V benchmark implementation of
   e-PR-CPA (Chabab et al. 2019) with its own parameters, run with
   delta_minus_one = True and no cross-association, against the PR fork
   loaded with the same parameters: pure-water Z and ln phi (liquid and
   vapour) and CO2-H2O gas-phase ln phi (vdW mixing in both codes).
   The aqueous phase is NOT compared with e-PR-CPA: the kernel uses
   Huron-Vidal mixing there, e-PR-CPA uses vdW.
4. SRK path: the public library is imported and its kernel compared with
   the same Helmholtz reference with (d1, d2) = (1, 0).

Run:  python -m ms_ecpa_plus.pr.verify_pr      (from multisalt/)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from . import load, set_params

H = 1e-30


# --------------------------------------------------------------------------
# Independent Helmholtz reference
# --------------------------------------------------------------------------
def _pure(P, T):
    a1 = P.a01 * (1 + P.c11 * (1 - (T / P.Tc1) ** 0.5)) ** 2
    a2 = P.a02 * (1 + P.c12 * (1 - (T / P.Tc2) ** 0.5)) ** 2
    a3 = P.a03 * (1 + P.c13 * (1 - (T / P.Tc3) ** 0.5)) ** 2
    k13 = P.Ak13 * (T / P.Tc3) ** 2 + P.Bk13 * (T / P.Tc3) + P.Ck13
    k12 = P.Ak12 * (T / P.Tc1) ** 2 + P.Bk12 * (T / P.Tc1) + P.Ck12
    return (np.array([a1, a2, a3]), np.array([P.b1, P.b2, P.b3]),
            np.array([[0, k12, k13], [k12, 0, P.k23], [k13, P.k23, 0]]))


def F_ref(P, T, V, n, phase, d1, d2):
    """A^r/RT [mol] for (H2O, CH4, CO2) moles n in volume V [m3]."""
    a, b, K = _pure(P, T)
    R = P.R
    nt = n[0] + n[1] + n[2]
    x = [n[i] / nt for i in range(3)]
    nb = n[0] * b[0] + n[1] * b[1] + n[2] * b[2]
    bm = nb / nt
    lam = np.log((1 + d1) / (1 + d2)) / (d1 - d2)
    if phase == "gas":
        n2a = sum(n[i] * n[j] * (a[i] * a[j]) ** 0.5 * (1 - K[i, j])
                  for i in range(3) for j in range(3))
    else:
        def U(i, j):   # kernel's U_ij (energy of j around i)
            return lam * (a[j] / b[j] - 2 * (a[i] * a[j]) ** 0.5
                          * (1 - K[i, j]) / (b[i] + b[j]))
        gE = (x[0] * x[1] * (b[0] * U(0, 1) + b[1] * U(1, 0))
              + x[0] * x[2] * (b[0] * U(0, 2) + b[2] * U(2, 0))
              + x[1] * x[2] * (b[1] * U(1, 2) + b[2] * U(2, 1))) / bm
        amix = bm * (sum(x[i] * a[i] / b[i] for i in range(3)) - gE / lam)
        n2a = nt * nt * amix
    I = np.log((V + d1 * nb) / (V + d2 * nb)) / (d1 - d2)
    F = -nt * np.log(1 - nb / V) - n2a / (R * T * nb) * I
    # Wertheim, 4 sites on water and on CO2, symmetric closures
    eta = nb / (4 * V)
    g = 1 / (1 - 1.9 * eta)
    D = g * P.kappaW * (np.exp(P.epsW / T) - 1)
    S13 = P.s13_of_T(T)
    c1, c3 = n[0] / V, n[2] / V
    X1, X3 = 0.3 + 0j, 0.8 + 0j
    for _ in range(20000):
        X1n = 1 / (1 + 2 * c1 * X1 * D + 2 * c3 * X3 * S13 * D)
        X3n = 1 / (1 + 2 * c1 * X1 * S13 * D)
        if abs(X1n - X1) + abs(X3n - X3) < 1e-17:
            X1, X3 = X1n, X3n
            break
        X1, X3 = 0.5 * (X1 + X1n), 0.5 * (X3 + X3n)
    # final Newton-free polish (fixed point is contractive at the root)
    for _ in range(50):
        X1 = 1 / (1 + 2 * c1 * X1 * D + 2 * c3 * X3 * S13 * D)
        X3 = 1 / (1 + 2 * c1 * X1 * S13 * D)
    F = F + n[0] * 4 * (np.log(X1) + (1 - X1) / 2)
    if n[2] != 0:
        F = F + n[2] * 4 * (np.log(X3) + (1 - X3) / 2)
    return F


def ref_props(P, T, V, n, phase, d1, d2):
    n = [complex(v) for v in n]
    nt = sum(n).real
    dFdV = F_ref(P, T, complex(V, H * V), n, phase, d1, d2).imag / (H * V)
    Z = 1 - V / nt * dFdV
    lnphi = []
    for k in range(3):
        if n[k].real == 0:
            lnphi.append(np.nan)
            continue
        m = list(n)
        m[k] = complex(n[k].real, H)
        lnphi.append(F_ref(P, T, V, m, phase, d1, d2).imag / H - np.log(Z))
    F0 = F_ref(P, T, V, n, phase, d1, d2).real
    return Z, np.array(lnphi), F0 / nt


# --------------------------------------------------------------------------
# Kernel access
# --------------------------------------------------------------------------
def kernel_aq(pkg, x, T, Pa):
    L = pkg.lnphi
    mi = np.zeros(6)
    Zseed = Pa * 18.015e-6 / (pkg.parameters.R * T)
    v, ok, _ = pkg.newton.newton_solve(L._aq_residual_3var,
                                       np.array([Zseed, 60.0, 0.1]),
                                       args=(np.asarray(x), mi, T, Pa),
                                       tol=1e-14, maxiter=200)
    lp = L._aq_lnphi_evaluate_3var(v, np.asarray(x), mi, T, Pa)
    return float(np.real(v[0])), np.real(np.array(lp)), ok


def kernel_gas(pkg, y, T, Pa, Z0=1.0):
    L = pkg.lnphi
    v, ok, _ = pkg.newton.newton_solve(L._gas_residual, np.array([Z0, 0.99]),
                                       args=(np.asarray(y), T, Pa),
                                       tol=1e-14, maxiter=200)
    lp = L._gas_lnphi_evaluate(v, np.asarray(y), T, Pa)
    return float(np.real(v[0])), np.real(np.array(lp)), ok


def _rel(a, b):
    a, b = np.atleast_1d(a), np.atleast_1d(b)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1e-300)))


STATES = [  # (phase, x, T, P_bar)
    ("aq", (0.97, 0.01, 0.02), 323.15, 100.0),
    ("aq", (0.985, 0.0, 0.015), 298.15, 50.0),
    ("aq", (0.99, 0.005, 0.005), 423.15, 300.0),
    ("aq", (1.0, 0.0, 0.0), 373.15, 1.0),
    ("gas", (0.02, 0.30, 0.68), 323.15, 100.0),
    ("gas", (0.005, 0.0, 0.995), 298.15, 50.0),
    ("gas", (0.10, 0.2, 0.7), 423.15, 300.0),
]


def check_kernel_vs_helmholtz(pkg, label, d1, d2):
    P = pkg.parameters
    rows = []
    for ph, x, T, Pb in STATES:
        Pa = Pb * 1e5
        if ph == "aq":
            Z, lp, ok = kernel_aq(pkg, x, T, Pa)
        else:
            Z, lp, ok = kernel_gas(pkg, x, T, Pa)
        V = Z * P.R * T / Pa          # 1 mol total
        Zr, lr, Fn = ref_props(P, T, V, list(x), "gas" if ph == "gas" else "aq",
                               d1, d2)
        # Euler: sum x lnphi = G^r/nRT = F/n + Z - 1 - ln Z
        xs = np.array(x)
        m = xs > 0
        euler = abs(np.sum(xs[m] * lp[m]) - (Fn + Z - 1 - np.log(Z)))
        rows.append((label, ph, x, T, Pb, ok, _rel(Zr, Z), _rel(lp, lr), euler))
    return rows


def check_gibbs_duhem(pkg, label):
    out = []
    for ph, x, T, Pb in STATES:
        x = np.array(x)
        if np.count_nonzero(x) < 2:
            continue
        Pa = Pb * 1e5
        f = (lambda xx: kernel_aq(pkg, xx, T, Pa)[1]) if ph == "aq" else \
            (lambda xx: kernel_gas(pkg, xx, T, Pa)[1])
        nz = np.flatnonzero(x)
        worst = 0.0
        for j in nz[1:]:
            d = np.zeros(3); d[nz[0]] = -1; d[j] = 1
            h = 1e-6 * min(x[nz[0]], x[j])
            dl = (f(x + h * d) - f(x - h * d)) / (2 * h)
            gd = np.sum(x[nz] * dl[nz])
            scale = np.max(np.abs(x[nz] * dl[nz]))
            worst = max(worst, abs(gd) / max(scale, 1e-300))
        out.append((label, ph, tuple(x), T, Pb, worst))
    return out


# --------------------------------------------------------------------------
# e-PR-CPA (Paper V benchmark) algebra check
# --------------------------------------------------------------------------
def _bench_model():
    # the benchmark code (github.com/jmoortgat/gas-brine-eos-benchmark);
    # BENCH_CODE points at its code/ folder
    root = os.environ.get("BENCH_CODE")
    if not root:
        raise ImportError("BENCH_CODE is not set")
    sys.path.insert(0, str(Path(root).resolve()))
    from bench.models.e_pr_cpa import model as M
    mdl = M.EPrCpa() if hasattr(M, "EPrCpa") else next(
        getattr(M, k)() for k in dir(M)
        if isinstance(getattr(M, k), type) and hasattr(getattr(M, k), "_F")
        and k != "_Species")
    mdl.delta_minus_one = True
    mdl._params["beta_cross.co2.b0"] = 0.0
    mdl._params["beta_cross.co2.b1"] = 0.0
    mdl._params["beta_cross.co2.b2"] = 0.0
    return M, mdl


def check_epr_cpa(pkg):
    M, mdl = _bench_model()
    W = M.WATER
    g = M.GASES_PRM["co2"]
    c0, c1, c2 = M.KIJ_GAS_WATER["co2"]
    P = pkg.parameters
    saved = {k: getattr(P, k) for k in (
        "R", "Tc1", "a01", "b1", "c11", "epsW", "bettaW", "Tc3", "Pc3",
        "a03", "b3", "c13", "Ak13", "Bk13", "Ck13", "AS13", "BS13", "CS13")}
    R = M.R
    set_params(pkg, R=R, Tc1=W["Tc"], a01=W["a0"], b1=W["b"], c11=W["m"],
               epsW=W["eps_assoc"] / R, bettaW=W["beta_assoc"],
               Tc3=g["Tc"], Pc3=g["Pc"],
               a03=M.OMEGA_A * R ** 2 * g["Tc"] ** 2 / g["Pc"],
               b3=M.OMEGA_B * R * g["Tc"] / g["Pc"], c13=M._soave_m(g["omega"]),
               Ak13=c2 * g["Tc"] ** 2, Bk13=c1 * g["Tc"], Ck13=c0,
               AS13=0.0, BS13=0.0, CS13=0.0)
    rows = []
    try:
        for (ph, x, T, Pb) in [("aq", (1.0, 0.0, 0.0), 298.15, 1.0),
                               ("aq", (1.0, 0.0, 0.0), 473.15, 50.0),
                               ("gas", (1.0, 0.0, 0.0), 373.15, 0.5),
                               ("gas", (0.01, 0.0, 0.99), 323.15, 100.0),
                               ("gas", (0.05, 0.0, 0.95), 423.15, 200.0)]:
            Pa = Pb * 1e5
            if ph == "aq":
                Z, lp, ok = kernel_aq(pkg, x, T, Pa)
            else:
                Z, lp, ok = kernel_gas(pkg, x, T, Pa)
            sp = [mdl._water_species()]
            if x[2] > 0:
                sp.append(mdl._gas_species("co2"))
            K = mdl._kij_matrix(sp, "co2" if x[2] > 0 else None, T, 0.0)
            n = [x[0]] + ([x[2]] if x[2] > 0 else [])
            V = Z * R * T / Pa
            Pb_ref = mdl._pressure(T, V, n, sp, K)
            lr = []
            for k in range(len(n)):
                m = [complex(v) for v in n]
                m[k] = complex(n[k], H)
                lr.append(mdl._F(T, V, m, sp, K).imag / H - np.log(Z))
            lk = [lp[0]] + ([lp[2]] if x[2] > 0 else [])
            rows.append((ph, x, T, Pb, ok, abs(Pb_ref - Pa) / Pa,
                         _rel(np.array(lk), np.array(lr))))
    finally:
        set_params(pkg, **saved)
    return rows


def main():
    import ms_ecpa
    pkg = load()
    sq2 = 2 ** 0.5
    print("== 1/2. kernel vs independent Helmholtz (complex step) + Euler ==")
    print(f"{'model':5s} {'ph':4s} {'x':20s} {'T':>7s} {'P':>6s} ok "
          f"{'relZ':>9s} {'rel lnphi':>9s} {'Euler':>9s}")
    worst = 0.0
    for lab, d1, d2, mod in (("SRK", 1.0, 0.0, ms_ecpa), ("PR", 1 + sq2, 1 - sq2, pkg)):
        if lab == "SRK":
            import ms_ecpa.newton  # noqa: F401
            import ms_ecpa.lnphi   # noqa: F401
        for r in check_kernel_vs_helmholtz(mod, lab, d1, d2):
            print(f"{r[0]:5s} {r[1]:4s} {str(r[2]):20s} {r[3]:7.2f} {r[4]:6.1f} "
                  f"{int(r[5])}  {r[6]:9.2e} {r[7]:9.2e} {r[8]:9.2e}")
            worst = max(worst, r[6], r[7])
    print(f"worst relative deviation: {worst:.2e}")
    print("\n== 2b. Gibbs-Duhem sum x_k dlnphi_k/dx_j (relative to largest term) ==")
    for lab, mod in (("SRK", ms_ecpa), ("PR", pkg)):
        for r in check_gibbs_duhem(mod, lab):
            print(f"{r[0]:5s} {r[1]:4s} {str(r[2]):20s} {r[3]:7.2f} {r[4]:6.1f}  {r[5]:9.2e}")
    print("\n== 3. PR fork vs Paper V e-PR-CPA F (its own water/CO2 parameters,"
          " delta-1 form, no cross-association) ==")
    try:
        rows = check_epr_cpa(pkg)
    except ImportError:
        print("skipped: set BENCH_CODE to the benchmark repository's code/ folder")
        rows = []
    for r in rows:
        print(f"{r[0]:4s} {str(r[1]):18s} {r[2]:7.2f} {r[3]:6.1f} ok={int(r[4])}"
              f"  |P_ref-P|/P={r[5]:9.2e}  rel lnphi={r[6]:9.2e}")


if __name__ == "__main__":
    main()
