"""Tests of the association hook (ms_ecpa.association, extensions.association_scheme).

1. A scheme that restates the production four-site scheme reproduces the
   production kernels (aqueous with both gases present, and gas phase).
2. The implicit site-fraction and Pw derivatives agree with finite
   differences for an asymmetric (one-acceptor-site CO2) scheme.
3. With nothing registered the default path is bit-identical to the
   capture on ae63d48 (tests/assoc_hook_probe.py compare).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ms_ecpa import association as A
from ms_ecpa import extensions as ext
from ms_ecpa import parameters as prm
from ms_ecpa.lnphi import lnphi_aq, lnphi_gas


class _Production:
    def association_scheme(self, T):
        s = prm.s13_of_T(T)
        return A.AssociationScheme((2, 2), (2, 2), (prm.S12A, s), (prm.S12A, s))


@pytest.fixture
def production_scheme():
    ext.register(_Production())
    yield
    ext.unregister()


MIX = np.array([1.2, 1.6, 0.1, 0.1, 0.1, 0.05])


@pytest.mark.parametrize("T", [278.15, 323.15, 423.15])
@pytest.mark.parametrize("P", [10e5, 300e5])
def test_aqueous_equivalence(T, P):
    x = np.array([0.97, 0.005, 0.025])
    ref = np.array(lnphi_aq(x, MIX, T, P))
    ext.register(_Production())
    try:
        got = np.array(lnphi_aq(x, MIX, T, P))
    finally:
        ext.unregister()
    assert np.max(np.abs(got - ref)) < 1e-9


@pytest.mark.parametrize("T", [278.15, 323.15, 473.15])
@pytest.mark.parametrize("y", [(0.01, 0.0, 0.99), (0.005, 0.3, 0.695)])
def test_gas_equivalence(T, y):
    y = np.array(y)
    ref = np.array(lnphi_gas(y, T, 100e5))
    ext.register(_Production())
    try:
        got = np.array(lnphi_gas(y, T, 100e5))
    finally:
        ext.unregister()
    assert np.max(np.abs(got - ref)) < 1e-9


def _state(N, V, sch, T=298.15):
    x = N / N.sum()
    rho = N.sum() / V
    b = prm.b1 * x[0] + prm.b2 * x[1] + prm.b3 * x[2]
    eta = b * rho / 4
    g = 1 / (1 - 1.9 * eta)
    dg = 1.9 / (1 - 1.9 * eta) ** 2
    delta = g * prm.kappaW * (np.exp(prm.epsW / T) - 1)
    a, d = A.solve_all(1.0, (x[1], x[2]), x[0], delta * rho, sch,
                       tol=1e-15, maxiter=4000)
    st = A.site_state(a, d, 1.0, x, delta * rho, sch)
    Pww, Pk = A.permittivity_terms(st, x, rho, delta, sch)
    VddV = -delta * eta * dg / g
    NddN = tuple(delta * eta * bk * dg / (g * b) for bk in (prm.b1, prm.b2, prm.b3))
    return st, x, rho, delta, VddV, NddN, Pww, Pww + sum(Pk)


def test_derivatives_one_site_co2():
    sch = A.AssociationScheme(nA=(0, 1), nD=(0, 0), fA=(0, 0.35), fD=(0, 0))
    N = np.array([0.9, 0.03, 0.07])
    V = N.sum() * 2.2e-5
    st, x, rho, delta, VddV, NddN, _, _ = _state(N, V, sch)
    dX = A.fraction_derivatives(st, x, rho, delta, sch, VddV, NddN)
    pd = A.permittivity_derivatives(st, x, rho, delta, sch, dX, VddV, NddN)

    def vec(s):
        return np.array([s.a, s.d, s.XA[0], s.XA[1], s.XD[0], s.XD[1]])

    h = 1e-6
    sp, sm = _state(N, V * (1 + h), sch), _state(N, V * (1 - h), sch)
    assert np.max(np.abs(np.real(dX["V"]) - (vec(sp[0]) - vec(sm[0])) / (2 * h))) < 1e-8
    assert abs(pd["VdPwdV"] - (sp[7] - sm[7]) / (2 * h)) < 1e-8
    for k in range(3):
        e = np.zeros(3)
        e[k] = N.sum() * h
        sp, sm = _state(N + e, V, sch), _state(N - e, V, sch)
        assert np.max(np.abs(np.real(dX[k + 1]) - (vec(sp[0]) - vec(sm[0])) / (2 * h))) < 1e-8
        assert abs(pd["NdPwwdN"][k] - (sp[6] - sm[6]) / (2 * h)) < 1e-8
        assert abs(pd["NdPwdN"][k] - (sp[7] - sm[7]) / (2 * h)) < 1e-8


def test_default_path_bit_identical():
    here = Path(__file__).resolve().parent
    r = subprocess.run([sys.executable, str(here / "assoc_hook_probe.py"), "compare"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
