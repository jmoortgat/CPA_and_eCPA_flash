"""The compiled transfer-gas functions (ecpa_transfer_bind / _solve, fortran/src/ecpa_transfer.f90)
against the Python definition (ms_ecpa/transfer.py) on the SAME engine: the bound slot values,
the molality, y_H2O and the solved/unsolved status must be bit-identical, for SRK (ms-eCPA) and
PR (ms-eCPA+(PR), its own transfer kij), at the published CH4-ion energies and at perturbed
ones, over a grid of states for all four gases.  Also: ecpa_transfer_data.f90 is up to date.

Run:  PYTHONPATH=. python -m pytest fortran/tools/test_transfer_lib.py -q
"""
import ctypes as ct
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "fortran" / "tools")]
from ecpa_ctypes import Engine                                   # noqa: E402
from ms_ecpa import transfer as TR                               # noqa: E402

CODES = {"n2": 1, "h2": 2, "c2h6": 3, "c3h8": 4}
EXT = "dylib" if sys.platform == "darwin" else "so"


def _setup(lib):
    lib.ecpa_transfer_bind.argtypes = [ct.c_void_p, ct.c_int, ct.c_double, ct.c_int,
                                       ct.c_void_p, ct.c_double, ct.c_double, ct.c_void_p]
    lib.ecpa_transfer_bind.restype = ct.c_int
    lib.ecpa_transfer_restore.argtypes = [ct.c_void_p, ct.POINTER(ct.c_double)]
    lib.ecpa_transfer_solve.argtypes = [ct.c_void_p, ct.c_int, ct.c_double, ct.c_double,
                                        ct.POINTER(ct.c_double), ct.c_int, ct.c_void_p,
                                        ct.c_double, ct.c_double, ct.POINTER(ct.c_double),
                                        ct.POINTER(ct.c_double)]
    lib.ecpa_transfer_solve.restype = ct.c_int
    lib.ecpa_transfer_slot_size.restype = ct.c_int


def _states():
    for gas, T, P, brine in itertools.product(
            CODES, (283.15, 323.15, 373.15, 448.15), (5.0, 50.0, 150.0, 400.0),
            ("water", "nacl", "kcl")):
        if brine == "kcl" and gas in ("n2", "h2"):
            continue
        mi = {"water": [0.0] * 6, "nacl": [2.0, 2.0, 0, 0, 0, 0],
              "kcl": [0, 1.5, 1.5, 0, 0, 0]}[brine]
        yield gas, T, P, np.array(mi, float)


def _compare(eng, lib, cubic, kij_of, abm):
    h = ct.c_void_p(eng.h)
    n = 0
    for gas, T, P, mi in _states():
        kij = kij_of.get(gas)
        kbuf = (ct.c_double * 3)(*kij) if kij is not None else None
        m, y = ct.c_double(), ct.c_double()
        rc = lib.ecpa_transfer_solve(h, CODES[gas], T, P, (ct.c_double * 6)(*mi), cubic,
                                     ct.cast(kbuf, ct.c_void_p) if kbuf else None, -1.0, -1.0,
                                     ct.byref(m), ct.byref(y))
        try:
            mp, yp = TR.evaluate_engine(eng, gas, T, P, mi, float(eng.get_param("R")[0]),
                                        float(eng.get_param("Mw")[0]), kij=kij, abm=abm)
            ref = 0
        except RuntimeError:
            ref = 1
        assert rc == ref, (gas, T, P, mi, rc, ref)
        if rc == 0:
            assert (m.value, y.value) == (mp, yp), (gas, T, P, mi, m.value, mp, y.value, yp)
        n += 1
        # bind only: every slot value equals the Python binding exactly
        saved = (ct.c_double * lib.ecpa_transfer_slot_size())()
        lib.ecpa_transfer_bind(h, CODES[gas], T, cubic,
                               ct.cast(kbuf, ct.c_void_p) if kbuf else None, -1.0, -1.0,
                               ct.cast(saved, ct.c_void_p))
        b = TR.binding(gas, T, np.array(saved[13:19]), np.array(saved[19:25]),
                       float(eng.get_param("R")[0]), kij=kij, abm=abm)
        for k, v in b["scalars"].items():
            assert float(eng.get_param(k)[0]) == v, (gas, k)
        assert np.array_equal(eng.get_param("A_U2i"), b["A"]), gas
        assert np.array_equal(eng.get_param("B_U2i"), b["B"]), gas
        lib.ecpa_transfer_restore(h, saved)
    return n


def test_data_module_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "fortran" / "tools" / "gen_transfer.py"),
                        "--check"], capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT), **__import__("os").environ})
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("perturb", [1.0, 1.07])
def test_srk_ms_ecpa(perturb):
    lib_path = ROOT / "fortran" / "build" / f"libecpa.{EXT}"
    eng = Engine(libpath=str(lib_path), parfile=str(ROOT / "params/published/ms_ecpa/ms_ecpa.par"))
    _setup(eng.lib)
    eng.set_param("A_U2i", eng.get_param("A_U2i") * perturb)
    assert _compare(eng, eng.lib, 0, {}, None) > 100


def test_pr_ms_ecpa_plus():
    from ms_ecpa_plus import pr as PRF
    from ms_ecpa_plus.fortran import PlusEngine
    Q = PRF.load().parameters
    eng = PlusEngine(libpath=str(PRF.plus_lib()),
                     parfile=str(ROOT / "params/published/ms_ecpa_plus_pr/ms_ecpa_plus_pr.par"))
    _setup(eng.lib)
    kij = {g: tuple(v) for g, v in json.loads(
        (ROOT / "params/published/ms_ecpa_plus_pr/transfer_kij.json").read_text()).items()}

    def abm(R, Tc, Pc, w):
        return (Q.OMEGA_B * R * Tc / Pc, Q.OMEGA_A * R ** 2 * Tc ** 2 / Pc, Q.pr_m(w))
    assert _compare(eng, eng.lib, 1, kij, abm) > 100
