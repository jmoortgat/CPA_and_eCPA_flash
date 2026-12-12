"""Divalent-cation extension of ms-eCPA+ and ms-eCPA+(PR): temperature-dependent Born radius
and Peneloux shift of Ca2+ and Mg2+ (the Born(T) versions used from Paper V on).

    from ms_ecpa_plus import born
    born.apply(born.load_law(pr=False), eng)      # after every bind of the published model

Per ion i with law (b1, b2, dA, dC), x = (T - 298.15)/100, y = (T - 298.15)/Tc1:
    R_B,i(T) = R_B,i(298.15) (1 + b1 x + b2 x**2)             (kernel switch born_b1, born_b2)
    pen_i(T) = pen_i,published(T) + (dA y + dC y**2) 1e-6      (A_Peni += dA,
                                                                B_Peni -= dA 298.15/Tc1,
                                                                C_Peni = dC)
Both vanish at 298.15 K and are polynomials in T, so every T-derivative is continuous
(the caloric properties need the first and second).  The laws are published parameters of the two models:
params/published/ms_ecpa_plus/born_laws.json and params/published/ms_ecpa_plus_pr/born_laws.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAW_FILES = {False: ROOT / "params/published/ms_ecpa_plus/born_laws.json",
             True: ROOT / "params/published/ms_ecpa_plus_pr/born_laws.json"}
ION_INDEX = {"Na": 0, "Cl": 1, "K": 2, "Ca": 3, "Mg": 4, "SO4": 5}
_PUB_A = None      # published A_Peni, saved before the first application in this process
_LAST_B = None     # (B_Peni written by the last call, the published B_Peni it started from)


def load_law(pr: bool = False) -> dict:
    """{ion index: (b1, b2, dA, dC)} of the published Born(T) laws of ms-eCPA+ (pr=False) or
    ms-eCPA+(PR) (pr=True)."""
    rec = json.loads(LAW_FILES[bool(pr)].read_text())
    return {ION_INDEX[k]: (v["b1"], v["b2"], v["dA"], v["dC"]) for k, v in rec["ions"].items()}


def apply(law: dict, eng=None, pr: bool = False) -> None:
    """Set the laws as ABSOLUTE values from the published arrays: Python core module (and
    the PR fork, which syncs every non-cubic parameter from it), colligative snapshot and,
    if given, the compiled engine.  Call after every bind of the published parameters
    (a bind rewrites B_Peni from the parameter vector; A_Peni is never fitted, so its
    published value is the one seen at the first call in the process)."""
    global _PUB_A, _LAST_B
    import ms_ecpa.parameters as P
    if _PUB_A is None:
        _PUB_A = np.array(P.A_Peni, float)
    pub_A, pub_B = _PUB_A, np.array(P.B_Peni, float)
    # B_Peni is fitted and rewritten by every real bind.  If no bind happened since the
    # last call (only the law changed), B_Peni still carries the last shift: undo it, so
    # repeated calls never stack.
    if _LAST_B is not None and np.array_equal(pub_B, _LAST_B[0]):
        pub_B = _LAST_B[1].copy()
    b1, b2, C = np.zeros(6), np.zeros(6), np.zeros(6)
    A, B = pub_A.copy(), pub_B.copy()
    for i, (c1, c2, dA, dC) in law.items():
        b1[i], b2[i], C[i] = c1, c2, dC
        A[i] = pub_A[i] + dA
        B[i] = pub_B[i] - dA * 298.15 / P.Tc1
    P.born_b1[:], P.born_b2[:], P.C_Peni[:] = b1, b2, C
    P.A_Peni[:], P.B_Peni[:] = A, B
    _LAST_B = (np.array(B, float), np.array(pub_B, float))
    if pr:
        from ms_ecpa_plus import pr as PRF
        PRF.sync_from_srk()
    from ms_ecpa_plus import _refresh_colligative
    _refresh_colligative()
    if eng is not None:
        for k, v in (("born_b1", b1), ("born_b2", b2), ("C_Peni", C), ("A_Peni", A), ("B_Peni", B)):
            eng.set_param(k, [float(x) for x in v])
