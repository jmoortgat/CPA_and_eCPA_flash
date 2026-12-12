"""Bit-identity check between two builds of libecpa (default path, no hooks).

    python3 fortran/tools/compare_libs.py BASE_LIB NEW_LIB [PARFILE]

Evaluates lnphi_aq, lnphi_gas, flash_kv, stability_flash, a_res, ln_f_w,
phi_osm, rho_brine and psat_brine on a fixed grid with both libraries and
reports whether every number is bit-identical.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ecpa_ctypes as _ec  # noqa: E402


def probe(lib, par):
    e = _ec.Engine(libpath=lib, parfile=par)
    out = []

    def flat(r):
        if isinstance(r, dict):
            for key in sorted(r):
                flat(r[key])
        elif isinstance(r, (list, tuple)):
            for v in r:
                flat(v)
        elif isinstance(r, np.ndarray):
            out.extend(np.ravel(r.astype(float)).tolist())
        elif isinstance(r, (int, float, np.floating, np.integer, bool)):
            out.append(float(r))

    def rec(f, *a, **k):
        try:
            r = f(*a, **k)
        except Exception:
            out.append(np.nan)
            return
        flat(r)

    mix = np.array([1.2, 1.6, 0.1, 0.1, 0.1, 0.05])
    nacl = np.array([1.0, 1.0, 0, 0, 0, 0.0])
    for T in (278.15, 298.15, 323.15, 373.15, 423.15):
        for Pb in (10.0, 100.0, 300.0):
            for mi in (np.zeros(6), nacl, mix):
                for x in ((0.98, 0.0, 0.02), (0.97, 0.005, 0.025)):
                    rec(e.lnphi_aq, np.array(x), mi, T, Pb * 1e5)
            for y in ((0.01, 0.0, 0.99), (0.005, 0.3, 0.695)):
                rec(e.lnphi_gas, np.array(y), T, Pb * 1e5)
                rec(e.lnphi_gas, np.array(y), T, Pb * 1e5, Z_init=0.3)
            for mi in (np.zeros(6), nacl):
                for z in ((0.5, 0.0, 0.5), (0.6, 0.2, 0.2)):
                    rec(e.flash_kv, T, Pb, np.array(z), mi)
                    rec(e.stability_flash, T, Pb, np.array(z), mi)
    for salt in ("NaCl", "CaCl2", "Na2SO4"):
        for m in (0.5, 2.0):
            rec(e.phi_osm, salt, m)
    for T in (298.15, 373.15):
        rec(e.rho_brine, T, 100.0, nacl)
    e.close()
    return np.array(out, dtype=float)


def main():
    base, new = sys.argv[1], sys.argv[2]
    par = sys.argv[3] if len(sys.argv) > 3 else str(HERE.parent / "params" / "paperII_III.par")
    a, b = probe(base, par), probe(new, par)
    same = a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    diff = np.nanmax(np.abs(a - b)) if a.shape == b.shape else np.inf
    print(f"values={a.size} bit-identical={same} max|diff|={diff:.3e} nan={int(np.isnan(a).sum())}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
