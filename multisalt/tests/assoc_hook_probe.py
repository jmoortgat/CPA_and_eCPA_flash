"""Bit-identity probe for the association hook (assoc-hooks branch).

    python3 tests/assoc_hook_probe.py capture   # writes tests/baselines/assoc_hook_probe.npz
    python3 tests/assoc_hook_probe.py compare   # compares the current kernel to it

With no association extension registered, every number here must be
bit-identical to the capture taken on ae63d48 (tag v-baseline-pre-assoc-hooks).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ms_ecpa.lnphi import lnphi_aq, lnphi_gas  # noqa: E402
from ms_ecpa.flash import flash_kv  # noqa: E402
from ms_ecpa.stability import stability_flash  # noqa: E402

OUT = Path(__file__).resolve().parent / "baselines" / "assoc_hook_probe.npz"

NACL = np.array([1.0, 1.0, 0, 0, 0, 0])
MIX = np.array([1.2, 1.6, 0.1, 0.1, 0.1, 0.05])
ZERO = np.zeros(6)


def cases():
    aq, gas, fl = [], [], []
    for T in (278.15, 298.15, 323.15, 373.15, 423.15, 473.15):
        for Pb in (10.0, 100.0, 300.0):
            for mi in (ZERO, NACL, MIX):
                for x in ((0.98, 0.0, 0.02), (0.99, 0.01, 0.0), (0.97, 0.005, 0.025)):
                    aq.append((np.array(x), mi, T, Pb * 1e5))
            for y in ((0.01, 0.0, 0.99), (0.003, 0.997, 0.0), (0.005, 0.3, 0.695)):
                gas.append((np.array(y), T, Pb * 1e5, None))
                gas.append((np.array(y), T, Pb * 1e5, 0.3))
            for mi in (ZERO, NACL):
                for z in ((0.5, 0.0, 0.5), (0.5, 0.5, 0.0), (0.6, 0.2, 0.2)):
                    fl.append((T, Pb, np.array(z), mi))
    return aq, gas, fl


def run():
    aq, gas, fl = cases()
    out = {}
    v = []
    for x, mi, T, P in aq:
        try:
            v.append(lnphi_aq(x, mi, T, P))
        except Exception:
            v.append((np.nan,) * 3)
    out["aq"] = np.array(v)
    v = []
    for y, T, P, Z0 in gas:
        try:
            v.append(lnphi_gas(y, T, P, Z_init=Z0))
        except Exception:
            v.append((np.nan,) * 3)
    out["gas"] = np.array(v)
    v = []
    for T, Pb, z, mi in fl:
        row = []
        for f in (flash_kv, stability_flash):
            try:
                r = f(T, Pb, z, mi)
                rr = getattr(r, "flash_result", None) or r
                row += [float(getattr(rr, "beta", np.nan)), float(getattr(r, "tpd_min", np.nan) or np.nan)]
                row += list(np.ravel(getattr(rr, "x_aq", [np.nan] * 3))[:3])
                row += list(np.ravel(getattr(rr, "y_gas", [np.nan] * 3))[:3])
            except Exception:
                row += [np.nan] * 8
        v.append(row)
    out["flash"] = np.array(v, dtype=float)
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "compare"
    cur = run()
    if mode == "capture":
        np.savez(OUT, **cur)
        print("captured", {k: v.shape for k, v in cur.items()},
              "nan counts", {k: int(np.isnan(v).sum()) for k, v in cur.items()})
        return 0
    ref = np.load(OUT)
    bad = 0
    for k in ref.files:
        a, b = ref[k], cur[k]
        same = np.array_equal(a, b, equal_nan=True)
        diff = np.nanmax(np.abs(a - b)) if a.shape == b.shape else np.inf
        print(f"{k:6s} bit-identical={same} max|diff|={diff:.3e} n={a.size}")
        bad += (not same)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
