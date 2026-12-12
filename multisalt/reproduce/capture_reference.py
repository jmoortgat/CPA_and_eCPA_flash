#!/usr/bin/env python3
"""Write reproduce/reference_states.json from the current kernel.

Recomputes, at the states already listed in the file, the flash results
(phases, route, tpd, beta, both phase compositions, both compressibilities,
eps_r, converged) and the CO2-free brine densities. Run it only for a change
that is meant to move results, and say in the commit what moved; for any
other change, ``verify_reference.py`` must report the file unchanged.

    python3 reproduce/capture_reference.py
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

from ms_ecpa import stability_flash  # noqa: E402
from fig_brine_density import predict_rho_brine  # noqa: E402

OUT = HERE / "reference_states.json"


def _flash(s):
    r = stability_flash(s["T"], s["P"], np.array(s["z"]), np.array(s["mi"]),
                        salinity_convention="as-aqueous")
    out = {k: s[k] for k in ("T", "P", "z", "mi")}
    out.update(phases=int(r.phases), route=int(r.route), tpd=float(r.tpd_min))
    fr = r.flash_result
    if fr is not None:
        out.update(beta=float(fr.beta), x_aq=[float(v) for v in fr.x_aq],
                   y_gas=[float(v) for v in fr.y_gas], Z_aq=float(fr.Z_aq),
                   Z_gas=float(fr.Z_gas), eps_r=float(fr.eps_r),
                   conv=bool(fr.converged))
    return out


def _rho(s):
    try:
        rho = float(predict_rho_brine(s["T"], s["P"], np.array(s["mi"]))[0])
    except Exception:  # noqa: BLE001 -- recorded as NaN, as before
        rho = math.nan
    return {"T": s["T"], "P": s["P"], "mi": s["mi"], "rho": rho}


def main() -> int:
    ref = json.loads(OUT.read_text())
    new = {"flash": [], "rho": [_rho(s) for s in ref["rho"]]}
    for i, s in enumerate(ref["flash"]):
        try:
            new["flash"].append(_flash(s))
        except Exception as exc:  # noqa: BLE001
            new["flash"].append({**{k: s[k] for k in ("T", "P", "z", "mi")},
                                 "err": f"{type(exc).__name__}: {exc}"})
        if (i + 1) % 200 == 0:
            print(f"{i + 1} / {len(ref['flash'])}", flush=True)
    OUT.write_text(json.dumps(new))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
