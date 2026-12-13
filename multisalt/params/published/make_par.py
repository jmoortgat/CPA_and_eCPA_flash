"""Write the compiled-library parameter file (.par) of each published model.

    python params/published/make_par.py            # all three
    python params/published/make_par.py ms_ecpa_plus_pr

ms-eCPA        the kernel defaults (fortran/tools/gen_params.py writes the same file to
               fortran/params/paperII_III.par); load into libecpa.
ms-eCPA+       bound exactly as every fit and score binds it (ms_ecpa_plus/refit/refit_iv.bind
(SRK, PR)      with the published x56 / binaries); the file holds EVERY parameter the
               compiled engine then contains, read back from the engine; load into
               libecpa_plus / libecpa_plus_pr after ecpa_plus_install().

The PR transfer-gas kij (transfer_kij.json) are not engine parameters: they are applied
when a transfer gas is bound into the CH4 slot (ms_ecpa.transfer, LIBRARY.md).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUB = ROOT / "params" / "published"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ms_ecpa_plus" / "refit"))
sys.path.insert(0, str(ROOT / "fortran" / "tools"))
os.environ.setdefault("MS_ECPA_ROOT", str(ROOT))


def make_ms_ecpa():
    out = PUB / "ms_ecpa" / "ms_ecpa.par"
    out.parent.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "fortran" / "params" / "paperII_III.par", out)
    return out


def make_plus(cubic):
    import refit_iv as R
    from ms_ecpa_plus.fortran import plus_values
    sub = "ms_ecpa_plus_pr" if cubic == "pr" else "ms_ecpa_plus"
    if cubic == "pr":
        R.set_cubic("pr", "pr_water_epsSRK.json")
    R.NO_VANTHOFF = True
    R.VARIANT = "final"
    x = R.load_x(str(PUB / sub / "x56.json"))
    bv = R.load_bin(str(PUB / sub / "binaries.json"))
    R.bind(x, bv)
    eng = R._engine()
    if cubic == "pr":
        from ms_ecpa_plus import pr as PRF
        core = PRF.collect_par()
    else:
        import gen_params
        core = gen_params.collect()
    names = list(core) + [k for k in plus_values() if k not in core]
    d = {n: [float(v) for v in eng.get_param(n)] for n in names}
    import gen_params
    out = PUB / sub / f"{sub}.par"
    gen_params.write_par(d, out, [
        f"{'ms-eCPA+(PR)' if cubic == 'pr' else 'ms-eCPA+ (SRK)'}: published parameter set,",
        "read back from the compiled engine after ms_ecpa_plus/refit/refit_iv.bind",
        "(params/published/make_par.py); load into "
        + ("libecpa_plus_pr" if cubic == "pr" else "libecpa_plus") + " after ecpa_plus_install()"])
    return out


if __name__ == "__main__":
    want = sys.argv[1:] or ["ms_ecpa", "ms_ecpa_plus", "ms_ecpa_plus_pr"]
    for w in want:
        if w == "ms_ecpa":
            print("wrote", make_ms_ecpa())
        else:
            # one cubic per process (refit_iv holds process-wide state)
            if len(want) > 1:
                os.system(f"{sys.executable} {__file__} {w}")
            else:
                print("wrote", make_plus("pr" if w.endswith("_pr") else "srk"))
