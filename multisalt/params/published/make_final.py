"""Write the final parameter files of ms-eCPA+ and ms-eCPA+(PR) (the Born(T) versions used
in the PR paper and in Paper V) from the checkpoints of the final all-data refit.

    python params/published/make_final.py srk <checkpoint.json>
    python params/published/make_final.py pr  <checkpoint.json>

The checkpoint holds the fitted vector as name -> value ("x_best"): 54 of the 56 brine
parameters, the 9 water-gas parameters, the transfer-gas parameters (kij(T) and ion-energy
factors of N2, H2, C2H6, C3H8) and the Born(T) laws of Ca2+ and Mg2+. This script writes them
as final.json in the model's folder, with the two brine parameters the model holds at zero
(dU_NaSO4_kK, Ehyd_R_K) filled in from the published 56-vector. The values are copied, not
recomputed or rounded.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PUB = Path(__file__).resolve().parent
FOLDER = {"srk": PUB / "ms_ecpa_plus", "pr": PUB / "ms_ecpa_plus_pr"}
NAME = {"srk": "ms-eCPA+ Born(T)", "pr": "ms-eCPA+(PR) Born(T)"}
FIXED = {"dU_NaSO4_kK": 0.0, "Ehyd_R_K": 0.0}
BIN_NAMES = ("Ak13", "Bk13", "Ck13", "CO2X_B0", "CO2X_B1", "CO2X_B2", "Ak12", "Bk12", "Ck12")
TRANSFER = ("n2", "h2", "c2h6", "c3h8")
BORN_IONS = ("Ca", "Mg")
BORN_KEYS = ("b1", "b2", "dA", "dC")


def build(cubic, ckpt):
    raw = Path(ckpt).read_bytes()
    d = json.loads(raw)
    x = {k: float(v) for k, v in d["x_best"].items()}
    pub = json.loads((FOLDER[cubic] / "x56.json").read_text())
    names56 = list(pub["names"])
    x56 = []
    for n, v in zip(names56, pub["x"]):
        if n in FIXED:
            assert float(v) == FIXED[n], (n, v)
            assert n not in x, n
            x56.append(FIXED[n])
        else:
            x56.append(x.pop(n))
    binaries = {k: x.pop(k) for k in BIN_NAMES}
    binaries["CO2X_MODE"] = 1
    transfer = {}
    for g in TRANSFER:
        t = {"kij": [x.pop(f"tr_{g}_k{i}") for i in range(3)]}
        for key, tag in (("s_nacl", "snacl"), ("s_k", "sk")):
            if f"tr_{g}_{tag}" in x:
                t[key] = x.pop(f"tr_{g}_{tag}")
        transfer[g] = t
    born = {ion: {k: x.pop(f"born_{k}_{ion}") for k in BORN_KEYS} for ion in BORN_IONS}
    assert not x, f"parameters not placed: {sorted(x)}"
    fam = d.get("aad_best", [None, {}])[1]
    return {
        "model": NAME[cubic],
        "description": (
            "Final parameters of the Born(T) version: all-data refit on GasBrineBench v1.2 "
            "(objective: average absolute deviation over the property families). Used in "
            "the PR paper (Ind. Eng. Chem. Res. 65(48) 25497-25513) and in the gas-brine EoS "
            "benchmark (Fuel, doi 10.1016/j.fuel.2026.142685)."),
        "source": {"fit": d.get("model"), "start": d.get("label"),
                   "checkpoint_md5": hashlib.md5(raw).hexdigest(),
                   "rows_fitted": d.get("n_rows_fit"), "cost": d.get("cost"),
                   "aad_by_family": {k: v.get("aad") for k, v in fam.items()}},
        "x56": {"names": names56, "x": x56},
        "binaries": binaries,
        "transfer": transfer,
        "born_laws": born,
    }


def main(argv):
    cubic, ckpt = argv[0].lower(), argv[1]
    out = FOLDER[cubic] / "final.json"
    out.write_text(json.dumps(build(cubic, ckpt), indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
