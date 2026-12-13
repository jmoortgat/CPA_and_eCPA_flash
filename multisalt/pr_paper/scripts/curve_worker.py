#!/usr/bin/env python3
"""Salt-free CO2-H2O y_H2O(P) isotherms for one model (Fig. 2 curves).

    python3 curve_worker.py {srk|pr} OUT.json

Model: model_bind.py (the final Born(T) models); the output records
the model, parameter file and code versions ("provenance").
"""
import json
import sys
from pathlib import Path

import numpy as np

model, out = sys.argv[1:3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_bind as MB  # noqa: E402
ENT, _ = MB.bind(model)

TS = [298.15, 323.15, 373.15, 423.15]
PG = np.geomspace(2.0, 700.0, 70)
res = {"provenance": MB.provenance()}
for T in TS:
    ys = []
    for p in PG:
        try:
            v = float(ENT.y_h2o("co2", T, float(p), [0.0] * 6))
        except Exception:  # noqa: BLE001
            v = float("nan")
        ys.append(v if np.isfinite(v) else None)
    res[f"{T:.2f}"] = {"P": PG.tolist(), "y": ys}
    print(T, flush=True)
Path(out).write_text(json.dumps(res))
