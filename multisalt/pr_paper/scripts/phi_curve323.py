"""Model osmotic coefficient curves of CaCl2 and MgCl2 at 323.15 K, 1 bar (engine route).

usage: python3 phi_curve323.py {srk|pr} OUT.json      (one model per process)
-> ../results_cache/phi_curve323_<model>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_bind as MB  # noqa: E402

MODEL, OUT = sys.argv[1], Path(sys.argv[2])
ent, eng = MB.bind(MODEL)
ms = np.round(np.arange(0.1, 9.01, 0.1), 2)
out = dict(provenance=MB.provenance(), T=323.15, m=ms.tolist())
for salt, i in (("CaCl2", 3), ("MgCl2", 4)):
    v = []
    for m in ms:
        x = np.zeros(6); x[1] = 2 * m; x[i] = m
        try:
            v.append(ent.phi_osm(323.15, 1.0, x))
        except Exception:  # noqa: BLE001
            v.append(float("nan"))
    out[salt] = v
OUT.write_text(json.dumps(out))
print(MODEL, "done")
