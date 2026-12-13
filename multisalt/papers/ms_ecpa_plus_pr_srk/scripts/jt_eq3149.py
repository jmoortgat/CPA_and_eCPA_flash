"""Joule-Thomson check with Firoozabadi (2016), Eq. 3.149:
    mu = (R T^2 / P) (dZ/dT)_P / c_P
(dZ/dT)_P by central difference of the model's own Z on the same root as pure_co2_sw.py
(independent of the exact dV/dT used there); c_P as in pure_co2_sw.py.  Compared with the
stored mu of results_cache/pure_co2_{model}.json (Fig. 3) and with Span-Wagner.
Usage: python jt_eq3149.py {srk|pr} OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

MODEL, OUT = sys.argv[1], Path(sys.argv[2])
sys.argv = [sys.argv[0], MODEL, "/dev/null"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pure_co2_sw as PC  # noqa: E402

HZ = 0.05   # K
old = {(r["T"], round(r["p"], 6)): r for r in json.loads(
    (Path(__file__).resolve().parents[1] / "results_cache" / f"pure_co2_{MODEL}.json").read_text())["rows"]
    if "fail" not in r}
rows = []
for (T, p), r in sorted(old.items()):
    try:
        zp = float(PC.root(T + HZ, p)[0])
        zm = float(PC.root(T - HZ, p)[0])
    except Exception as e:  # noqa: BLE001
        continue
    if abs(zp - zm) > 0.2:          # the root changed between T-h and T+h
        continue
    dZdT = (zp - zm) / (2 * HZ)
    mu = PC.RG * T * T / (p * 1e5) * dZdT / r["cp"] * 1e6          # K/MPa
    rows.append(dict(T=T, p=p, mu_eq3149=mu, mu_fig3=r["mu"], mu_sw=r["mu_sw"],
                     dense=r["dense"], same_phase=r["same_phase"]))
OUT.write_text(json.dumps(dict(rows=rows, provenance=PC.X.W.MB.provenance())))
d = np.array([[x["mu_eq3149"], x["mu_fig3"]] for x in rows])
print(MODEL, len(rows), "states; max |Eq.3.149 - Fig.3| = %.2e K/MPa; max rel %.2e"
      % (np.max(np.abs(d[:, 0] - d[:, 1])), np.max(np.abs(d[:, 0] / d[:, 1] - 1))))
