"""Summary of the exact-route verification (twophase_exact.py output)."""
import json, sys
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1] / "results_cache"
for m in ("srk", "pr"):
    d = json.loads((RES / f"twophase_exact_{m}.json").read_text())
    ok = [r for r in d["rows"] if "fail" not in r]
    two = [r for r in ok if r["nphase"] == 2]
    mx = lambda f, rs: float(np.nanmax([f(r) for r in rs]))
    sa = lambda r: max(r["d_sa"]["dVdp"], r["d_sa"]["dVdT"], *[v for k, v in r["d_sa"]["v"].items() if k != "ions"])
    fdr = [r for r in two if "d_fd" in r and r["d_fd"]["same_phases"]]
    fd = lambda r: max(r["d_fd"]["dVdp"], r["d_fd"]["dVdT"], *[v for k, v in r["d_fd"]["v"].items() if k != "ions"])
    print(m, f"states {len(ok)} (two-phase {len(two)}, failed {len(d['rows'])-len(ok)})")
    print(f"  max rel diff vs FD-inner route: {mx(sa, two):.1e}; salt v: {mx(lambda r: r['d_sa']['v']['ions'], two):.1e}")
    print(f"  median                      : {np.median([sa(r) for r in two]):.1e}")
    print(f"  max rel diff vs flash FD ({len(fdr)} states): {mx(fd, fdr):.1e}")
    print(f"  Euler |sum N v - V|/V       : {mx(lambda r: abs(r['euler']), ok):.1e}")
    for k in ("aq_sym", "aq_maxwell", "gas_sym", "gas_maxwell"):
        vals = [r["chk"][k] for r in ok if k in r["chk"]]
        print(f"  {k:12s}                : {max(vals):.1e}")
