"""SI table rows: contributions of each Helmholtz-energy term to the osmotic coefficient at
298.15 K, 1 bar, for CaCl2 and MgCl2 at 2.5 and 6 mol/kg (../results_cache/phi_scan_<m>.json).

usage: python3 tab_phi_parts.py [OUTDIR]      -> OUTDIR/tab_phi_parts_rows.tex (default ../tables)
"""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parents[1]
RES = H / "results_cache"
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "tables"
KEYS = ("ideal", "srk", "assoc", "dh", "born", "ext", "phi")
rows = []
for mod, lab in (("srk", "SRK"), ("pr", "PR")):
    d = json.loads((RES / f"phi_scan_{mod}.json").read_text())["scan298"]
    for salt, tex in (("CaCl2", r"\ce{CaCl2}"), ("MgCl2", r"\ce{MgCl2}")):
        r = {q["m"]: q for q in d[salt]}
        for m in (2.5, 6.0):
            rows.append(f"{lab} & {tex} & {m:.1f} & " + " & ".join(f"{r[m][k]:+.2f}" for k in KEYS) + r" \\")
        rows.append(f" & & change & " + " & ".join(f"{r[6.0][k]-r[2.5][k]:+.2f}" for k in KEYS) + r" \\")
OUTDIR.mkdir(parents=True, exist_ok=True)
(OUTDIR / "tab_phi_parts_rows.tex").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
