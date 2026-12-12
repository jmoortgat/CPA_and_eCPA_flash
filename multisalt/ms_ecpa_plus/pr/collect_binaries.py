"""Pick the best start per gas from fit_binaries outputs.

    python -m ms_ecpa_plus.pr.collect_binaries DIR

DIR holds <gas>/start<k>/result.json (or best.json while running). Writes
DIR/bin.json    CO2 and CH4 values (refit_iv --bin)
DIR/gas_kij.json k12(T) of N2/H2/C2H6/C3H8 (refit_iv --gas-kij)
DIR/summary.json every start: J, block AADs, status, nfev, wall time
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    d = Path(argv[0])
    summ, best = {}, {}
    for gdir in sorted(p for p in d.iterdir() if p.is_dir()):
        gas = gdir.name
        rows = {}
        for sdir in sorted(gdir.glob("start*")):
            f = sdir / "result.json"
            partial = not f.exists()
            if partial:
                f = sdir / "best.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            b = r.get("blocks", {})
            rows[sdir.name] = dict(
                J=r["J"], theta=r["theta"],
                x_aad=b.get("x", {}).get("aad_pct"), y_aad=b.get("y", {}).get("aad_pct"),
                x_conv=f'{b.get("x", {}).get("n_conv")}/{b.get("x", {}).get("n")}',
                y_conv=f'{b.get("y", {}).get("n_conv")}/{b.get("y", {}).get("n")}',
                status=("running" if partial else r.get("status")),
                nfev=r.get("nfev"), wall_s=r.get("wall_s"),
                S13_negative_T=r.get("S13_negative_T"),
                CO2X_MODE=r.get("CO2X_MODE", 0), scheme=r.get("scheme", "S13"))
        if not rows:
            continue
        k = min(rows, key=lambda s: rows[s]["J"])
        summ[gas] = dict(best=k, starts=rows,
                         n_converged=sum(v["status"] == "converged" for v in rows.values()))
        best[gas] = rows[k]["theta"]
    binv, kij = {}, {}
    for gas, th in best.items():
        if gas in ("co2", "ch4"):
            binv.update(th)
            if gas == "co2":
                binv["CO2X_MODE"] = summ[gas]["starts"][summ[gas]["best"]]["CO2X_MODE"]
        else:
            kij[gas] = [th["Ak12"], th["Bk12"], th["Ck12"]]
    (d / "bin.json").write_text(json.dumps(binv, indent=1))
    (d / "gas_kij.json").write_text(json.dumps(kij, indent=1))
    (d / "summary.json").write_text(json.dumps(summ, indent=1))
    for gas, s in summ.items():
        b = s["starts"][s["best"]]
        print(f"{gas:5s} best {s['best']:8s} J={b['J']:.5f} x={b['x_aad']} y={b['y_aad']} "
              f"conv {s['n_converged']}/{len(s['starts'])}")


if __name__ == "__main__":
    main()
