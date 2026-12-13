"""Summary numbers of the two-phase compressibility comparison.

Reads ../results_cache/twophase_{srk,pr}.json (twophase_worker.py) and returns a
dict of numbers for make_tables.py (macros) and the figure script.
Relative differences are (PR - SRK) / SRK at equal T, p, feed and brine,
over 20-600 bar and states where both models give the same number of phases.
"""
import json
from pathlib import Path

import numpy as np

RESD = Path(__file__).resolve().parent.parent / "results_cache"
GSLOT = {"co2": "2", "ch4": "1"}


def load():
    return {m: json.loads((RESD / f"twophase_{m}.json").read_text()) for m in ("srk", "pr")}


def key(c):
    return (c["gas"], c["salt"], c["m"], c["T"], c["kind"])


def temps(D):
    return sorted({c["T"] for c in D["srk"]["cases"] if c["kind"] == "twophase"})


def jump_index(c):
    """Index of the first point after the vapor-liquid change of the gas-rich
    phase (largest drop of its molar volume between neighbours), or None when
    the largest drop is under a factor 1.5 (no change in the range)."""
    v = [pt["VG"] / max(sum(pt["nG"]), 1e-300) if pt["nphase"] == 2 else np.nan for pt in c["pts"]]
    r = [v[i] / v[i + 1] for i in range(len(v) - 1)]
    i = int(np.nanargmax(r))
    return i + 1 if r[i] > 1.5 else None


def usable(ca, cb, i):
    """Point i is compared only if neither model has an unstable phase there
    and both are on the same side of their vapor-liquid change."""
    a, b = ca["pts"][i], cb["pts"][i]
    if a.get("unstable") or b.get("unstable"):
        return False
    ja, jb = jump_index(ca), jump_index(cb)
    if ja is None or jb is None:
        return ja is None and jb is None
    return i < min(ja, jb) or i >= max(ja, jb)


def stats():
    D = load()
    out = {}
    # verification: exact route (twophase_exact.py --paper) vs flash FD, both models
    ev, ei, ec, ee, es, nfd = [], [], [], [], [], 0
    for d in D.values():
        for c in d["cases"]:
            for pt in c["pts"]:
                if pt.get("unstable"):
                    continue
                ec += [v for k, v in pt["cons"].items() if not k.endswith("_sym")]
                es += [v for k, v in pt["cons"].items() if k.endswith("_sym")]
                if np.isfinite(pt["euler"]):
                    ee.append(abs(pt["euler"]))
                if "fd" not in pt:
                    continue
                nfd += 1
                V, fd = pt["VT"], pt["fd"]
                assert fd["same_phases"]
                ev += [abs(-fd["dVdp"] / V * 10 - pt["cf"]) / abs(pt["cf"]),
                       abs(fd["dVdT"] / V - pt["aT"]) / abs(pt["aT"])]
                ev += [abs(fd["v"][k] - pt["v"][k]) / abs(pt["v"][k])
                       for k in pt["v"] if k != "ions"]
                if np.isfinite(pt["v"]["ions"]):
                    ei.append(abs(fd["v"]["ions"] - pt["v"]["ions"]) / abs(pt["v"]["ions"]))
    out.update(verif=max(ev), verif_ion=max(ei), cons=max(ec), euler=max(ee), nfd=nfd,
               sym=max(es) if es else float("nan"))
    # SRK vs PR
    S = {key(c): c for c in D["srk"]["cases"]}
    P = {key(c): c for c in D["pr"]["cases"]}
    agg = {}
    for k in S:
        g = k[0]
        for i, (a, b) in enumerate(zip(S[k]["pts"], P[k]["pts"])):
            if a["p"] < 20 or a["nphase"] != b["nphase"] or not usable(S[k], P[k], i):
                continue
            tag = (g, k[4], a["nphase"], k[3])
            r = agg.setdefault(tag, dict(cf=[], aT=[], v=[], VT=[], p=[]))
            r["cf"].append((b["cf"] - a["cf"]) / a["cf"])
            r["aT"].append((b["aT"] - a["aT"]) / a["aT"])
            r["v"].append((b["v"][GSLOT[g]] - a["v"][GSLOT[g]]) / a["v"][GSLOT[g]])
            r["VT"].append((b["VT"] - a["VT"]) / a["VT"])
            r["p"].append(a["p"])
    out["agg"] = agg

    def mx(sel, q):
        v = np.concatenate([np.abs(agg[t][q]) for t in agg if sel(t)])
        return 100 * v.max()

    for g in ("co2", "ch4"):
        two = lambda t, g=g: t[0] == g and t[1] == "twophase"        # noqa: E731
        out[f"{g}_cf"] = mx(two, "cf")
        out[f"{g}_aT"] = mx(two, "aT")
        out[f"{g}_v"] = mx(two, "v")
        out[f"{g}_VT"] = mx(two, "VT")
        for T in temps(D):
            out[f"{g}_cf_{T:.0f}"] = mx(lambda t, g=g, T=T: two(t) and t[3] == T, "cf")
            out[f"{g}_aT_{T:.0f}"] = mx(lambda t, g=g, T=T: two(t) and t[3] == T, "aT")
            sel = [t for t in agg if two(t) and t[3] == T]
            best_t = max(((abs(c), p) for tt in sel for c, p in zip(agg[tt]["cf"], agg[tt]["p"])))
            out[f"{g}_cfp_{T:.0f}"] = best_t[1]
    liq = lambda t: t[1] == "boundary" and t[2] == 1                  # noqa: E731
    out["liq_cf"] = mx(liq, "cf")
    out["liq_aT"] = mx(liq, "aT")
    # temperature and pressure of the largest CO2 c_f difference
    t = [t for t in agg if t[0] == "co2" and t[1] == "twophase"]
    best = max(((abs(c), p, tt[3]) for tt in t for c, p in zip(agg[tt]["cf"], agg[tt]["p"])))
    out["co2_cf_p"], out["co2_cf_T"] = best[1], best[2]
    # salinity dependence of the largest CO2 c_f difference at that temperature
    sal = {}
    for k in S:
        if k[0] == "co2" and k[4] == "twophase" and k[3] == best[2]:
            sal[(k[1], k[2])] = 100 * max(abs((b["cf"] - a["cf"]) / a["cf"])
                                          for i, (a, b) in enumerate(zip(S[k]["pts"], P[k]["pts"]))
                                          if a["p"] >= 20 and usable(S[k], P[k], i))
    out["co2_cf_sal_lo"], out["co2_cf_sal_hi"] = min(sal.values()), max(sal.values())
    # pressure of the vapor-liquid change of the CO2-rich phase at the lowest T
    # (1 mol/kg NaCl): midpoint of the last vapor and first liquid grid points
    for m, d in D.items():
        c = [c for c in d["cases"] if c["gas"] == "co2" and c["salt"] == "NaCl" and c["m"] == 1.0
             and c["T"] == temps(D)[0] and c["kind"] == "twophase"][0]
        jj = jump_index(c)
        out[f"vl_p_{m}"] = None if jj is None else 0.5 * (c["pts"][jj - 1]["p"] + c["pts"][jj]["p"])
        out[f"n_unstable_{m}"] = sum(pt.get("unstable", False) for cc in d["cases"] for pt in cc["pts"])
    # jump of c_f and alpha_T at the bubble point (SRK, boundary feeds)
    jc, ja = [], []
    for k, c in S.items():
        if k[4] != "boundary":
            continue
        pts = [pt for pt in c["pts"] if pt["p"] >= 20]
        for a, b in zip(pts[:-1], pts[1:]):
            if a["nphase"] == 2 and b["nphase"] == 1:
                jc.append(a["cf"] / b["cf"])
                ja.append(a["aT"] / b["aT"])
    out["jump_cf_lo"], out["jump_cf_hi"] = min(jc), max(jc)
    out["jump_aT_lo"], out["jump_aT_hi"] = min(ja), max(ja)
    return out


if __name__ == "__main__":
    s = stats()
    s.pop("agg")
    for k, v in s.items():
        print(k, v)
