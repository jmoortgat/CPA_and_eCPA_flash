#!/usr/bin/env python3
"""Model values at every data point of Paper IV (GasBrineBench v1.1.1), with the released code.

Each set is evaluated with ``ms_ecpa_plus/refit/refit_iv.py predict`` (Fortran backend) and
written to ``results_cache/predictions_<name>.csv``:

  final           ms-eCPA+: the published parameters (params/published/ms_ecpa_plus/)
  msecpa          ms-eCPA (all hydration terms off, the Papers II/III parameters)
  stage2          ms-eCPA+ after the CO2 brine step, before the joint CH4 step
  stage1          ms-eCPA+ after the gas-free fit (colligative properties only)
  dh_S13, dh_V6   CO2 dissolution enthalpy of two other CO2-water association schemes
  loso_ch4_frozen CH4 solubility of the leave-one-source-out fold that keeps the Mg2+ and
                  SO4^2- gas-ion coefficients of the full fit

The values differ slightly from those behind the published tables, which used rounded
physical constants (multisalt/params/published/PAPER_IV_CHECK.md).

usage: make_predictions.py [name ...]     (default: every set)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import paths

BLOCKS = ("phi298,phi373,rho,psat,eps,co2_solubility,ch4_solubility,co2_binary,ch4_binary,"
          "co2_yh2o,ch4_yh2o,dh_sol,tr_n2,tr_h2,tr_c3h8,val_co2_mixed,val_co2_single,"
          "val_ch4_single,val_co2_yh2o")
V2R, RES = paths.V2R, paths.RES
PLUS = ["--variant", "final", "--fixed-ehyd", "0"]
SETS = {
    "final": PLUS + ["--x", paths.FINAL_X, "--bin", paths.FINAL_BIN, "--blocks", BLOCKS,
                     "--with-validation"],
    "msecpa": ["--variant", "msecpa", "--x", "msecpa", "--blocks", BLOCKS, "--with-validation"],
    "stage2": PLUS + ["--x", V2R / "chain_V2/allst_a/stage2/stage2_full.json",
                      "--bin", V2R / "bin_v2_V2_pubkij.json",
                      "--blocks", "phi298,phi373,rho,psat,co2_solubility,ch4_solubility"],
    "stage1": PLUS + ["--x", RES / "round5_Ehyd0/allst_a/stage1/stage1_allst_a_start.json",
                      "--bin", V2R / "bin_v2_V2_pubkij.json",
                      "--blocks", "phi298,phi373,rho,psat,eps"],
    "dh_S13": PLUS + ["--x", V2R / "chain_S13/allst_a/joint/stage2/stage2_full.json",
                      "--bin", V2R / "bin_v2_S13_pubkij.json", "--blocks", "dh_sol",
                      "--with-validation"],
    "dh_V6": PLUS + ["--x", V2R / "chain/allst_a/joint/stage2/stage2_full.json",
                     "--bin", V2R / "bin_v2_V6_pubkij.json", "--blocks", "dh_sol",
                     "--with-validation"],
    "loso_ch4_frozen": PLUS + [
        "--x", V2R / "chain_V2/allst_a/joint/stage2/loso_freeze/stage2_loso_ch4_03_frz.json",
        "--bin", V2R / "bin_v2_V2_pubkij.json", "--blocks", "ch4_solubility"],
}


def relpaths(args):
    """The arguments as written into the CSV header: paths relative to multisalt/."""
    out = []
    for a in args:
        p = Path(str(a))
        out.append(str(p.resolve().relative_to(paths.MULTISALT)) if p.is_absolute() else str(a))
    return out


def run(name):
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    out = paths.CACHE / f"predictions_{name}.csv"
    args = [str(a) for a in SETS[name]]
    cmd = [sys.executable, str(paths.REFIT / "refit_iv.py"), "predict", *args, "--out", str(out)]
    subprocess.run(cmd, check=True, env=os.environ.copy())
    # replace the first line (absolute paths) by the arguments relative to multisalt/
    lines = out.read_text().splitlines(keepends=True)
    if lines and lines[0].startswith("#"):
        lines[0] = "# refit_iv.py predict " + " ".join(relpaths(SETS[name])) + "\n"
    out.write_text("".join(lines))
    print("wrote", out.relative_to(paths.PAPER))


def main():
    for name in (sys.argv[1:] or SETS):
        run(name)


if __name__ == "__main__":
    main()
