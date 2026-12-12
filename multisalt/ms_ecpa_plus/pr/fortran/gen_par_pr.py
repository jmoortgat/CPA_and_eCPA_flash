"""Write the PR parameter file for libecpa_pr from the Python PR fork.

Reuses ms-eCPA fortran/tools/gen_params.py (collect/write_par) with its
parameter module pointed at ms_ecpa_pr.parameters, so the .par holds the
exact float64 values of the live PR Python state (water from PR_WATER,
binary from PR_BINARY if set).

    python -m ms_ecpa_plus.pr.fortran.gen_par_pr [out.par]
"""
import importlib.util
import sys
from pathlib import Path

from ms_ecpa_plus import pr


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    pkg = pr.load()
    import ms_ecpa
    tool = Path(ms_ecpa.__file__).resolve().parents[1] / "fortran" / "tools" / "gen_params.py"
    spec = importlib.util.spec_from_file_location("_gen_params_pr", tool)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    g.P = pkg.parameters
    out = Path(argv[0]) if argv else Path(__file__).resolve().parent / "params" / "pr.par"
    P = pkg.parameters
    g.write_par(g.collect(), out, [
        "ms-eCPA-PR parameters (Peng-Robinson cubic; libecpa_pr only)",
        f"water: {Path(str(P.WATER_SOURCE)).name}",
        f"binary: {P.BINARY_SOURCE}",
    ])


if __name__ == "__main__":
    main()
