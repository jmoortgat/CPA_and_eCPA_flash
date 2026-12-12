# Using the ms-eCPA models as a compiled library

The three published models are available as compiled libraries with a C interface. They can be
called from C, C++ or Fortran (a reservoir simulator, for example) with no Python at run time.

| Model | Library | Parameter file (`params/published/`) | Extra call |
|---|---|---|---|
| ms-eCPA (Papers II/III) | `libecpa` | `ms_ecpa/ms_ecpa.par` | none |
| ms-eCPA+ (SRK, Paper IV) | `libecpa_plus` | `ms_ecpa_plus/ms_ecpa_plus.par` | `ecpa_plus_install()` before loading |
| ms-eCPA+(PR) | `libecpa_plus_pr` | `ms_ecpa_plus_pr/ms_ecpa_plus_pr.par` | `ecpa_plus_install()` before loading |

The interface is declared in `include/ecpa.h` (C) and `include/ecpa_c.f90` (Fortran module).
Each function is documented in `ecpa.h`.

## Build

Requirements: gfortran (GCC 12 or later) or Intel ifx, and make.

```bash
make -C fortran                               # libecpa (ms-eCPA)
bash ms_ecpa_plus/fortran/build.sh            # libecpa_plus (ms-eCPA+, SRK)
PLUS=1 bash ms_ecpa_plus/pr/fortran/build.sh  # libecpa_plus_pr (ms-eCPA+, PR)
make -C fortran static                        # libecpa.a as well
make -C fortran install PREFIX=/opt/ecpa      # lib/, include/ecpa.h, share/ecpa/*.par
```

Never add fast-math flags. The solvers rely on IEEE NaN/Inf behaviour. The default gfortran
flags include `-ffp-contract=off`, which makes builds bit-identical across code changes and
build targets.

## Link

```bash
# C, against ms-eCPA
cc -Ifortran/include my_code.c -Lfortran/build -lecpa -Wl,-rpath,$PWD/fortran/build
# C, against ms-eCPA+ (define ECPA_PLUS if you call ecpa_plus_install under #ifdef, as the example does)
cc -DECPA_PLUS -Ifortran/include my_code.c -Lms_ecpa_plus/fortran/build -lecpa_plus \
   -Wl,-rpath,$PWD/ms_ecpa_plus/fortran/build
# Fortran
gfortran -cpp fortran/include/ecpa_c.f90 my_code.f90 -Lfortran/build -lecpa -Wl,-rpath,$PWD/fortran/build
```

From C++, include `ecpa.h`, which has `extern "C"` guards. `make -C fortran examples` builds
`examples/co2_brine.c`. It computes the CO2 solubility, the gas-phase water content and the
brine density at 323.15 K, 100 bar and 1 mol/kg NaCl, and reproduces the Python models to the
last printed digit for all three models. `examples/co2_brine.f90` is the same program in
Fortran.

## Conventions

* **Units.** T in K. Pressure in bar or Pa, as the argument name says (`Pbar`, `P_Pa`).
  Molalities in mol per kg of water.
* **Components.** Every 3-vector (`z`, `x_aq`, `y_gas`, `K`, `lnphi`) is ordered H2O, then
  the CH4 slot, then CO2. CO2 and CH4 can be present together.
* **Ions.** Every 6-vector `mi` is ordered Na+, Cl-, K+, Ca2+, Mg2+, SO4--. The brine must be
  electroneutral.
* **Returns.** Every function returns 0 on success. Any other value is an error code, listed
  per function in `ecpa.h`. Nothing is printed, and nothing aborts.
* **Threads.** A context (`ecpa_create`) holds parameters only and keeps no solution state.
  Use one context per thread; calls on different contexts are independent.
  `ecpa_plus_install()` sets process-wide hooks, so call it once, before starting threads.

## The solution route the published numbers use

A solubility measurement fixes T, P and the brine, but not the gas-to-brine ratio. The
published route therefore:

1. calls `ecpa_stability_flash` with the gas mole fraction of the feed taken in turn from
   (0.05, 0.10, 0.02, 0.20, 0.30);
2. accepts the first converged two-phase split whose salt-free aqueous gas fraction is not
   simply the feed fraction (that would be a feed copy, not a split);
3. reports the molality x_gas / (x_H2O · Mw), using the model's own `Mw` (`ecpa_get_param`).

`examples/co2_brine.c` implements exactly this.

## In a simulator

For a cell whose state changes little between time steps, pass the previous converged state
as `warm_in`, using the `warm_out` of the last call (`ecpa_warm_t`). This seeds the K-values
and both inner Newton solves. A warm state is returned as valid only for a genuine two-phase
split, so a single-phase or trivial result never seeds the next call. `ecpa_rho_brine`
accepts a seed in the same way (`v_init` / `v_out`).

## Transfer gases (N2, H2, C2H6, C3H8)

The libraries carry three gas slots: H2O, CH4 and CO2. Another gas is evaluated by
re-binding the CH4 slot to it (Papers II/III). `ecpa_transfer_solve` does this in one call:

1. **Bind.** It sets the gas's critical constants and b, a0 and m, using the SRK rule, or
   the PR rule when `cubic = 1`. It sets the gas's water kij(T). It transfers the ion
   energies from the context's current CH4–ion energies, using the published Setschenow
   factors; H2 instead uses the Coelho U(T) energies.
2. **Solve.** It runs the published solves: the feed ladder with the feed-independence
   probe, and the near-dew rescue for H2.
3. **Restore.** It puts the CH4 slot back as it was.

```c
double m, y;
int rc = ecpa_transfer_solve(h, 1 /* N2 */, 323.15, 100.0, mi, 0 /* SRK */, NULL, -1, -1, &m, &y);
```

For ms-eCPA+(PR), pass `cubic = 1` and the model's own transfer kij, from
`params/published/ms_ecpa_plus_pr/transfer_kij.json`. To keep a gas bound while calling
other functions, use `ecpa_transfer_bind` and `ecpa_transfer_restore`.

The constants come from `ms_ecpa/transfer.py`, which is the one definition every model uses.
`fortran/tools/gen_transfer.py` generates them into `src/ecpa_transfer_data.f90`.
`fortran/tools/test_transfer_lib.py` checks that the compiled functions equal the Python
ones bit for bit, on the same engine, for every gas over a grid of states, for SRK and PR.

## Parameter files

The format is plain text, one parameter per line: `name = value [value ...]`, with `#`
comments. Ion arrays hold 6 values in the order above, and `Uref_ii` holds 36 values,
row-major. The reader is strict: an unknown name or a wrong number of values fails with the
offending line number.

The three files in `params/published/` are generated by `params/published/make_par.py`. That
script binds each model exactly as every fit and score binds it, then reads the parameters
back from the compiled engine. A fresh engine loaded from each file is bit-identical to the
engine the fits use (96 of 96 probe results per model: flashes, densities, vapour pressures).

## Version and constants

The libraries use exact SI constants: R = 8.31446261815324, and N_A, k_B and e as defined in
2019. Papers I–IV were computed with rounded constants, and git tag
`v-rounded-constants-last` reproduces those numbers exactly. With the exact constants, every
model's average deviation from the data moves by at most 0.05 percentage points.
