# The PR paper: scripts, fits and results

J. Moortgat, A. Firoozabadi. Peng-Robinson versus Soave-Redlich-Kwong in a Multi-Salt
Electrolyte Cubic-Plus-Association Equation of State. *Ind. Eng. Chem. Res.* **2026**, 65 (48),
25497-25513. [doi:10.1021/acs.iecr.6c05263](https://doi.org/10.1021/acs.iecr.6c05263)

This folder regenerates every figure and table of the paper and its Supporting Information.
The two models are `ms_ecpa_plus.model.load("ms-eCPA+ Born(T)")` (SRK) and
`load("ms-eCPA+(PR) Born(T)")` (PR), with the parameters in
`../params/published/ms_ecpa_plus[_pr]/final.json`.

| Folder | Contents |
|---|---|
| `scripts/` | the scripts; `run_final.sh` runs all of them |
| `fits/` | the all-data fits of the two models and of the five control fits, each with its ten fold fits (`<label>.json`), the model value at every data point for the all-data fit and for the points held out by each of the ten fold fits (`<label>_predictions.parquet`), and the laboratory folds (`source_groups.csv`, `cv_folds_k10.csv`) |
| `results_cache/` | the model results behind the figures and tables |
| `data/` | reference values for the infinite-dilution properties (`HWM96_V.csv`, `HW97_Cp.csv`) |

The experimental data are GasBrineBench v1.2.0. `scripts/gbb12.py` fetches that version on
first use into `~/.cache/ecpa/GasBrineBench-v1.2.0` and checks it against the files the fits
used; `ECPA_GBB_V12` can point to an existing copy instead.

## Running

Build the two compiled libraries once, from `multisalt/`:

```bash
bash ms_ecpa_plus/fortran/build.sh
```

```bash
PLUS=1 bash ms_ecpa_plus/pr/fortran/build.sh
```

Then, from `scripts/`, `bash run_final.sh` recomputes every result (about 25 minutes
on a laptop) and writes the figures to `../figures/` and the tables and number macros to
`../tables/`. `bash run_final.sh tables figs` redraws them from `results_cache/` only.

## What is recomputed and what is stored

Every model result is recomputed from the final parameters. The fits themselves are not: they
were made with the refit driver of the gas-brine EoS benchmark (same data, objective and ten
laboratory folds for every model) and are stored in `fits/`, as written by
`fits/export_fits.py`. The summary of the fits repeated with solver restarts
(`results_cache/cv2_compare_{srk,pr}.json`, two numbers of the revision) is stored as well,
and so is the local identifiability analysis of the k_ij(T) laws
(`results_cache/identifiability_{srk,pr}.json`, the standard-error bands of the SI k_ij
figure), which needs the Jacobian of the fit objective from the benchmark's refit driver.
The GasBrineBench counts quoted in the paper (`tables/gbb_v12.tex`) are counted from the
dataset by `gbb_counts.py`.

The cross-validation scores use the ten fold fits of the final run. The SI tables of the fold
spread of the parameters and of the Born radii read the fold fits of the control run, which
are the same except for fold 2 of ms-eCPA+(PR), fitted a second time there. That fit is
stored as `fold2_rerun` in `fits/pr.json`, and `fits.fold_records(label, as_published=True)`
returns the set the SI used. With the fold-2 fit of the final run instead, the Born-radius
table is unchanged, the PR fold standard deviations of the Born radii change by 1-7 %, and the
largest fold standard deviation of a PR parameter changes from 0.060 % to 0.063 % of its
bracket.

The published SI figure of k_ij(T) drew the SRK curves from an earlier SRK fit whose six k_ij
coefficients differ from those of the final fit by at most 2e-4; `kij_compare.py` draws both
models from the final fits.

The table-of-contents graphic (`toc`) of the published article was drawn before the
apparent molar enthalpy and heat capacity of brines were removed from the paper, and still
shows those entries in its caloric row; `make_figs.py` draws it from the properties the paper
compares. All other figures redraw as published, apart from small layout shifts in
`cf_reference` and `fig_kij_se`.

Two measurements appear twice in GasBrineBench with the same identifier (PORTIER_2005,
310.15 K; KIM(2003), 298.15 K). The submitted paper paired the held-out predictions of the
two models by identifier and so counted them twice more (3080 and 990 held-out CO2 and CH4
points); the page proofs corrected Table 1 to 3078 and 988. `make_compare.py` and
`r28_counts.py` pair by data row and give 3078 and 988; the published SI table of counts still
prints 3080 and 990. Means, intervals and AADs are the same after rounding. The all-data rows
keep the pairing by identifier, as in the published tables (2-3 extra points in the CO2-brine,
mixed-brine and CH4-water rows).
