# Paper IV: scripts, fits and results

J. Moortgat, A. Firoozabadi. Explicit Ion-Hydration Physics in an Ion-Specific Electrolyte
Cubic-Plus-Association Equation of State. *Energy & Fuels*, accepted (2026).

This folder regenerates every figure and table of the paper and its Supporting Information,
except Table S5 (constants held fixed at values from earlier work, shown in the notebook as
published). The model is ms-eCPA+ (SRK) in [`../../ms_ecpa_plus/`](../../ms_ecpa_plus/),
with the parameters of the paper in
[`../../params/published/ms_ecpa_plus/`](../../params/published/ms_ecpa_plus/) (`x56.json`,
`binaries.json`). The per-point predictions are made with the refit driver
`ms_ecpa_plus/refit/refit_iv.py` (`predict --variant final --fixed-ehyd 0`; `--variant msecpa`
for the earlier ms-eCPA model).

| Folder | Contents |
|---|---|
| `scripts/` | the scripts; `run_final.sh` runs all of them |
| `fits/` | the stored fits of the paper: the final two-stage fit (`paperIV_v2_2026_09/chain_V2/`), its leave-one-source-out fits and restarts, the fits of the two other CO2-water association schemes (`chain_S13/`, `chain/` = V6), their binary files (`bin_v2_*_pubkij.json`), and the stage-1 fits of the configurations of Table S10 (`paperIV_refit_2026_09/`) |
| `results_cache/` | the model results behind the figures and tables |
| `data/` | the measured osmotic coefficients of Na2SO4 at 298 K of Schlaikjer et al. (2018), digitized from their Figure 3 (Figure 2) |

The experimental data are GasBrineBench v1.1.1
([doi:10.5281/zenodo.22898153](https://doi.org/10.5281/zenodo.22898153)). `scripts/paths.py`
uses this version for every script: `ECPA_GBB` if it is set, else the cache of `ms_ecpa.gbb`
(`~/.cache/ecpa/GasBrineBench`), which it fetches or checks out at v1.1.1 on first use.
`scripts/interlab.py` holds the two functions of the inter-laboratory analysis taken from the
gas-brine EoS benchmark ([doi:10.5281/zenodo.25162179](https://doi.org/10.5281/zenodo.25162179)).

## Running

Build the compiled library once, from `multisalt/`:

```bash
bash ms_ecpa_plus/fortran/build.sh
```

Then, from `scripts/`, `bash run_final.sh` recomputes every model result (about 8 minutes on
a laptop, most of it for the critical curve of Figure 7) and writes the figures to
`../figures/` and the tables and `numbers.json` to `../tables/`. `bash run_final.sh tables figs`
draws them from `results_cache/` only and does not need the compiled library.

## What is recomputed and what is stored

Every model result is recomputed from the published parameters. The fits are not: they were
made with `refit_iv.py` and are stored in `fits/` (string entries with local paths of the
original runs removed). `tests/` checks that the published parameters are those of the final
fit, and that the tables regenerate from the stored results.

## Differences from the paper

The paper was computed with rounded physical constants (R = 8.314 J mol<sup>-1</sup> K<sup>-1</sup>);
the code in this repository uses the exact SI values. The parameters are the same. Most
deviations in the tables change by 0.01 to 0.09 percentage points; no data point changes
between a two-phase and a one-phase result. `../../params/published/PAPER_IV_CHECK.md` lists
every property. The changes in the tables are:

| Table | Published | Recomputed |
|---|---|---|
| 2, CO2 in mixed brines (ms-eCPA / ms-eCPA+) | 6.71 / 6.87 % | 6.72 / 6.89 % |
| 2, CO2 single-salt test set | 10.01 / 10.89 % | 9.94 / 10.83 % |
| 2, CH4 single-salt test set | 18.01 / 16.31 % | 18.10 / 16.37 % |
| 2, y<sub>H2O</sub> over CO2-brine (ms-eCPA) | 25.03 % | 25.02 % |
| 2, N2 / H2 / C3H8 transfer (ms-eCPA+) | 3.70 / 8.73 / 10.63 % | 3.75 / 8.71 / 10.65 % |
| 2, N2 / H2 / C3H8 transfer (ms-eCPA) | 3.66 / 9.11 / 16.17 % | 3.64 / 9.09 / 16.08 % |
| S7, per salt | | 0.01 to 0.04 points (e.g. NaCl 0.52 / 1.27 to 0.50 / 1.26 %) |
| S9, y<sub>H2O</sub> over CO2-brine by source | | at most 0.01 points |
| S12, CO2 and CH4 solubility by salt | | 0.01 to 0.07 points (all CO2: 6.03 to 6.04 %; all CH4: 6.28 to 6.29 %) |
| S13, salt-free binaries | | at most 0.01 points |

In Table S12 the CaCl2 entry of CH4 changes from 4.72 / 4.73 % to 4.75 / 4.75 %. The other
tables (1, S1-S4, S6, S8, S10, S11) are unchanged. In the figures, the only visible change
is in the CH4 entries for MgCl2 and MgSO4 of Figure 3.

The CO2 dissolution enthalpy (Table 2, Figure 8) uses the corrected composition of the
revised paper (true mole fractions including the ions); the code gives 0.56 and 0.82 kJ/mol,
as published.
