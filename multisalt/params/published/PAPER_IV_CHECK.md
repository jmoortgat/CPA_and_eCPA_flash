# ms-eCPA+ (SRK): this code against the paper

Check of 2026-11-25. The published parameters in `ms_ecpa_plus/` (`x56.json`, `binaries.json`) are
identical to the parameter set of the paper. Every data point of the paper (GasBrineBench v1.1.1,
6,236 points) was evaluated with this code and compared with the values behind the paper's tables.

Differences come from the physical constants: the paper used rounded values (R = 8.314 J/(mol K)),
this code uses the exact SI values. Git tag `v-rounded-constants-last` reproduces the paper exactly.
No data point changes between solved and not solved. The dissolution enthalpy also contains the
corrected composition (true mole fractions with the ions), as in the revised paper; its values agree
with those of the revised paper within 0.004 kJ/mol.

Average absolute deviation in % (dissolution enthalpy: mean absolute deviation in kJ/mol;
its "paper" column is the original submission, before the correction).

| Property (block) | Points | Solved | ms-eCPA+ paper | this code | ms-eCPA paper | this code | Largest change of one prediction |
|---|---|---|---|---|---|---|---|
| phi298 | 75 | 75 / 75 | 2.04 | 2.05 | 1.97 | 1.97 | 0.31 % |
| phi373 | 26 | 26 / 26 | 2.66 | 2.68 | 10.18 | 10.17 | 0.13 % |
| rho | 905 | 905 / 905 | 0.81 | 0.81 | 1.21 | 1.21 | 0.02 % |
| psat | 21 | 21 / 21 | 0.18 | 0.18 | 1.46 | 1.47 | 0.04 % |
| eps | 13 | 13 / 13 | 19.19 | 19.20 | 15.87 | 15.87 | 0.01 % |
| co2_solubility | 1833 | 1833 / 1833 | 6.03 | 6.04 | 6.36 | 6.36 | 0.46 % |
| ch4_solubility | 469 | 469 / 469 | 6.28 | 6.29 | 7.27 | 7.27 | 0.25 % |
| co2_binary | 559 | 555 / 514 | 8.43 | 8.43 | 9.01 | 9.01 | 0.04 % |
| ch4_binary | 833 | 833 / 833 | 7.73 | 7.73 | 7.68 | 7.68 | 0.12 % |
| co2_yh2o | 443 | 439 / 403 | 15.12 | 15.12 | 23.41 | 23.41 | 0.01 % |
| ch4_yh2o | 205 | 205 / 205 | 17.78 | 17.78 | 17.86 | 17.86 | 0.01 % |
| dh_sol | 22 | 22 / 22 | 0.79 | 0.82 | 0.58 | 0.56 | 0.44 kJ/mol |
| tr_n2 | 33 | 33 / 33 | 3.70 | 3.75 | 3.66 | 3.64 | 0.16 % |
| tr_h2 | 71 | 71 / 71 | 8.73 | 8.71 | 9.11 | 9.09 | 0.13 % |
| tr_c3h8 | 108 | 108 / 108 | 10.63 | 10.65 | 16.17 | 16.08 | 0.23 % |
| val_co2_mixed | 314 | 314 / 314 | 6.87 | 6.89 | 6.71 | 6.72 | 0.20 % |
| val_co2_single | 98 | 98 / 98 | 10.89 | 10.83 | 10.01 | 9.94 | 0.14 % |
| val_ch4_single | 112 | 112 / 112 | 16.31 | 16.37 | 18.01 | 18.10 | 0.36 % |
| val_co2_yh2o | 96 | 96 / 96 | 24.72 | 24.72 | 25.03 | 25.02 | 0.02 % |

Solved: number of points with a two-phase solution, ms-eCPA+ / ms-eCPA.
Regenerate: `ms_ecpa_plus/refit/refit_iv.py predict --variant final --fixed-ehyd 0` with the published files
(and `--variant msecpa --x msecpa`), blocks as listed, `ECPA_GBB` pointing to GasBrineBench v1.1.1.
