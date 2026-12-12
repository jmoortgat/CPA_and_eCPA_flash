# Published parameter sets

One folder per model. Every program that evaluates or refits a model reads its published
parameters from here. The benchmark adapters check the md5.

| Model | File | md5 |
|---|---|---|
| ms-eCPA+ (SRK) | `ms_ecpa_plus/x56.json` (56 brine parameters) | 4155cd18d3b84ee6993bcc4c502a8270 |
| | `ms_ecpa_plus/binaries.json` (CO2-water and CH4-water kij(T), CO2 cross-association) | 950f3304c968307dbfaece681c32c391 |
| ms-eCPA+(PR) | `ms_ecpa_plus_pr/x56.json` | 5844b5a0bf812233f71565e2d88ce47c |
| | `ms_ecpa_plus_pr/binaries.json` | 01b58814956852c5071bd1c0547c4ad7 |
| | `ms_ecpa_plus_pr/transfer_kij.json` (N2, H2, C2H6, C3H8 water kij(T), PR) | 25320d17ba5b538c4f799c46eb151c53 |
| ms-eCPA+ (SRK) Born(T) | `ms_ecpa_plus/transfer_kij.json` (N2, H2, C2H6, C3H8 water kij(T), SRK; refitted on GasBrineBench v1.2, best of four starts per gas) | 57af4a7d9cc7db13dce240ea717c134d |
| ms-eCPA+ Born(T) | `ms_ecpa_plus/born_laws.json` (Ca2+, Mg2+ Born radius and Peneloux laws; `ms_ecpa_plus/born.py`) | 0d86a7a0f1a3be47a29ee02dd1b7b71d |
| ms-eCPA+(PR) Born(T) | `ms_ecpa_plus_pr/born_laws.json` | 63b4529e4c46a0201dd43dbc7ccedc5a |
| ms-eCPA+ Born(T), final | `ms_ecpa_plus/final.json` (every fitted parameter of the final all-data refit) | e8f71de28d4e09caa1b663d3f1ad045d |
| ms-eCPA+(PR) Born(T), final | `ms_ecpa_plus_pr/final.json` | e09784aa9b937294387453bd40b677b1 |

ms-eCPA (Papers II/III) parameters are the kernel defaults in `ms_ecpa/parameters.py`
(compiled engine: `fortran/params/paperII_III.par`); the ms-eCPA+ (SRK) transfer gases use
the published Papers II/III transfer constants; the PR water set is
`ms_ecpa_plus/pr/params/pr_water_epsSRK.json`.

The `x` values are byte-for-byte the values of the fits that produced them (2026-10-02);
the files hold only names and values.

The Born(T) laws are applied by `ms_ecpa_plus.born.apply` after the published parameters are
bound; with them, ms-eCPA+ and ms-eCPA+(PR) are the versions used from Paper V on. The
values in `born_laws.json` are the joint-fit starting values of the final all-data refit.

`final.json` holds the parameters of that final refit (GasBrineBench v1.2), the set behind
the PR paper (Ind. Eng. Chem. Res. 65(48) 25497-25513) and the gas-brine EoS benchmark
(Fuel, doi 10.1016/j.fuel.2026.142685): the 56 brine parameters, the water-gas parameters,
the transfer-gas parameters (kij(T) and the ion-energy factors) and the Born(T) laws, copied
from the refit's checkpoint by `make_final.py` (the checkpoint's md5 is recorded in the file).
Load them with `ms_ecpa_plus.model.load("ms-eCPA+ Born(T)")` or
`load("ms-eCPA+(PR) Born(T)")`; `ms_ecpa_plus/final.py` binds them as the refit did.

`ms_ecpa_plus_pr/transfer_kij.json` was refitted on 2026-10-04 to the reliable salt-free data
of GasBrineBench v1.2 (a2ed9a7), one gas at a time, everything else fixed
(bench/fit_transfer_kij.py of the benchmark repository, github.com/jmoortgat/gas-brine-eos-benchmark). The v1.1.1 values had almost no salt-free
N2 data behind them (N2 salt-free solubility 115 % -> 3.5 %).

`ms_ecpa_plus/transfer_kij.json` (SRK, new) was fitted the same way; the Papers II/III transfer kij stay the
ms-eCPA (Papers II/III) values in `ms_ecpa/transfer.py`.
