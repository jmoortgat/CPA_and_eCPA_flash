# Reproduction of the papers

One folder per paper, named after the model it is about. Each holds the scripts that
regenerate the figures and tables of the paper, the stored inputs they need, and a README
with the full reference.

| Folder | Paper |
|---|---|
| `ms_ecpa_plus_pr_srk/` | J. Moortgat, A. Firoozabadi. Peng-Robinson versus Soave-Redlich-Kwong in a Multi-Salt Electrolyte Cubic-Plus-Association Equation of State. *Ind. Eng. Chem. Res.* **2026**, 65 (48), 25497-25513. [doi:10.1021/acs.iecr.6c05263](https://doi.org/10.1021/acs.iecr.6c05263) |

The figures and tables of Papers II and III (ms-eCPA) are regenerated from `multisalt/`
itself (`make figures`, `make tables`; see `multisalt/README.md`), and those of Paper I from
`code/`.
