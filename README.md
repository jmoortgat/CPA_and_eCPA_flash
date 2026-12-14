# CPA and eCPA flash

### Phase equilibria of gases in water and brines with electrolyte Cubic-Plus-Association equations of state

[![Documentation website](https://img.shields.io/badge/documentation-website-0A7D5C.svg?style=flat-square)](https://jmoortgat.github.io/CPA_and_eCPA_flash/)
[![PyPI](https://img.shields.io/pypi/v/ecpa-flash.svg?style=flat-square&color=3775A9&logo=pypi&logoColor=white&label=PyPI%20ecpa-flash)](https://pypi.org/project/ecpa-flash/)
[![License: MIT](https://img.shields.io/badge/License-MIT-BA0C2F.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![tests](https://github.com/jmoortgat/CPA_and_eCPA_flash/actions/workflows/tests.yml/badge.svg)](https://github.com/jmoortgat/CPA_and_eCPA_flash/actions/workflows/tests.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22212018-1682D4.svg?style=flat-square)](https://doi.org/10.5281/zenodo.22212018)

This repository holds the code, data and executable papers of a series of
articles by J. Moortgat, A. Firoozabadi and F. M. Coelho on phase equilibria
of CO₂, CH₄, N₂, H₂, C₂H₆, C₃H₈ and their mixtures in water and brines.
The last article in the table, a benchmark of eight models, has its own
repository; its buttons open that repository.

| Article | Model and code | Executable paper |
|---|---|---|
| Fast and Robust Phase Equilibrium Computations for CO₂ + H₂O + NaCl Mixtures Using the Electrolyte Cubic-Plus-Association Equation of State. *Ind. Eng. Chem. Res.* **2026**, 65, 20081–20103. [doi:10.1021/acs.iecr.6c02626](https://doi.org/10.1021/acs.iecr.6c02626) | eCPA for CO₂ + H₂O + NaCl: [`code/`](code/README.md) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ecpa_flash_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ecpa_flash_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| Phase Equilibria of CO₂ and CH₄ in Multisalt Brines: Parametrization and Validation of an Ion-Specific Electrolyte Cubic-Plus-Association Equation of State. *Energy Fuels* **2026**, 40, 23472–23484. [doi:10.1021/acs.energyfuels.6c04568](https://doi.org/10.1021/acs.energyfuels.6c04568) | ms-eCPA: [`multisalt/`](multisalt/README.md) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_parametrization_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_parametrization_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| Phase Equilibria of CO₂, CH₄, N₂, H₂, C₂H₆, C₃H₈, and Mixtures in Multisalt Brines: Robust Stability and Flash Computations with an Ion-Specific Electrolyte Cubic-Plus-Association Equation of State. *Energy Fuels* **2026**, 40, 24867–24882. [doi:10.1021/acs.energyfuels.6c04569](https://doi.org/10.1021/acs.energyfuels.6c04569) | ms-eCPA: [`multisalt/`](multisalt/README.md) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_flash_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_flash_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| Explicit Ion-Hydration Physics in an Ion-Specific Electrolyte Cubic-Plus-Association Equation of State. *Energy Fuels*, accepted (2026) | ms-eCPA+: [`multisalt/papers/ms_ecpa_plus_hydration/`](multisalt/papers/ms_ecpa_plus_hydration/README.md) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_plus_hydration_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_hydration_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_hydration_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_plus_hydration_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_hydration_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| Peng–Robinson versus Soave–Redlich–Kwong in a Multi-Salt Electrolyte Cubic-Plus-Association Equation of State. *Ind. Eng. Chem. Res.* **2026**, 65, 25497–25513. [doi:10.1021/acs.iecr.6c05263](https://doi.org/10.1021/acs.iecr.6c05263) | ms-eCPA+ with SRK and with PR: [`multisalt/papers/ms_ecpa_plus_pr_srk/`](multisalt/papers/ms_ecpa_plus_pr_srk/README.md) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_plus_pr_srk_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_pr_srk_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_pr_srk_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_plus_pr_srk_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_pr_srk_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| A comprehensive benchmark of eight thermodynamic models for gas–brine phase equilibria. *Fuel* **2027**, 433, 142685. [doi:10.1016/j.fuel.2026.142685](https://doi.org/10.1016/j.fuel.2026.142685) | eight models, among them ms-eCPA, ms-eCPA+ and ms-eCPA+(PR): repository [gas-brine-eos-benchmark](https://github.com/jmoortgat/gas-brine-eos-benchmark) ([doi:10.5281/zenodo.25162179](https://doi.org/10.5281/zenodo.25162179)) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/gas-brine-eos-benchmark/notebooks/paperV_eight_model_benchmark.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/gas-brine-eos-benchmark/main?labpath=notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/gas-brine-eos-benchmark&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |

In the documentation, the six articles are called Paper I, Paper II, Paper III,
Paper IV, the PR paper and Paper V, in the order of the table. Paper IV introduces
ms-eCPA+; the PR paper extends it and compares two cubic terms; Paper V compares
ms-eCPA, ms-eCPA+ and ms-eCPA+(PR) with five other models on the same data. Its
repository installs the ms-eCPA models from this one, at a fixed commit.

- [`docs/papers.md`](docs/papers.md): each paper, its code, how to
  reproduce its figures and tables, and which published values the released
  code does not reproduce.
- [`docs/models.md`](docs/models.md): the models compared, and which one
  to use.
- [API reference](https://jmoortgat.github.io/CPA_and_eCPA_flash/api/) on the documentation website: the public functions of both packages, generated from their docstrings.

---

## The models

**eCPA of Paper I** ([`code/`](code/README.md), package `ecpa`, on PyPI as
`ecpa-flash`). CO₂ + H₂O + NaCl with the eCPA parameters of Coelho, Franco
and Firoozabadi (2025), at 273–698 K, 1–1500 bar and 0–6 mol/kg NaCl; a
salt-free CPA for CO₂ + H₂O; stability test and two-phase flash with warm
starts from a precomputed solution table; a prototype reservoir simulator.

**ms-eCPA of Papers II and III** ([`multisalt/`](multisalt/README.md),
package `ms_ecpa`). The ion-specific eCPA for CO₂, CH₄, N₂, H₂, C₂H₆, C₃H₈
and CH₄–CO₂ mixtures in brines of Na⁺, K⁺, Ca²⁺, Mg²⁺, Cl⁻ and SO₄²⁻;
stability test and two- and three-phase flash; an optional Fortran library
with the same results; the scripts behind every figure and table of both
papers. The experimental data come from
[GasBrineBench](https://github.com/jmoortgat/GasBrineBench) v1.1.1
([doi:10.5281/zenodo.22898153](https://doi.org/10.5281/zenodo.22898153)).

**ms-eCPA+ of Paper IV** ([`multisalt/ms_ecpa_plus/`](multisalt/ms_ecpa_plus/),
package `ms_ecpa_plus`). ms-eCPA with explicit ion hydration: a hydration
depression of the static permittivity and a Wertheim ion–solvent
association term, both evaluated at the density-consistent volume, and a
CO₂–water cross association with one electron-acceptor site on CO₂. The
parameters are refitted with these terms (`ms_ecpa_plus.model.load("ms-eCPA+")`,
parameters in `multisalt/params/published/ms_ecpa_plus/`). The experimental
data come from GasBrineBench v1.1.1.

**ms-eCPA+ and ms-eCPA+(PR) of the PR paper** (same package). ms-eCPA+ with,
for Ca²⁺ and Mg²⁺, a temperature-dependent Born radius and volume shift, in
two versions: ms-eCPA+ with the Soave–Redlich–Kwong cubic term, as in
ms-eCPA, and ms-eCPA+(PR) with the Peng–Robinson cubic term. Both are fitted
with the same objective to the same data and cover the same gases and ions
as ms-eCPA. The experimental data come from GasBrineBench v1.2.0
([doi:10.5281/zenodo.23243932](https://doi.org/10.5281/zenodo.23243932)).

---

## Installation

Python 3.11 or later. The Paper I solvers are on PyPI:

```bash
pip install ecpa-flash
```

For ms-eCPA, the notebooks, the data and the figure scripts, clone the
repository:

```bash
git clone https://github.com/jmoortgat/CPA_and_eCPA_flash.git
cd CPA_and_eCPA_flash
pip install -e ".[test]"        # the ecpa package (Paper I) and pytest
pip install CoolProp            # used by ms-eCPA
```

`code/environment.yml` defines a conda environment with everything both
packages and the notebooks need:

```bash
conda env create -f code/environment.yml
```

ms-eCPA is used from the source tree: run its scripts from `multisalt/` with
`PYTHONPATH=multisalt` (see [`multisalt/README.md`](multisalt/README.md)),
and so is ms-eCPA+ (see
[`multisalt/papers/ms_ecpa_plus_hydration/README.md`](multisalt/papers/ms_ecpa_plus_hydration/README.md)
and [`multisalt/papers/ms_ecpa_plus_pr_srk/README.md`](multisalt/papers/ms_ecpa_plus_pr_srk/README.md)).

---

## Notebooks

All notebooks are in [`notebooks/`](notebooks/), except that of Paper V, which is in
its own repository. They run locally or on any of the platforms below.

| Notebook | Content | Open |
|---|---|---|
| `ecpa_flash_paper.ipynb` | Paper I with its Supporting Information, executable | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ecpa_flash_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ecpa_flash_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| `ecpa_flash_tutorial.ipynb` | Tutorial for the `ecpa` package of Paper I | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ecpa_flash_tutorial.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_tutorial.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_tutorial.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ecpa_flash_tutorial.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ecpa_flash_tutorial.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| `ms_ecpa_parametrization_paper.ipynb` | Paper II with its Supporting Information, executable | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_parametrization_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_parametrization_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| `ms_ecpa_parametrization_tutorial.ipynb` | Tutorial for ms-eCPA: parameters, brine density, osmotic coefficients, gas solubility in single and mixed brines (Paper II) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_parametrization_tutorial.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_tutorial.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_tutorial.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_parametrization_tutorial.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_parametrization_tutorial.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| `ms_ecpa_flash_paper.ipynb` | Paper III with its Supporting Information, executable | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_flash_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_flash_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| `ms_ecpa_flash_tutorial.ipynb` | Tutorial for ms-eCPA: stability test, two- and three-phase flash, gas mixtures, other gases, Fortran backend (Paper III) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_flash_tutorial.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_tutorial.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_tutorial.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_flash_tutorial.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_flash_tutorial.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| `ms_ecpa_plus_hydration_paper.ipynb` | Paper IV with its Supporting Information (accepted manuscript), executable | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_plus_hydration_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_hydration_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_hydration_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_plus_hydration_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_hydration_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| `ms_ecpa_plus_pr_srk_paper.ipynb` | PR paper with its Supporting Information, executable | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/CPA_and_eCPA_flash/notebooks/ms_ecpa_plus_pr_srk_paper.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_pr_srk_paper.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_pr_srk_paper.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/CPA_and_eCPA_flash/main?labpath=notebooks/ms_ecpa_plus_pr_srk_paper.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/CPA_and_eCPA_flash/blob/main/notebooks/ms_ecpa_plus_pr_srk_paper.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/CPA_and_eCPA_flash&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |
| `paperV_eight_model_benchmark.ipynb` | Paper V with its Supporting Information, executable (in the repository gas-brine-eos-benchmark) | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/gas-brine-eos-benchmark/notebooks/paperV_eight_model_benchmark.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/gas-brine-eos-benchmark/main?labpath=notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/gas-brine-eos-benchmark&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |

Each executable paper holds the full text of the article and its Supporting
Information, with hidden code cells that regenerate every figure and table.
By default the cells plot from result files shipped with the repository; set
`RUN_LONG = True` in the setup cell to recompute them from the equation of
state.

### Which platform?

The buttons open each notebook as a rendered page, on GitHub, or in one of
four places where it can be run. The setup cell of each notebook clones the
repository when it is not already there (for Paper V, also the ms-eCPA models
of this repository at the commit that paper used).

- **Colab** and **Kaggle** need a Google or a Kaggle account. On Kaggle,
  turn on internet access for the notebook (it is needed to clone the
  repository); this requires a verified phone number.
- **Binder** needs no account, but the first start builds the environment
  and takes several minutes.
- **Codespaces** needs a GitHub account and uses the free monthly hours of
  that account.
- **Locally**, create the environment with
  `conda env create -f code/environment.yml` and open the notebooks in
  Jupyter.

---

## Repository structure

```
CPA_and_eCPA_flash/
├── README.md                  # this page
├── docs/
│   ├── papers.md              # the five papers and their code
│   └── models.md              # the models compared
├── notebooks/                 # executable papers and tutorials
├── code/                      # Paper I: eCPA for CO2 + H2O + NaCl (package ecpa)
│   └── README.md
├── EXP/, CO2/                 # experimental data of Paper I
├── REPRODUCING_FIGURES.md     # Paper I: command for each figure
├── multisalt/                 # Papers II and III: ms-eCPA (package ms_ecpa)
│   ├── README.md
│   ├── PUBLISHED_VS_RELEASED.md
│   ├── ms_ecpa_plus/          # Paper IV and PR paper: ms-eCPA+ and ms-eCPA+(PR) (package ms_ecpa_plus)
│   └── papers/                # Paper IV and PR paper: scripts, fits and stored results
├── tests/                     # tests of the Paper I package
├── binder/, .devcontainer/    # environments for Binder and GitHub Codespaces
├── paper.md, paper.bib        # JOSS paper on the Paper I software
├── pyproject.toml             # pip install of the Paper I package
└── LICENSE, CITATION.cff, CHANGELOG.md, CONTRIBUTING.md, CODE_OF_CONDUCT.md
```

---

## Citation

Please cite the paper whose model or results you use, and the software
(see [`CITATION.cff`](CITATION.cff); the Zenodo DOI above covers all
releases).

```bibtex
@article{moortgat2026ecpa,
  author  = {Moortgat, Joachim and Coelho, Felipe Mour{\~a}o and Firoozabadi, Abbas},
  title   = {Fast and Robust Phase Equilibrium Computations for {CO}$_2$ + {H}$_2${O} + {NaCl}
             Mixtures Using the Electrolyte Cubic-Plus-Association Equation of State},
  journal = {Industrial \& Engineering Chemistry Research},
  year    = {2026},
  volume  = {65},
  number  = {37},
  pages   = {20081--20103},
  doi     = {10.1021/acs.iecr.6c02626}
}

@article{moortgat2026msecpa1,
  author  = {Moortgat, Joachim and Mour{\~a}o Coelho, Felipe and Firoozabadi, Abbas},
  title   = {Phase Equilibria of {CO}$_2$ and {CH}$_4$ in Multisalt Brines: Parametrization
             and Validation of an Ion-Specific Electrolyte Cubic-Plus-Association Equation of State},
  journal = {Energy \& Fuels},
  year    = {2026},
  volume  = {40},
  number  = {42},
  pages   = {23472--23484},
  doi     = {10.1021/acs.energyfuels.6c04568}
}

@article{moortgat2026msecpa2,
  author  = {Moortgat, Joachim and Coelho, Felipe Mour{\~a}o and Firoozabadi, Abbas},
  title   = {Phase Equilibria of {CO}$_2$, {CH}$_4$, {N}$_2$, {H}$_2$, {C}$_2${H}$_6$, {C}$_3${H}$_8$,
             and Mixtures in Multisalt Brines: Robust Stability and Flash Computations with an
             Ion-Specific Electrolyte Cubic-Plus-Association Equation of State},
  journal = {Energy \& Fuels},
  year    = {2026},
  volume  = {40},
  number  = {45},
  pages   = {24867--24882},
  doi     = {10.1021/acs.energyfuels.6c04569}
}

@article{moortgat2026hydration,
  author  = {Moortgat, Joachim and Firoozabadi, Abbas},
  title   = {Explicit Ion-Hydration Physics in an Ion-Specific Electrolyte
             Cubic-Plus-Association Equation of State},
  journal = {Energy \& Fuels},
  year    = {2026},
  note    = {Accepted}
}

@article{moortgat2026prsrk,
  author  = {Moortgat, Joachim and Firoozabadi, Abbas},
  title   = {Peng--Robinson versus Soave--Redlich--Kwong in a Multi-Salt Electrolyte
             Cubic-Plus-Association Equation of State},
  journal = {Industrial \& Engineering Chemistry Research},
  year    = {2026},
  volume  = {65},
  number  = {48},
  pages   = {25497--25513},
  doi     = {10.1021/acs.iecr.6c05263}
}
```

Paper V and its code:

```bibtex
@article{moortgat2026benchmark,
  author  = {Moortgat, Joachim},
  title   = {A comprehensive benchmark of eight thermodynamic models for gas--brine
             phase equilibria},
  journal = {Fuel},
  year    = {2027},
  volume  = {433},
  pages   = {142685},
  doi     = {10.1016/j.fuel.2026.142685}
}

@software{moortgat2026benchmarkcode,
  author    = {Moortgat, Joachim},
  title     = {gas-brine-eos-benchmark: code and results of a benchmark of eight
               thermodynamic models for gas-brine phase equilibria},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25162179},
  url       = {https://github.com/jmoortgat/gas-brine-eos-benchmark}
}
```

The eCPA of Paper I uses the parametrization of

```bibtex
@article{coelho2025ecpa,
  author  = {Coelho, Felipe Mour{\~a}o and Franco, Lu{\'i}s Fernando Mercier and Firoozabadi, Abbas},
  title   = {Phase Equilibria of {CO}$_2$--Water and {CO}$_2$--Brine at High Temperatures:
             From {Monte Carlo} Simulations to the Equation of State},
  journal = {Industrial \& Engineering Chemistry Research},
  volume  = {64},
  number  = {16},
  pages   = {8492--8505},
  year    = {2025},
  doi     = {10.1021/acs.iecr.5c00134}
}
```

---

## Contributing and license

Bug reports, questions and pull requests are welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).
The code is under the [MIT license](LICENSE). The five published articles
are open access under the
[Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/);
the notebook of Paper IV holds the accepted manuscript.
