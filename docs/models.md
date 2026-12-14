# The models

The repository holds three equations of state. All are electrolyte
Cubic-Plus-Association (eCPA) models: a cubic term, the Wertheim association
term for water, and Debye–Hückel and Born terms for the ions. They differ in
how the salt is described, in the gases they cover, and in the computations
that come with them. [`papers.md`](papers.md) gives the articles that define
them (Paper I, Paper II, Paper III, Paper IV and the PR paper).

ms-eCPA+ (package `ms_ecpa_plus`, in `multisalt/ms_ecpa_plus/`) is ms-eCPA
with explicit ion hydration. Paper IV defines it: a hydration depression of
the static permittivity and a Wertheim ion–solvent association term, both
evaluated at the density-consistent volume, and a CO₂–water cross
association with one electron-acceptor site on CO₂. Its parameters are
refitted with these terms and lie inside their physical brackets
(`load("ms-eCPA+")`). The PR paper adds, for Ca²⁺ and Mg²⁺, a
temperature-dependent Born radius and volume shift, refits the model to
GasBrineBench v1.2.0, and gives it in two versions: ms-eCPA+ with the
Soave–Redlich–Kwong cubic term (`load("ms-eCPA+ Born(T)")`) and
ms-eCPA+(PR) with the Peng–Robinson cubic term
(`load("ms-eCPA+(PR) Born(T)")`).

| | eCPA of Paper I | ms-eCPA of Papers II and III | ms-eCPA+ of Paper IV and the PR paper |
|---|---|---|---|
| Folder, Python package | [`code/`](../code/README.md), `ecpa` | [`multisalt/`](../multisalt/README.md), `ms_ecpa` | [`multisalt/ms_ecpa_plus/`](../multisalt/ms_ecpa_plus/), `ms_ecpa_plus` (a layer on `ms_ecpa`) |
| Installation | `pip install ecpa-flash`, or from the source tree | from the source tree (`PYTHONPATH=multisalt`) | from the source tree, with the compiled library (`bash ms_ecpa_plus/fortran/build.sh`) |
| Salts | NaCl | brines of Na⁺, K⁺, Ca²⁺, Mg²⁺, Cl⁻ and SO₄²⁻, single salts and mixtures | as ms-eCPA |
| Salt description | NaCl parameters of Coelho et al. (2025) | ion-specific parameters, fitted in Paper II | ion-specific parameters with explicit hydration terms, fitted in Paper IV; temperature-dependent Born radius and volume shift of Ca²⁺ and Mg²⁺, refitted in the PR paper |
| Gases | CO₂ | CO₂, CH₄ (Paper II); N₂, H₂, C₂H₆, C₃H₈ and CH₄–CO₂ mixtures (Paper III) | CO₂, CH₄ (fitted); N₂, H₂ and C₃H₈ in NaCl brine (Paper IV, transfer tests); the gases of ms-eCPA (PR paper) |
| Phases | two (aqueous, CO₂-rich) | two, and three below the critical temperature of a condensable gas | two |
| Stability and flash | tangent-plane-distance test; K-value flash with warm start from a precomputed solution table | tangent-plane-distance test; accelerated K-value flash; three-phase flash | two-phase flash and the property functions of `ms_ecpa_plus.model` |
| Ranges in the papers | 273–698 K, 1–1500 bar, 0–6 mol/kg NaCl | calibration: CO₂–brine 283–473 K, 1.3–1200 bar, 0.09–6 mol/kg; CH₄–brine 298–598 K, 4–1379 bar, 0.25–6 mol/kg; flash: 283–623 K, 1–1000 bar | the data of ms-eCPA, NaCl brine vapor pressure to 523 K, and the CO₂–water critical curve to 3500 bar (Paper IV) |
| Experimental data | `EXP/` and `CO2/` of this repository | GasBrineBench v1.1.1, downloaded on first use | GasBrineBench v1.1.1 (Paper IV) and v1.2.0 (PR paper), downloaded on first use |
| Compiled code | none | optional Fortran library with a C interface; same results as the Python code under the default (as-aqueous) salinity convention (`multisalt/fortran/`) | required Fortran library `libecpa_plus` (`multisalt/ms_ecpa_plus/fortran/`); with the hydration terms off it is ms-eCPA |
| Simulator | prototype reservoir simulator (`code/co2brine_simulator.py`) | none | none |

## Which one to use

- **Brines other than NaCl, gases other than CO₂, gas mixtures, or three
  phases:** use ms-eCPA. The eCPA of Paper I has no parameters for these.
- **CO₂ in water or NaCl brine:** both models apply. The eCPA of Paper I can
  be installed from PyPI, covers higher temperatures and pressures (to 698 K
  and 1500 bar), and comes with the precomputed solution table for fast warm
  starts. ms-eCPA, with its ion-specific parameters, gives the same model for
  NaCl as for the other salts, which matters when results for several brines
  are compared.
- **The water content of the CO₂-rich phase, the CO₂–water critical
  curve, or brine properties (osmotic coefficients, density, permittivity)
  computed with ion parameters inside their physical ranges:** use
  ms-eCPA+. Figure 9 of Paper IV compares the deviations of ms-eCPA+ and
  ms-eCPA for the fitted properties and for the data that enter no fit.
- **A Peng–Robinson cubic term, as in most compositional reservoir
  simulators:** use ms-eCPA+(PR). The PR paper finds PR slightly more
  accurate for CO₂ solubility and SRK for the water content of the CH₄-rich
  phase, with no significant difference for the other gases and the brine
  properties.
- **Reproducing a published figure or table:** use the code of that paper and
  its executable notebook; see [`papers.md`](papers.md).

The two packages share no code. The NaCl parameters of the two models are
different, so they do not give identical results for CO₂–NaCl brine.
`multisalt/ms_ecpa/paper1_config.py` sets ms-eCPA to the parameters of
Paper I; with that setting the two packages agree to within 3e-5 relative at
the test states of `multisalt/tests/test_paper1_config.py` (2e-4 at two
states).
