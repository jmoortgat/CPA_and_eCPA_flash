"""ms-eCPA+ (Paper IV) model switches and hydration parameters.

These moved here, verbatim in meaning and default value, from the
pre-split ``ecpa_ms/parameters.py``. Every switch defaults OFF and every
scalar to its neutral value, so importing ms_ecpa_plus changes nothing
until a switch is turned on. Read at call time through this module (a
live reference), so runtime toggling works exactly as it did before.

Physics (full comments in ecpa_ms/parameters.py at tag
v-baseline-pre-msecpa-plus):

HYDRATION_EPSR       Maribo-Mogensen 2013 Model D: the water dipole term of
                     the permittivity closure weighted by Theta_w, the
                     fraction of water not bound in ion hydration shells.
HYDRATION_HELMHOLTZ  thesis eq 5.49 A^ion: Wertheim free energy of the
                     ion-solvent sites added to the aqueous residual A.
EPSR_PENELOUX_DIPOLE permittivity-closure density factors (dipole term and
                     Clausius-Mossotti M) at the Peneloux-translated volume
                     V_pen = V + sum(n_ion Pen_i(T)).
HYDRATION_VPEN       the Theta_w system and the A^ion PV term at V_pen too.
HYDRATION_VANTHOFF   Delta_wj(T) = S_hyd/rho_w,sat(T_ref) exp[Ehyd_R(1/T-1/T_ref)]
                     instead of S_hyd/rho_w,sat(T).
S_hyd                global hydration-strength scale s on Delta_wj; 1.0 is the
                     published 1/rho_w,sat calibration. Bracket [0.25, 4].
Nhyd                 hydration numbers (Na, Cl, K, Ca, Mg, SO4); an ion carries
                     N_j = 2*Nhyd_j identical sites.
"""
import numpy as np

HYDRATION_EPSR = False
HYDRATION_HELMHOLTZ = False
EPSR_PENELOUX_DIPOLE = False
HYDRATION_VPEN = False
HYDRATION_VANTHOFF = False
Ehyd_R = 0.0        # K; only read when HYDRATION_VANTHOFF is True
S_hyd = 1.0
Nhyd = np.array([6.0, 5.0, 6.0, 8.0, 8.0, 5.0])

SWITCHES = ("HYDRATION_EPSR", "HYDRATION_HELMHOLTZ", "EPSR_PENELOUX_DIPOLE",
            "HYDRATION_VPEN", "HYDRATION_VANTHOFF")


def any_on() -> bool:
    return bool(HYDRATION_EPSR or HYDRATION_HELMHOLTZ or EPSR_PENELOUX_DIPOLE)

# --- CO2-water cross-association scheme (ms_ecpa.extensions.association_scheme)
# CO2X_MODE 0  four-site (ms-eCPA): Li & Firoozabadi 2009 four sites (2A+2D),
#              Delta_cross = S13(T) Delta_water (kernel's own code path)
#           1  one-site (ms-eCPA+): one electron-acceptor site on CO2 (bonds
#              water donor sites), m-CR1 energy eps_w/2, cross volume beta(T):
#              fA = beta(tau) (e^{eps_w/2T}-1)/(e^{eps_w/T}-1)
#           2  two-site: as mode 1 with two acceptor sites (tested, not used)
#           3  one-site with a constant cross term (tested, not used):
#              fA = beta_C (e^{CO2X_EPS/T}-1)/(e^{eps_w/T}-1)
# beta(tau) = CO2X_B[0] tau^2 + CO2X_B[1] tau + CO2X_B[2], tau = T/Tc(CO2).
# The CH4 slot keeps the production scheme (2, 2, S12A, S12A).
CO2X_MODE = 0
CO2X_B = np.array([0.0, 0.0, 0.0])
CO2X_EPS = 0.0
