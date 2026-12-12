/*
 * ecpa.h -- C interface of the ms-eCPA / ms-eCPA+ / ms-eCPA+(PR) libraries.
 *
 * Electrolyte CPA for H2O + gas (CH4 slot, CO2) + ions (Na+, Cl-, K+, Ca2+, Mg2+, SO4--).
 * The functions are implemented in Fortran 2008 with iso_c_binding (fortran/src/ecpa_capi.f90);
 * this header states their C signatures.  Callable from C, C++ and Fortran (bind(c)).
 *
 *   model           library             parameter file (params/published/...)
 *   ms-eCPA         libecpa             ms_ecpa/ms_ecpa.par
 *   ms-eCPA+ (SRK)  libecpa_plus        ms_ecpa_plus/ms_ecpa_plus.par        + ecpa_plus_install()
 *   ms-eCPA+(PR)    libecpa_plus_pr     ms_ecpa_plus_pr/ms_ecpa_plus_pr.par  + ecpa_plus_install()
 *
 * Conventions (all functions)
 *   - Units: T [K]; pressures as named (Pbar [bar] or P_Pa [Pa]); molalities [mol/kg water].
 *   - Components (3-vectors z, x_aq, y_gas, K, lnphi): [0] H2O, [1] the CH4 slot, [2] CO2.
 *     N2, H2, C2H6 and C3H8 are evaluated by re-binding the CH4 slot (ecpa_transfer_*).
 *   - Ions (6-vectors mi): Na+, Cl-, K+, Ca2+, Mg2+, SO4--, molality per kg of water;
 *     the brine must be electroneutral.
 *   - Return value: 0 = success; -1 = NULL context; other values are documented per function.
 *   - A context holds parameters only, no solution state: use one context per thread.
 *     Concurrent calls on DIFFERENT contexts are safe.  ecpa_plus_install() sets
 *     process-wide hooks: call it once, before creating threads.
 */
#ifndef ECPA_H
#define ECPA_H

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ types */

/* Caller-owned warm start for a flash (from a previous, nearby state).  Pass NULL, or
 * valid = 0, for a cold start.  Written back only as valid for a genuine two-phase split. */
typedef struct {
    double K[3];
    double Z_aq, Z_gas, eps_r, chi_aq, chi_gas, beta;
    int valid;
} ecpa_warm_t;

/* Flash result.  x_aq / y_gas: mole fractions of the aqueous / gas phase on the
 * ion-inclusive basis of the as-aqueous salinity convention; beta: gas-phase mole fraction;
 * fug_aq / fug_gas: component fugacities [Pa]; mi_aq: ion molalities of the aqueous phase. */
typedef struct {
    int converged, errcode;
    int n_iter_ssi, n_iter_newton;
    int n_iter_aq_inner, n_iter_gas_inner;
    double K[3], x_aq[3], y_gas[3];
    double beta, x1w;
    double Z_aq, Z_gas, eps_r, chi_aq, chi_gas;
    double max_residual;
    double fug_aq[3], fug_gas[3], mi_aq[6];
} ecpa_flash_out_t;

typedef void *ecpa_ctx;

/* -------------------------------------------------------------- lifecycle */

ecpa_ctx ecpa_create(void);
void     ecpa_destroy(ecpa_ctx h);

/* ms-eCPA+ libraries only (libecpa_plus, libecpa_plus_pr): register the hydration and
 * association extensions.  Call once per process, BEFORE ecpa_load_params (the
 * extension parameter names are recognized only after it). */
void ecpa_plus_install(void);
void ecpa_plus_uninstall(void);

/* -------------------------------------------------------------- parameters */

/* Read a .par file ("name = value [value ...]" lines, # comments).  Strict: an unknown
 * name or a wrong value count fails.  rc = 0, or ierr*100000 + offending line number. */
int ecpa_load_params(ecpa_ctx h, const char *path);

/* Set / read one named parameter in memory (same names as the .par file; arrays: n values).
 * ecpa_get_param returns the number of values written (> 0), or a negative error
 * (-2: nmax too small). */
int ecpa_set_param(ecpa_ctx h, const char *name, const double *vals, int n);
int ecpa_get_param(ecpa_ctx h, const char *name, double *vals, int nmax);

/* ------------------------------------------------------------ fugacities */

/* Aqueous-phase ln(phi_i) at (x_aq, mi, T, P_Pa).  v_init[0] <= 0: default cold seed;
 * else (Z, eps_r, chi_H2O) seed.  v_out: converged (Z, eps_r, chi_H2O).  rc 1 = not converged. */
int ecpa_lnphi_aq(ecpa_ctx h, const double x_aq[3], const double mi[6], double T, double P_Pa,
                  const double v_init[3], double lnphi[3], double v_out[3], int *niter);

/* Gas-phase ln(phi_i).  Z_init <= 0: default (1.0).  v_out: (Z, chi_H2O).  rc 1 = not converged. */
int ecpa_lnphi_gas(ecpa_ctx h, const double y_gas[3], double T, double P_Pa,
                   double Z_init, double chi_init, double lnphi[3], double v_out[2]);

/* ------------------------------------------------------------------ flash */

/* Two-phase K-value flash of feed z (mole fractions of H2O, CH4 slot, CO2) with ions mi.
 * salinity_convention: 0 = as-aqueous (default, the published models); 1 = chain.
 * warm_in / warm_out may be NULL.  rc = the flash error code (0 = success; 101 = bad
 * salinity_convention). */
int ecpa_flash_kv(ecpa_ctx h, double T, double Pbar, const double z[3], const double mi[6],
                  int salinity_convention, const ecpa_warm_t *warm_in,
                  ecpa_flash_out_t *out, ecpa_warm_t *warm_out);

/* Michelsen stability test, then the flash when the feed is unstable -- the route every
 * published number uses.  phases: 1 or 2; tpd_min: minimum tangent-plane distance;
 * has_flash = 1 when *out is populated.  rc 2 = the stability reference failed. */
int ecpa_stability_flash(ecpa_ctx h, double T, double Pbar, const double z[3],
                         const double mi[6], int salinity_convention,
                         const ecpa_warm_t *warm_in, int *phases, double *tpd_min, int *route,
                         int *has_flash, ecpa_flash_out_t *out, ecpa_warm_t *warm_out);

/* ----------------------------------------------- gas-free brine properties */

/* CO2-free brine mass density [kg/m3] at (T, Pbar, mi).  v_init[0] <= 0: cold seed;
 * v_out: converged (Z_aq, eps_r, chi_H2O) for the next state.  rc 1 = not converged. */
int ecpa_rho_brine(ecpa_ctx h, double T, double Pbar, const double mi[6],
                   const double v_init[3], double *rho, double v_out[3]);

/* Osmotic coefficient of a single salt (salt: 1 NaCl, 2 KCl, 3 CaCl2, 4 MgCl2, 5 Na2SO4)
 * at molality m.  rc 102 = unknown salt.  phi may be NaN where the model has no solution. */
int ecpa_phi_osm(ecpa_ctx h, int salt, double m, double T, double P_Pa, double *phi);

/* NaCl-brine vapour (bubble) pressure [bar] at (T, m).  p0_Pa: pure-water saturation
 * pressure, used only to bracket the root (e.g. IAPWS-95); lo_fac / hi_fac <= 0 select the
 * defaults (0.50, 1.10).  rc 1 = no root. */
int ecpa_psat_brine(ecpa_ctx h, double T, double m, double p0_Pa, double lo_fac,
                    double hi_fac, double *Pbar);

/* Brine vapour (bubble) pressure [bar] at T for any composition of the six ions
 * mi = [Na, Cl, K, Ca, Mg, SO4] [mol/kg water]; otherwise as ecpa_psat_brine, which equals
 * this function at mi = {m, m, 0, 0, 0, 0} bit for bit.  rc 1 = no root. */
int ecpa_psat_brine_mi(ecpa_ctx h, double T, const double mi[6], double p0_Pa,
                       double lo_fac, double hi_fac, double *Pbar);

/* Total-mole-basis primitives behind phi_osm.  n: [n_w, n_Na, n_Cl, n_K, n_Ca, n_Mg, n_SO4] [mol]. */
int ecpa_a_res(ecpa_ctx h, const double n[7], double V, double T, double *A);
int ecpa_ln_f_w(ecpa_ctx h, const double n[7], double T, double P_Pa, double *lnf, double *V);

/* ------------------------------------------------------------- transfer gases */

/* N2, H2, C2H6, C3H8: the CH4 slot is re-bound to the gas (Papers II/III), from the
 * context's CURRENT CH4-ion energies, with the published constants (generated from
 * ms_ecpa/transfer.py).  gas: 1 N2, 2 H2, 3 C2H6, 4 C3H8.  cubic: 0 SRK (ms-eCPA,
 * ms-eCPA+), 1 PR (ms-eCPA+(PR)).  kij: NULL = published water kij(T) coefficients,
 * else 3 values (ms-eCPA+(PR) passes its own, params/published/ms_ecpa_plus_pr/
 * transfer_kij.json).  s_nacl, s_k < 0 = published Setschenow factors. */

/* Bind, run the published solve, restore the CH4 slot.  molality: mol gas per kg water;
 * y_h2o: water mole fraction of the gas phase.  rc 0 = solved; 1 = no accepted split;
 * 3 = brine outside the validated domain (water for all; NaCl for N2/H2; NaCl or KCl
 * for C2H6/C3H8); 4 = bad gas code; 5 = bad cubic code. */
int ecpa_transfer_solve(ecpa_ctx h, int gas, double T, double Pbar, const double mi[6],
                        int cubic, const double *kij, double s_nacl, double s_k,
                        double *molality, double *y_h2o);

/* Lower level: bind the gas (saving the previous slot in saved, which may be NULL), call
 * any function of this header, then restore.  saved holds ecpa_transfer_slot_size() doubles. */
int ecpa_transfer_slot_size(void);
int ecpa_transfer_bind(ecpa_ctx h, int gas, double T, int cubic, const double *kij,
                       double s_nacl, double s_k, double *saved);
int ecpa_transfer_restore(ecpa_ctx h, const double *saved);

#ifdef __cplusplus
}
#endif
#endif /* ECPA_H */
