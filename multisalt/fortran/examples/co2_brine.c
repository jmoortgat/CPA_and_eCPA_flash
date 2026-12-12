/*
 * co2_brine.c -- minimal use of the ecpa library: CO2 solubility and gas-phase water content
 * in a NaCl brine, and the CO2-free brine density.
 *
 *   ./co2_brine <file.par> [T_K] [P_bar] [m_NaCl]
 *
 * Compile with -DECPA_PLUS when linking an ms-eCPA+ library (libecpa_plus, libecpa_plus_pr):
 * ecpa_plus_install() must then run before the parameter file is loaded.  The plain
 * ms-eCPA library (libecpa) has no such function.  Build: see fortran/LIBRARY.md.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ecpa.h"

/* The published route (Papers II-IV): stability test + flash over a short ladder of feed
 * CO2 fractions; accept the first converged two-phase split whose aqueous composition is
 * not just a copy of the feed. */
static int co2_split(ecpa_ctx h, double T, double P, const double mi[6], ecpa_flash_out_t *out)
{
    const double ladder[] = {0.05, 0.10, 0.02, 0.20, 0.30};
    for (int k = 0; k < 5; k++) {
        double zg = ladder[k], z[3] = {1.0 - zg, 0.0, zg}, tpd;
        int phases, route, has_flash;
        int rc = ecpa_stability_flash(h, T, P, z, mi, 0, NULL, &phases, &tpd, &route,
                                      &has_flash, out, NULL);
        if (rc != 0 || phases != 2 || !has_flash || !out->converged) continue;
        double xsf = out->x_aq[2] / (out->x_aq[0] + out->x_aq[2]);  /* salt-free x_CO2 */
        if (fabs(xsf - zg) < 1e-7) continue;                        /* feed-copy artifact */
        return 0;
    }
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <file.par> [T_K] [P_bar] [m_NaCl]\n", argv[0]);
        return 2;
    }
    const char *par = argv[1];
    double T = argc > 2 ? atof(argv[2]) : 323.15;
    double P = argc > 3 ? atof(argv[3]) : 100.0;
    double m = argc > 4 ? atof(argv[4]) : 1.0;
    double mi[6] = {m, m, 0, 0, 0, 0};          /* Na+, Cl-, K+, Ca2+, Mg2+, SO4-- */

#ifdef ECPA_PLUS
    ecpa_plus_install();                        /* before loading an ms-eCPA+ parameter file */
#endif
    ecpa_ctx h = ecpa_create();
    int rc = ecpa_load_params(h, par);
    if (rc != 0) { fprintf(stderr, "ecpa_load_params(%s) failed: rc %d\n", par, rc); return 1; }

    double Mw[1];
    ecpa_get_param(h, "Mw", Mw, 1);             /* the model's water molar mass [kg/mol] */

    ecpa_flash_out_t f;
    if (co2_split(h, T, P, mi, &f) != 0) {
        printf("no two-phase split at T=%g K, P=%g bar\n", T, P);
    } else {
        double m_co2 = f.x_aq[2] / (f.x_aq[0] * Mw[0]);   /* mol CO2 per kg water */
        printf("T=%.2f K  P=%.2f bar  m_NaCl=%.3f mol/kg\n", T, P, m);
        printf("CO2 molality      %.10g mol/kg\n", m_co2);
        printf("y_H2O (gas)       %.10g\n", f.y_gas[0]);
    }
    double rho, v_init[3] = {0, 0, 0}, v_out[3];
    if (ecpa_rho_brine(h, T, P, mi, v_init, &rho, v_out) == 0)
        printf("brine density     %.10g kg/m3\n", rho);

    ecpa_destroy(h);
    return 0;
}
