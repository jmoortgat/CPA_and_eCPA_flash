#!/usr/bin/env python3
"""Supporting-information tables of every fitted parameter of the two final models, one
table per parameter group, with the symbols of the papers (Paper IV SI for the 63 base
parameters; this paper for the Born(T) law and the other gases).

Reads the all-data fits ../fits/srk.json and ../fits/pr.json and writes
../tables/tab_si_par_<group>_rows.tex (or DIR/... with --out DIR).
usage: python3 make_si_params.py [--out DIR]
"""
import sys
from pathlib import Path

import fits

OUT = Path(sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv
           else Path(__file__).resolve().parent.parent / "tables")
OUT.mkdir(exist_ok=True)
FITS = {m: fits.record(m.lower()) for m in ("SRK", "PR")}
for m, d in FITS.items():
    assert d["done"], f"{m}: not a finished fit"
X = {m: d["x_best"] for m, d in FITS.items()}
IONS = [("Na", r"\ce{Na+}"), ("Cl", r"\ce{Cl-}"), ("K", r"\ce{K+}"), ("Ca", r"\ce{Ca^{2+}}"),
        ("Mg", r"\ce{Mg^{2+}}"), ("SO4", r"\ce{SO4^{2-}}")]
GASES = [("n2", r"\ce{N2}"), ("h2", r"\ce{H2}"), ("c2h6", r"\ce{C2H6}"), ("c3h8", r"\ce{C3H8}")]


def row(label, name, fmt, scale=1.0):
    return f"{label} & " + " & ".join(fmt.format(scale * X[m][name]) for m in ("SRK", "PR")) + r" \\"


def write(group, lines):
    (OUT / f"tab_si_par_{group}_rows.tex").write_text("\n".join(lines) + "\n")


# water--ion parameters, per ion
L = []
for ion, ce in IONS:
    L.append(f"{ce} & " + " & ".join(
        f"{X[m]['sig_' + ion]:.4f} & {X[m]['Rb_' + ion]:.4f} & {1000 * X[m]['dU_' + ion + '_kK']:+.1f} & "
        f"{X[m]['BPen_' + ion]:+.2f}" for m in ("SRK", "PR")) + r" \\")
write("ion", L)

# other water--ion parameters
write("wion", [
    row(r"$\alpha_0(\ce{Mg^{2+}})$ [$10^{-40}$\,C$^2$\,m$^2$\,J$^{-1}$]", "alpha0_Mg", "{:.4f}"),
    row(r"$s$ [--]", "s_hyd", "{:.4f}"),
    row(r"$\alpha_{w\ce{Na}}$ [K]", "alfa_Na_K", "{:+.1f}"),
    row(r"$T^\alpha_{w\ce{Na}}$ [K]", "Talfa_Na_K", "{:.1f}"),
    row(r"$\alpha_{w\ce{Cl}}$ [K]", "alfa_Cl_K", "{:+.1f}"),
    row(r"$T^\alpha_{w\ce{Cl}}$ [K]", "Talfa_Cl_K", "{:.1f}"),
])

# gas--ion interaction energies
L = []
for ion, ce in IONS:
    L.append(f"{ce} & " + " & ".join(
        f"{X[m][f'A_{g}_{ion}_kJ']:+.3f} & {X[m][f'B_{g}_{ion}_kJ']:+.3f}"
        for g in ("co2", "ch4") for m in ("SRK", "PR")) + r" \\")
write("gasion", L)

# other gases: the ion-energy scaling factors (not refitted)
L = []
for g, ce in GASES:
    L.append(f"{ce} & " + " & ".join("--" if X[m].get(f"tr_{g}_{k}") is None else f"{X[m][f'tr_{g}_{k}']:.4f}"
                                     for m in ("SRK", "PR") for k in ("snacl", "sk")) + r" \\")
write("transfer", L)
print("wrote", len(list(OUT.glob("tab_si_par_*_rows.tex"))), "tables")
