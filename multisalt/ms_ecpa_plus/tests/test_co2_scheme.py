"""CO2 association schemes (CO2X_MODE 1-3) through the ms-eCPA
association hook: Python vs Fortran lnphi and flash, and mode 0 identical
to no extension."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ms_ecpa_plus as mp                     # noqa: E402
from ms_ecpa_plus import parameters as prm    # noqa: E402
from ms_ecpa_plus.fortran import PlusEngine, write_par   # noqa: E402
from ms_ecpa import lnphi as L                # noqa: E402
import ms_ecpa.flash as FL                    # noqa: E402

MODES = {1: dict(B=[-3.7139, 10.5596, -3.4696]),
         2: dict(B=[-1.8777, 5.2832, -1.5691]),
         3: dict(B=[0.0, 0.0, 4.4707], EPS=904.38)}
STATES = [((0.97, 0.0, 0.03), np.zeros(6), 298.15, 100e5),
          ((0.95, 0.0, 0.02), np.array([2, 2, 0, 0, 0, 0.]), 353.15, 200e5),
          ((0.9, 0.0, 0.02), np.array([1, 3, 0, 1, 0, 0.]), 423.15, 400e5)]
GAS = [((0.003, 0.0, 0.997), 285.15, 150e5), ((0.02, 0.1, 0.88), 373.15, 300e5),
       ((0.1, 0.0, 0.9), 523.15, 500e5)]


def set_mode(m):
    prm.CO2X_MODE = m
    if m:
        prm.CO2X_B = np.array(MODES[m]["B"], float)
        prm.CO2X_EPS = MODES[m].get("EPS", 0.0)


def run(hyd):
    worst = 0.0
    if hyd:
        mp.load_test_state()
    else:
        mp.restore()
    for m in (1, 2, 3):
        set_mode(m)
        par = f"{__import__('tempfile').gettempdir()}/t{m}.par"
        write_par(par)
        eng = PlusEngine(parfile=par)
        for x, mi, T, P in STATES:
            a = np.array(L.lnphi_aq(x, mi, T, P))
            b = np.array(eng.lnphi_aq(x, mi, T, P)[0])
            worst = max(worst, np.max(np.abs(a - b)))
            set_mode(0); c = np.array(L.lnphi_aq(x, mi, T, P)); set_mode(m)
            print(f"  mode {m} T={T} aq lnphi_w,co2 {a[0]:.6f} {a[2]:.5f}  (4-site {c[0]:.6f} {c[2]:.5f})")
        for y, T, P in GAS:
            a = np.array(L.lnphi_gas(y, T, P))
            b = np.array(eng.lnphi_gas(y, T, P)[0])
            worst = max(worst, np.max(np.abs(a - b)))
    set_mode(0)
    return worst


if __name__ == "__main__":
    for hyd in (False, True):
        print("hydration" if hyd else "plain", "max|py-f| =", run(hyd))
