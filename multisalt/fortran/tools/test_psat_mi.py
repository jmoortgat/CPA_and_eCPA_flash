"""Six-ion brine vapour pressure (ecpa_psat_brine_mi) in the three compiled libraries.

    python3 fortran/tools/test_psat_mi.py [OLD_LIB_DIR]        (from the repository root)

1. Wherever ecpa_psat_brine (NaCl, historical fixed bracket) returns a pressure,
   ecpa_psat_brine_mi (verified bracket) at mi = [m, m, 0, 0, 0, 0] returns the same value
   bit for bit, in every library, on a (T, m) grid; points only the verified route solves
   (for example cold pure water, where the fixed bracket fails) are counted, not failed.
2. With OLD_LIB_DIR (copies of libecpa / libecpa_plus / libecpa_plus_pr built before the
   six-ion routine existed), the NaCl values are bit-identical to the old libraries.
3. Other salts return finite pressures below pure water, falling with molality.
Exit code 0 = all pass.
"""
import ctypes as C
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT = ".dylib" if sys.platform == "darwin" else ".so"
LIBS = {  # name -> (library, parameter file, ms-eCPA+ hydration layer)
    "ms-eCPA": ("fortran/build/libecpa", "params/published/ms_ecpa/ms_ecpa.par", False),
    "ms-eCPA+": ("ms_ecpa_plus/fortran/build/libecpa_plus",
                 "params/published/ms_ecpa_plus/ms_ecpa_plus.par", True),
    "ms-eCPA+(PR)": ("ms_ecpa_plus/pr/fortran/build_plus/libecpa_plus_pr",
                     "params/published/ms_ecpa_plus_pr/ms_ecpa_plus_pr.par", True),
}
D6 = C.c_double * 6


def p0(T):  # IAPWS-95 auxiliary saturation line (Wagner-Pruss 2002 eq. 2.5), Pa
    Tc, pc = 647.096, 22.064e6
    tau = 1.0 - T / Tc
    a = (-7.85951783, 1.84408259, -11.7866497, 22.6807411, -15.9618719, 1.80122502)
    e = (1.0, 1.5, 3.0, 3.5, 4.0, 7.5)
    return pc * math.exp(Tc / T * sum(ai * tau ** ei for ai, ei in zip(a, e)))


def open_lib(path, par, plus):
    lib = C.CDLL(str(path))
    lib.ecpa_create.restype = C.c_void_p
    lib.ecpa_psat_brine.argtypes = [C.c_void_p] + [C.c_double] * 5 + [C.POINTER(C.c_double)]
    has_mi = hasattr(lib, "ecpa_psat_brine_mi")
    if has_mi:
        lib.ecpa_psat_brine_mi.argtypes = [C.c_void_p, C.c_double, D6] + [C.c_double] * 3 \
            + [C.POINTER(C.c_double)]
    if plus:
        lib.ecpa_plus_install()
    h = lib.ecpa_create()
    lib.ecpa_load_params.argtypes = [C.c_void_p, C.c_char_p]
    rc = lib.ecpa_load_params(h, str(ROOT / par).encode())
    assert rc == 0, f"load {par}: rc={rc}"
    return lib, h, has_mi


def nacl(lib, h, T, m):
    out = C.c_double()
    rc = lib.ecpa_psat_brine(h, T, m, p0(T), 0.0, 0.0, C.byref(out))
    return out.value if rc == 0 else float("nan")


def mi6(lib, h, T, mi):
    out = C.c_double()
    rc = lib.ecpa_psat_brine_mi(h, T, D6(*mi), p0(T), 0.0, 0.0, C.byref(out))
    return out.value if rc == 0 else float("nan")


def same(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == b


GRID = [(T, m) for T in (298.15, 323.15, 373.15, 423.15, 473.15, 523.15)
        for m in (0.0, 0.5, 1.0, 3.0, 6.0)]
SALTS = {"KCl": (0, 1, 1, 0, 0, 0), "CaCl2": (0, 2, 0, 1, 0, 0), "MgCl2": (0, 2, 0, 0, 1, 0),
         "Na2SO4": (2, 0, 0, 0, 0, 1)}


def main(old_dir=None):
    bad = 0
    for name, (stem, par, plus) in LIBS.items():
        lib, h, has_mi = open_lib(ROOT / (stem + EXT), par, plus)
        assert has_mi, f"{name}: ecpa_psat_brine_mi missing"
        pairs = [(nacl(lib, h, T, m), mi6(lib, h, T, (m, m, 0, 0, 0, 0))) for T, m in GRID]
        n1 = sum(not math.isnan(a) and not same(a, b) for a, b in pairs)
        rescued = sum(math.isnan(a) and math.isfinite(b) for a, b in pairs)
        print(f"{name:13s} NaCl entry == six-ion entry where both solve: "
              f"{len(GRID) - n1 - rescued}/{len(GRID) - rescued}; solved only by the "
              f"verified bracket: {rescued}")
        bad += n1
        if old_dir:
            ol, oh, _ = open_lib(Path(old_dir) / (Path(stem).name + EXT), par, plus)
            n2 = sum(not same(nacl(lib, h, T, m), nacl(ol, oh, T, m)) for T, m in GRID)
            print(f"{'':13s} NaCl new == old library:  {len(GRID) - n2}/{len(GRID)}")
            bad += n2
        for s, unit in SALTS.items():
            T = 373.15
            pw = mi6(lib, h, T, (0,) * 6)
            ps = [mi6(lib, h, T, tuple(u * m for u in unit)) for m in (0.5, 1.0, 2.0)]
            ok = all(math.isfinite(p) for p in ps) and pw > ps[0] > ps[1] > ps[2]
            print(f"{'':13s} {s:7s} 373 K, m 0.5/1/2: "
                  + " ".join(f"{p / pw:.5f}" for p in ps) + ("" if ok else "  <-- FAIL"))
            bad += not ok
    print("ALL PASS" if bad == 0 else f"{bad} FAILURES")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
