"""ms_ecpa_plus.model: the published models through the user interface."""
import numpy as np
import pytest

from ms_ecpa_plus.fortran import LIB

pytestmark = pytest.mark.skipif(not LIB.exists(), reason="libecpa_plus not built")


def test_flash_equal_fugacities_and_models_differ():
    from ms_ecpa_plus.model import load, salt
    plus, base = load("ms-eCPA+"), load("ms-eCPA")
    T, P, mi = 323.15, 100.0, salt("NaCl", 1.0)
    f = plus.flash(T, P, [0.5, 0.0, 0.5], mi)
    assert f["phases"] == 2
    fa = np.exp(plus.lnphi_aq(f["x_aq"], mi, T, P)) * f["x_aq"]
    fg = np.exp(plus.lnphi_gas(f["y_gas"], T, P)) * f["y_gas"]
    assert np.allclose(fa[[0, 2]], fg[[0, 2]], rtol=1e-8)
    mp, yp = plus.solubility("co2", T, P, mi)
    mb, yb = base.solubility("co2", T, P, mi)
    assert mp == pytest.approx(0.92547, rel=1e-4) and yp == pytest.approx(3.5921e-3, rel=1e-4)
    assert mb == pytest.approx(0.9727, rel=1e-3) and yb == pytest.approx(2.727e-3, rel=1e-3)


def test_python_routes_follow_the_model():
    from ms_ecpa_plus.model import load, salt
    plus, base = load("ms-eCPA+"), load("ms-eCPA")
    mi = salt("NaCl", 1.0)
    rp, rb = plus.density(323.15, 100.0, mi), base.density(323.15, 100.0, mi)
    assert rp == pytest.approx(1025.4776, rel=1e-6) and rb == pytest.approx(1025.3459, rel=1e-6)
    assert plus.density(323.15, 100.0, mi) == rp          # after the other model was bound
    free, nb = plus.bound_water(298.15, 1.0, mi)
    assert free == pytest.approx(0.91014, rel=1e-4) and nb[0] == pytest.approx(2.7207, rel=1e-4)
    assert base.bound_water(298.15, 1.0, mi)[0] == 1.0


def test_transfer_gas_and_brine_checks():
    from ms_ecpa_plus.model import load, salt, brine
    from ms_ecpa.transfer import Unsupported
    plus = load("ms-eCPA+")
    m, _ = plus.solubility("n2", 323.15, 100.0, salt("NaCl", 1.0))
    assert m == pytest.approx(0.033848, rel=1e-4)
    with pytest.raises(Unsupported):
        plus.solubility("n2", 323.15, 100.0, salt("CaCl2", 1.0))
    with pytest.raises(ValueError):
        brine(Na=1.0)
