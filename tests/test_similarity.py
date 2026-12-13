import numpy as np
import pytest

from sorbbl.blasius import blasius, eta_velocity_99, theta_wall_gradient


def test_blasius_constants():
    t = blasius()
    assert t.fpp0 == pytest.approx(0.332057, abs=2e-6)
    assert t.beta == pytest.approx(1.7208, abs=2e-4)
    assert eta_velocity_99() == pytest.approx(4.91, abs=0.01)


def test_pohlhausen_sc1_equals_fpp0():
    assert theta_wall_gradient(1.0) == pytest.approx(blasius().fpp0, rel=1e-5)


@pytest.mark.parametrize("Sc", [0.3, 0.62, 2.0])
def test_slip_is_penetration_theory(Sc):
    assert theta_wall_gradient(Sc, "slip") == pytest.approx(np.sqrt(Sc / np.pi), rel=1e-6)


def test_pohlhausen_close_to_332_correlation():
    # classic approximation 0.332 Sc^(1/3) is within ~2 % for 0.6 < Sc < 10
    for Sc in (0.62, 1.0, 5.0):
        assert theta_wall_gradient(Sc) == pytest.approx(0.332 * Sc ** (1 / 3), rel=0.02)
