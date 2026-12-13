import numpy as np
import pytest

from sorbbl import Case, Conjugate2D
from sorbbl import models as M
from sorbbl.runs import t_end_for


@pytest.mark.parametrize("flow", ["noslip", "slip"])
def test_steady_sink_matches_similarity(flow):
    c = Case(flow=flow)
    s = Conjugate2D(c, nx=100, nyg=60, gas_x_diffusion=False)
    Sh, _ = s.steady_sink()
    exact = c.theta0 * np.sqrt(c.U * s.xc / c.nu)
    sel = s.xc > 0.05 * c.L
    assert np.max(np.abs(Sh[sel] / exact[sel] - 1)) < 5e-3


def test_divergence_free_velocity():
    s = Conjugate2D(Case(), nx=40, nyg=30)
    div = s.Fx[1:, :] - s.Fx[:-1, :] + s.Fy[:, 1:] - s.Fy[:, :-1]
    assert np.max(np.abs(div)) < 1e-15


def test_solid_limited_matches_slab():
    c = Case().with_Bi(1e4)
    s = Conjugate2D(c, nx=30, nyg=40, nys=50)
    r = s.run(t_end_for(c), per_doubling=30)
    Fex = M.slab_solid_only(c, r.t[1:])
    assert np.max(np.abs(r.F[1:] - Fex)) < 3e-3


def test_mass_balance():
    """Sorbent inventory equals the time-integrated interfacial flux."""
    c = Case().with_Bi(1.0)
    s = Conjugate2D(c, nx=40, nyg=40, nys=30)
    r = s.run(0.5 * t_end_for(c), per_doubling=30)
    uptake_flux = np.trapezoid(r.j @ r.dx, r.t)          # / c_inf, per unit span
    inventory = c.K * r.F[-1] * c.L * c.Ls
    assert uptake_flux == pytest.approx(inventory, rel=5e-3)


def test_uniform_film_slab_tracks_2d():
    c = Case().with_Bi(1.0)
    s = Conjugate2D(c, nx=60, nyg=50, nys=30)
    r = s.run(t_end_for(c), per_doubling=20)
    t50 = r.t_at(0.5)
    tt = np.geomspace(t50 / 10, t50 * 10, 2000)
    t50_slab = np.interp(0.5, M.slab_robin(c, tt), tt)
    assert t50_slab / t50 == pytest.approx(1.0, abs=0.03)
