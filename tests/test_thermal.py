import numpy as np
import pytest

from sorbbl import Case, Conjugate2D
from sorbbl.thermal2d import ThermalCase, ThermalConjugate2D
from sorbbl.water import (M_W, R, SILICA_LIKE, STEP_MOF, HenryIsotherm, latent_heat_molar,
                          p_sat)


def test_water_properties():
    assert p_sat(298.15) == pytest.approx(3168.5, rel=1e-3)
    assert p_sat(373.15) == pytest.approx(101325, rel=2e-3)
    assert latent_heat_molar(298.15) == pytest.approx(44.0e3, rel=5e-3)


@pytest.mark.parametrize("iso", [SILICA_LIKE, STEP_MOF])
def test_isotherm_derivatives_and_inverse(iso):
    p = np.array([200.0, 900.0, 1500.0, 2500.0])
    T = np.array([298.15, 305.0, 315.0, 300.0])
    q, qp, qT = iso.eval(p, T)
    hp, hT = 1e-3 * p, 1e-3
    assert np.allclose(qp, (iso.q(p + hp, T) - iso.q(p - hp, T)) / (2 * hp), rtol=1e-5)
    assert np.allclose(qT, (iso.q(p, T + hT) - iso.q(p, T - hT)) / (2 * hT), rtol=1e-5)
    assert np.allclose(iso.p_eq(q, T), p, rtol=1e-9)


@pytest.mark.parametrize("iso", [SILICA_LIKE, STEP_MOF])
def test_isosteric_heat_is_clausius_clapeyron(iso):
    """Q_st = R T^2 (d ln p / dT) at constant loading."""
    T, q = 300.0, 0.6 * iso.q(1500.0, 300.0)
    dT = 1e-3
    dlnp = np.log(iso.p_eq(q, T + dT) / iso.p_eq(q, T - dT)) / (2 * dT)
    p = iso.p_eq(q, T)
    assert iso.Qst(p, T) == pytest.approx(R * T ** 2 * dlnp, rel=1e-5)


def test_isothermal_limit_reproduces_linear_solver():
    """Henry isotherm, no heat of adsorption, no substrate: identical operator to the
    validated isothermal solver."""
    tc = ThermalCase(heat=False, ts=0.0)
    K = 1e4
    H = (K - tc.eps) / (tc.rho_s / M_W * R * tc.T_inf)
    tc = tc.replace(isotherm=HenryIsotherm("henry", H))
    lin = Case(U=tc.U, L=tc.L, nu=tc.nu, Dg=tc.Dg, Ls=tc.Ls, K=K, Ds=tc.Ps / K)
    grid = dict(nx=40, nyg=30, nys=12)
    rt = ThermalConjugate2D(tc, nsub=0, **grid).run(1500.0, rtol=1e-4)
    rl = Conjugate2D(lin, ys_first=2e-3, **grid).run(1500.0, dt0=1e-4, per_doubling=60)
    for level in (0.1, 0.5, 0.9):
        assert rt.t_at(level) == pytest.approx(rl.t_at(level), rel=2e-4)


def test_heat_and_vapour_balances_close():
    tc = ThermalCase(isotherm=SILICA_LIKE)
    s = ThermalConjugate2D(tc, nx=40, nyg=30, nys=12, nsub=2)
    t_end = 3000.0
    r = s.run(t_end, rtol=2.5e-3, snapshot_times=[1.0, t_end])
    Kq = tc.rho_s / M_W
    Vs = s.dx[:, None] * s.dys[None, :]
    Vb = s.dx[:, None] * s.dsub[None, :]

    def inventory(snap):
        _, _, cs, Ts, _ = snap
        return np.sum(Vs * (tc.eps * cs + Kq * tc.isotherm.q(cs * R * tc.T_inf, Ts)))

    ka = int(np.searchsorted(r.t, 1.0 * (1 - 1e-9)))
    taken = np.trapezoid(r.jm[ka:] @ r.dx, r.t[ka:])
    assert taken == pytest.approx(inventory(r.snapshots[t_end]) - inventory(r.snapshots[1.0]),
                                  rel=3e-3)
    _, _, cs, Ts, Tb = r.snapshots[t_end]
    q = tc.isotherm.q(cs * R * tc.T_inf, Ts)
    stored = (np.sum(Vs * tc.rho_s * (tc.cp_s + 4186 * q) * (Ts - tc.T_inf))
              + np.sum(Vb * tc.rho_sub * tc.cp_sub * (Tb - tc.T_inf)))
    to_air = np.trapezoid(r.jh @ r.dx, r.t)
    assert to_air + stored - r.E_cw[-1] == pytest.approx(r.E_released[-1], rel=3e-3)
    assert r.T_wall.max() > tc.T_inf + 5.0          # it did heat up
