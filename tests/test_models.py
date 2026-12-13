import numpy as np
import pytest

from sorbbl import Case
from sorbbl import models as M


def test_dirichlet_slab_series():
    tau = np.array([0.05, 0.2, 0.5, 1.0])
    n = np.arange(200)
    lam = (n + 0.5) * np.pi
    ref = 1 - (2 / lam ** 2) @ np.exp(-np.outer(lam ** 2, tau))
    assert M.slab_uptake(np.inf, tau) == pytest.approx(ref, abs=1e-10)


def test_small_bi_is_film_limited():
    Bi = 1e-3
    tau = np.array([10.0, 300.0, 1000.0])
    assert M.slab_uptake(Bi, tau) == pytest.approx(1 - np.exp(-Bi * tau), rel=2e-3)


@pytest.mark.parametrize("Bi", [0.1, 3.0, 100.0, np.inf])
def test_short_time_branch_is_continuous(Bi):
    lam_last = M.robin_eigenvalues(float(Bi), 400)[-1]
    t0 = 50.0 / lam_last ** 2
    lo, hi = M.slab_uptake(Bi, [t0 * 0.999, t0 * 1.001])
    assert lo == pytest.approx(hi, rel=5e-3)


def test_monotone_in_bi():
    tau = 0.3
    F = [M.slab_uptake(b, tau)[0] for b in (0.1, 1, 10, 100, np.inf)]
    assert np.all(np.diff(F) > 0)


def test_gas_share_limits_and_equal_split():
    assert M.gas_share(1e-4)[0] == pytest.approx(1.0, abs=1e-3)
    assert M.gas_share(1e5)[0] == pytest.approx(0.0, abs=1e-3)
    assert M.gas_share(M.BI_EQUAL_SPLIT)[0] == pytest.approx(0.5, abs=1e-9)


def test_case_groups():
    c = Case()
    assert c.Sc == pytest.approx(0.624)
    assert c.k_avg == pytest.approx(2 * c.k_local(c.L))
    c2 = c.with_Bi(3.0)
    assert c2.Bi == pytest.approx(3.0)
