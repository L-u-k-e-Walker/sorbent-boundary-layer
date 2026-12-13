"""Reduced (lumped / 1-D) uptake models to compare with the 2-D conjugate
simulation.  All return the mean fractional uptake F(t) of the sorbent layer
after a step in gas concentration (linear isotherm).

ldf_solid      classic LDF, gas side ignored (surface in equilibrium with the
               bulk air):           dF/dt = (3 Ds/Ls^2) (1 - F)
ldf_series     LDF with the gas-film resistance added in series, film from the
               plate-averaged laminar coefficient:
               1/k_ov = Ls^2/(3 Ds) + K Ls / k_avg
slab_robin     exact 1-D diffusion in the layer with a uniform film
               coefficient k_avg (Crank, plane sheet with surface evaporation)
strip          exact 1-D slab at every x with the local similarity
               coefficient k(x) ~ x^-1/2, then averaged over the plate
               (no axial interaction between strips)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from .case import Case


def ldf_solid(case: Case, t):
    return 1.0 - np.exp(-3.0 * case.Ds * np.asarray(t) / case.Ls ** 2)


def ldf_series(case: Case, t):
    return 1.0 - np.exp(-np.asarray(t) / case.t_ldf_series)


@lru_cache(maxsize=4096)
def robin_eigenvalues(Bi: float, n: int = 400) -> np.ndarray:
    """Roots of  lam tan(lam) = Bi,  lam_k in ((k-1) pi, (k-1/2) pi)."""
    lam = np.empty(n)
    if np.isinf(Bi):
        return (np.arange(n) + 0.5) * np.pi
    for k in range(n):
        lo, hi = k * np.pi + 1e-14, (k + 0.5) * np.pi - 1e-14
        lam[k] = brentq(lambda l: l * np.sin(l) - Bi * np.cos(l), lo, hi, xtol=1e-15)
    return lam


def slab_uptake(Bi: float, tau, n: int = 400):
    """Mean uptake of a slab (impermeable back face) with a Robin surface
    condition, Bi = k L / (K Ds), tau = Ds t / L^2."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    lam = robin_eigenvalues(float(Bi), n)
    if np.isinf(Bi):
        coef = 2.0 / lam ** 2
    else:
        coef = 2.0 * Bi ** 2 / (lam ** 2 * (lam ** 2 + Bi ** 2 + Bi))
    F = 1.0 - np.exp(-np.outer(tau, lam ** 2)) @ coef
    # short-time limit where the truncated series is not converged:
    # semi-infinite solid behind a film (Carslaw & Jaeger)
    short = tau < 50.0 / lam[-1] ** 2
    if np.any(short):
        F[short] = _semi_infinite_uptake(Bi, tau[short])
    return F


def _semi_infinite_uptake(Bi, tau):
    from scipy.special import erfcx
    if np.isinf(Bi):
        return 2.0 * np.sqrt(tau / np.pi)
    h = Bi
    s = np.sqrt(tau)
    # M/(L K c) = (1/h)[ exp(h^2 tau) erfc(h sqrt(tau)) - 1 + 2 h sqrt(tau/pi) ]
    return (erfcx(h * s) - 1.0 + 2.0 * h * s / np.sqrt(np.pi)) / h


def slab_robin(case: Case, t, k: float | None = None):
    k = case.k_avg if k is None else k
    Bi = k * case.Ls / case.Ps
    if np.isfinite(case.k_int):          # interfacial resistance in series
        Bi = case.Ls / case.Ps / (1.0 / k + 1.0 / case.k_int)
    return slab_uptake(Bi, case.Ds * np.asarray(t) / case.Ls ** 2)


def slab_solid_only(case: Case, t):
    return slab_uptake(np.inf, case.Ds * np.asarray(t) / case.Ls ** 2)


def strip(case: Case, t, nq: int = 64):
    """Plate average of local 1-D slabs, k(x) from the similarity solution.
    x = L s^2 removes the x^-1/2 singularity at the leading edge."""
    s, w = np.polynomial.legendre.leggauss(nq)
    s = 0.5 * (s + 1.0)
    w = 0.5 * w
    x = case.L * s ** 2
    weights = 2.0 * s * w                     # dx/L = 2 s ds
    F = np.zeros(np.size(t))
    for xi, wi in zip(x, weights):
        F += wi * slab_robin(case, t, k=float(case.k_local(xi)))
    return F


def long_time_constant(Bi: float, Ls: float, Ds: float) -> float:
    """Slowest-mode time constant Ls^2 / (lam_1^2 Ds)."""
    lam1 = robin_eigenvalues(float(Bi), 1)[0]
    return Ls ** 2 / (lam1 ** 2 * Ds)


# Bi at which the air side and the sorbent contribute equally to the slowest-mode
# time constant: lam_1^2 = pi^2/8  ->  Bi = lam tan(lam), lam = pi / (2 sqrt 2)
BI_EQUAL_SPLIT = (np.pi / (2 * np.sqrt(2))) * np.tan(np.pi / (2 * np.sqrt(2)))   # 2.2414


def gas_share(Bi):
    """Share of the slowest-mode time constant caused by the gas side,
    1 - tau_solid_only / tau_total = 1 - (4/pi^2) lam_1^2."""
    Bi = np.atleast_1d(np.asarray(Bi, dtype=float))
    out = np.empty_like(Bi)
    for n, b in enumerate(Bi):
        lam1 = robin_eigenvalues(float(b), 1)[0]
        out[n] = 1.0 - lam1 ** 2 / (np.pi ** 2 / 4.0)
    return out
