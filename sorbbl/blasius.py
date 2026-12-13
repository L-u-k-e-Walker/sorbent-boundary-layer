"""Laminar flat-plate boundary layer: Blasius velocity field and the
Pohlhausen similarity solution for a passive scalar (water vapour).

Similarity variable  eta = y * sqrt(U / (nu * x)),  stream function
psi = sqrt(nu * U * x) * f(eta), with  f''' + 0.5 f f'' = 0,
f(0) = f'(0) = 0,  f'(inf) = 1.

For a uniform wall concentration the scalar profile is
theta(eta) = (c - c_w) / (c_inf - c_w), with  theta'' + (Sc/2) f theta' = 0,
so  theta'(0) = 1 / int_0^inf exp(-(Sc/2) int_0^eta f) d eta  and the local
Sherwood number is  Sh_x = theta'(0) * Re_x^(1/2).

A "slip" (plug-flow) wall is the same problem with f(eta) = eta, which gives
theta'(0) = sqrt(Sc / pi), i.e. Sh_x = sqrt(Pe_x / pi).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import brentq

_ETA_SHOOT = 15.0  # f' is 1 to ~1e-30 well before this


@dataclass(frozen=True)
class BlasiusTable:
    fpp0: float          # f''(0) = 0.33206
    beta: float          # displacement constant: f -> eta - beta
    eta: np.ndarray
    f: np.ndarray
    fp: np.ndarray
    fpp: np.ndarray


def _rhs(_eta, y):
    f, fp, fpp = y
    return [fp, fpp, -0.5 * f * fpp]


@lru_cache(maxsize=1)
def blasius() -> BlasiusTable:
    """Solve the Blasius equation by shooting (cached)."""

    def miss(s):
        sol = solve_ivp(_rhs, (0.0, _ETA_SHOOT), [0.0, 0.0, s], rtol=1e-12, atol=1e-14)
        return sol.y[1, -1] - 1.0

    s = brentq(miss, 0.2, 0.5, xtol=1e-15)
    eta = np.linspace(0.0, _ETA_SHOOT, 6001)
    sol = solve_ivp(_rhs, (0.0, _ETA_SHOOT), [0.0, 0.0, s], t_eval=eta,
                    rtol=1e-12, atol=1e-14)
    f, fp, fpp = sol.y
    beta = eta[-1] - f[-1]
    return BlasiusTable(s, beta, eta, f, fp, fpp)


def f_of_eta(eta, flow: str = "noslip"):
    """Similarity stream function f(eta); linear asymptote past the table."""
    eta = np.asarray(eta, dtype=float)
    if flow == "slip":
        return eta.copy()
    t = blasius()
    out = np.interp(eta, t.eta, t.f)
    far = eta > t.eta[-1]
    out[far] = eta[far] - t.beta
    return out


def fprime_of_eta(eta, flow: str = "noslip"):
    """u / U as a function of eta."""
    eta = np.asarray(eta, dtype=float)
    if flow == "slip":
        return np.ones_like(eta)
    t = blasius()
    return np.interp(eta, t.eta, t.fp, right=1.0)


def stream_function(x, y, U: float, nu: float, flow: str = "noslip"):
    """psi(x, y) [m^2/s] for flow over a plate whose leading edge is x = 0.

    At x = 0 the Blasius psi tends to U*y (uniform approach flow).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x, y = np.broadcast_arrays(x, y)
    if flow == "slip":
        return U * y
    psi = U * y.astype(float).copy()
    pos = x > 0
    sx = np.sqrt(nu * U * x[pos])
    psi[pos] = sx * f_of_eta(y[pos] * np.sqrt(U / (nu * x[pos])))
    return psi


@lru_cache(maxsize=64)
def _scalar_profile(Sc: float, flow: str):
    eta = np.linspace(0.0, 60.0 / np.sqrt(max(Sc, 1e-3)), 20001)
    f = f_of_eta(eta, flow)
    F = cumulative_trapezoid(f, eta, initial=0.0)
    g = np.exp(-0.5 * Sc * F)
    G = cumulative_trapezoid(g, eta, initial=0.0)
    theta0 = 1.0 / G[-1]
    return eta, G * theta0, theta0


def theta_wall_gradient(Sc: float, flow: str = "noslip") -> float:
    """theta'(0): Sh_x = theta'(0) Re_x^(1/2) for a uniform wall concentration."""
    return _scalar_profile(float(Sc), flow)[2]


def theta_profile(eta, Sc: float, flow: str = "noslip"):
    """theta(eta) = (c - c_w)/(c_inf - c_w) for a uniform wall concentration."""
    e, th, _ = _scalar_profile(float(Sc), flow)
    return np.interp(eta, e, th, right=1.0)


def eta_at_theta(level: float, Sc: float, flow: str = "noslip") -> float:
    """eta where theta reaches `level` (e.g. 0.99 for the 99 % thickness)."""
    e, th, _ = _scalar_profile(float(Sc), flow)
    return float(np.interp(level, th, e))


def eta_velocity_99() -> float:
    t = blasius()
    return float(np.interp(0.99, t.fp, t.eta))
