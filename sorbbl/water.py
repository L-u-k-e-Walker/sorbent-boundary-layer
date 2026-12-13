"""Water vapour properties and water-sorption isotherms.

Isotherms are written in Dubinin-Astakhov (Polanyi potential) form,

    A = R T ln(p_sat(T) / p)                adsorption potential [J/mol]
    q = q_m exp(-(A / E)^n)                 loading [kg water / kg dry sorbent]

which makes the temperature dependence and the heat of adsorption mutually
consistent: at constant loading A is constant, so Clausius-Clapeyron gives

    Q_st(q, T) = R T^2 dln(p_sat)/dT + A(q)  =  latent heat + adsorption potential.

n ~ 1 gives a gradual (silica-gel-like) isotherm; large n gives an S-shaped
step at RH_step = exp(-E / R T) (MOF-like, e.g. Al-fumarate / MOF-801 class).
The parameter sets below are ILLUSTRATIVE shapes, not fits to a specific
material; swap in fitted q_m, E, n for a real sorbent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R = 8.314462618        # J/mol/K
M_W = 0.018015         # kg/mol


# ---------------------------------------------------------------- saturation
def _buck(Tc):
    return (18.678 - Tc / 234.5) * (Tc / (257.14 + Tc))


def p_sat(T):
    """Saturation pressure of water [Pa], Buck (1981/1996), T in K (0-100 C)."""
    Tc = np.asarray(T, dtype=float) - 273.15
    return 611.21 * np.exp(_buck(Tc))


def dlnpsat_dT(T):
    Tc = np.asarray(T, dtype=float) - 273.15
    d = 257.14 + Tc
    return (-1.0 / 234.5) * Tc / d + (18.678 - Tc / 234.5) * 257.14 / d ** 2


def latent_heat_molar(T):
    """Clausius-Clapeyron latent heat consistent with p_sat [J/mol] (~44.0 kJ/mol at 25 C)."""
    T = np.asarray(T, dtype=float)
    return R * T ** 2 * dlnpsat_dT(T)


def rh(p, T):
    return np.asarray(p) / p_sat(T)


def air_properties(T):
    """Dry-air properties at 1 atm for ThermalCase (power-law fits about 25 C, good to
    ~1 % over 10-80 C): nu, Dg (water in air), rho_a, lam_a; cp_a held at 1006."""
    r = float(T) / 298.15
    return dict(nu=1.56e-5 * r ** 1.75, Dg=2.5e-5 * r ** 1.75, rho_a=1.184 / r,
                lam_a=0.0262 * r ** 0.8)


# ---------------------------------------------------------------- isotherms
@dataclass(frozen=True)
class DAIsotherm:
    name: str
    q_m: float            # kg/kg
    E: float              # J/mol
    n: float
    p_floor: float = 1.0  # Pa; Henry-law (linear) continuation below this

    def _core(self, p, T):
        """q, dq/dp, dq/dT for p >= p_floor."""
        ps = p_sat(T)
        A = R * T * np.log(ps / p)
        A = np.maximum(A, 0.0)                       # p >= p_sat -> saturated, A = 0
        x = A / self.E
        q = self.q_m * np.exp(-x ** self.n)
        dq_dA = -q * (self.n / self.E) * np.where(x > 0, x ** (self.n - 1), 0.0)
        dA_dp = np.where(A > 0, -R * T / p, 0.0)
        dA_dT = np.where(A > 0, A / T + R * T * dlnpsat_dT(T), 0.0)
        return q, dq_dA * dA_dp, dq_dA * dA_dT

    def eval(self, p, T):
        """Return q, dq/dp [1/Pa], dq/dT [1/K] (arrays)."""
        p = np.asarray(p, dtype=float)
        T = np.asarray(T, dtype=float)
        p, T = np.broadcast_arrays(p, T)
        lo = p < self.p_floor
        pe = np.where(lo, self.p_floor, p)
        q, qp, qT = self._core(pe, T)
        s = np.where(lo, p / self.p_floor, 1.0)
        q_out = q * s
        qp_out = np.where(lo, q / self.p_floor, qp)
        qT_out = qT * s
        return q_out, qp_out, qT_out

    def q(self, p, T):
        return self.eval(p, T)[0]

    def p_eq(self, q, T):
        """Inverse isotherm: vapour pressure in equilibrium with loading q at T."""
        q = np.asarray(q, dtype=float)
        T = np.asarray(T, dtype=float)
        q, T = np.broadcast_arrays(q, T)
        qf = self._core(np.full_like(T, self.p_floor), T)[0]
        out = np.empty_like(q)
        hi = q > qf
        qq = np.clip(q[hi], 1e-300, self.q_m * (1 - 1e-15))
        A = self.E * np.log(self.q_m / qq) ** (1.0 / self.n)
        out[hi] = p_sat(T[hi]) * np.exp(-A / (R * T[hi]))
        out[~hi] = self.p_floor * q[~hi] / np.maximum(qf[~hi], 1e-300)
        return out

    def Qst(self, p, T):
        """Isosteric heat [J/mol] at local (p, T): latent heat + adsorption potential."""
        pe = np.maximum(np.asarray(p, dtype=float), self.p_floor)
        A = np.maximum(R * T * np.log(p_sat(T) / pe), 0.0)
        return latent_heat_molar(T) + A


@dataclass(frozen=True)
class HenryIsotherm:
    """Linear, temperature-independent q = H p (validation only; no heat effect)."""
    name: str
    H: float              # kg/kg per Pa

    def eval(self, p, T):
        p = np.asarray(p, dtype=float)
        p, T = np.broadcast_arrays(p, np.asarray(T, dtype=float))
        return self.H * p, np.full_like(p, self.H), np.zeros_like(p)

    def q(self, p, T):
        return self.eval(p, T)[0]

    def p_eq(self, q, T):
        return np.asarray(q, dtype=float) / self.H

    def Qst(self, p, T):
        return np.zeros_like(np.asarray(p, dtype=float))


# Illustrative shapes (see module docstring).  At 25 C:
#   silica-like:  q = 0.05 / 0.15 / 0.23 / 0.34 kg/kg at RH 0.1 / 0.3 / 0.5 / 0.8
#   step (MOF):   step at RH = 0.30, plateau ~0.34 kg/kg
SILICA_LIKE = DAIsotherm("silica-gel-like (gradual)", q_m=0.40, E=3000.0, n=1.1)
STEP_MOF = DAIsotherm("MOF-like step at RH 0.3", q_m=0.35,
                      E=-R * 298.15 * np.log(0.30), n=6.0)
