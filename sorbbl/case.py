"""Physical case definition and the dimensionless groups that govern it.

Everything is linear (Henry-law isotherm, isothermal, dilute vapour), so the
gas concentration is normalised by the free-stream value: c_inf = 1, and the
sorbent loading is carried as w = q / (K c_inf), the gas concentration that
would be in equilibrium with the local loading.  w = 1 means saturated.

Symbols
-------
U, L      free-stream velocity, plate length
nu, Dg    kinematic viscosity of air, vapour-air diffusivity  (Sc = nu/Dg)
Ls        sorbent layer thickness on an impermeable substrate
K         Henry partition coefficient  q[mol/m^3 sorbent] / c[mol/m^3 gas]
Ds        apparent diffusivity of the adsorbate inside the sorbent,
          on a total-loading basis (dq/dt = Ds d2q/dy2)
Ps = K*Ds "solid permeance": the sorbent's diffusive conductance expressed
          against a gas-phase concentration difference.  For a sorbent whose
          internal transport is pore diffusion, Ps ~ eps_p * D_pore and is
          independent of K.
k_int     interfacial (adsorption/desorption kinetics) transfer coefficient,
          infinite = local equilibrium at the surface
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .blasius import eta_at_theta, theta_wall_gradient


@dataclass(frozen=True)
class Case:
    U: float = 2.0            # m/s
    L: float = 0.10           # m
    nu: float = 1.56e-5       # m^2/s, air at 25 C
    Dg: float = 2.5e-5        # m^2/s, H2O-air at 25 C
    Ls: float = 200e-6        # m
    K: float = 1.0e4          # -
    Ds: float = 3.0e-10       # m^2/s
    k_int: float = np.inf     # m/s
    flow: str = "noslip"      # "noslip" (Blasius) | "slip" (uniform U, v = 0)

    # ---- groups -------------------------------------------------------
    @property
    def Sc(self) -> float:
        return self.nu / self.Dg

    @property
    def Re_L(self) -> float:
        return self.U * self.L / self.nu

    @property
    def Ps(self) -> float:
        return self.K * self.Ds

    @property
    def theta0(self) -> float:
        """Similarity wall gradient; Sh_x = theta0 * Re_x^(1/2)."""
        return theta_wall_gradient(self.Sc, self.flow)

    def k_local(self, x):
        """Local gas-side coefficient for a uniform wall concentration [m/s]."""
        x = np.asarray(x, dtype=float)
        return self.Dg * self.theta0 * np.sqrt(self.U / (self.nu * x))

    @property
    def k_avg(self) -> float:
        """Plate-averaged gas-side coefficient (= 2 k_local(L))."""
        return 2.0 * self.Dg * self.theta0 * np.sqrt(self.U / (self.nu * self.L))

    @property
    def Sh_avg(self) -> float:
        return self.k_avg * self.L / self.Dg

    def film_thickness(self, x):
        """Equivalent stagnant-film (Nernst) thickness Dg / k(x) [m]."""
        return self.Dg / self.k_local(x)

    def delta99_c(self, x):
        """99 % concentration boundary-layer thickness [m]."""
        x = np.asarray(x, dtype=float)
        return eta_at_theta(0.99, self.Sc, self.flow) * np.sqrt(self.nu * x / self.U)

    @property
    def Bi(self) -> float:
        """Mass Biot number: solid resistance / gas-film resistance,
        Bi = k_avg Ls / (K Ds) = (Ls / film) * (Dg / Ps)."""
        return self.k_avg * self.Ls / self.Ps

    @property
    def t_solid(self) -> float:
        """Solid diffusion time Ls^2 / Ds [s]."""
        return self.Ls ** 2 / self.Ds

    @property
    def t_gas(self) -> float:
        """Film-limited capacity time K Ls / k_avg [s]."""
        return self.K * self.Ls / self.k_avg

    @property
    def t_ldf_series(self) -> float:
        """1/k_ov of the LDF with film and solid resistances in series [s]."""
        return self.t_gas + self.t_solid / 3.0

    def with_Bi(self, Bi: float) -> "Case":
        """Same flow and sorbent capacity, Ds chosen to give the requested Bi."""
        return replace(self, Ds=self.k_avg * self.Ls / (self.K * Bi))

    def replace(self, **kw) -> "Case":
        return replace(self, **kw)

    def summary(self) -> dict:
        return dict(U=self.U, L=self.L, nu=self.nu, Dg=self.Dg, Ls=self.Ls, K=self.K,
                    Ds=self.Ds, Ps=self.Ps, k_int=self.k_int, flow=self.flow,
                    Sc=self.Sc, Re_L=self.Re_L, theta0=self.theta0,
                    k_avg=self.k_avg, Sh_avg=self.Sh_avg, Bi=self.Bi,
                    film_mid=float(self.film_thickness(self.L / 2)),
                    delta99_mid=float(self.delta99_c(self.L / 2)),
                    t_solid=self.t_solid, t_gas=self.t_gas)
