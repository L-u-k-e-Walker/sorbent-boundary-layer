"""sorbbl: conjugate boundary-layer / sorbent-diffusion simulations."""
from .case import Case
from .conjugate2d import Conjugate2D, Result
from .thermal2d import ThermalCase, ThermalConjugate2D, ThermalResult

__all__ = ["Case", "Conjugate2D", "Result", "ThermalCase", "ThermalConjugate2D", "ThermalResult"]
