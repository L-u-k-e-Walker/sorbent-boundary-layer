"""sorbbl: conjugate boundary-layer / sorbent-diffusion simulations."""
from .case import Case
from .conjugate2d import Conjugate2D, Result

__all__ = ["Case", "Conjugate2D", "Result"]
