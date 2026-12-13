"""Standard run settings shared by the study scripts."""
from __future__ import annotations

import numpy as np

from .case import Case
from .conjugate2d import Conjugate2D, Result

GRID = dict(nx=160, nyg=80, nys=50)     # converged to ~0.1 % in t50 (see 01_validation)
PER_DOUBLING = 30                       # BDF2 steps per doubling of dt; 12 biases the
                                        # late-time decay rate by ~1 %


def t_end_for(case: Case) -> float:
    """Long enough to reach > 99 % uptake."""
    return 8.0 * max(case.t_ldf_series, case.t_solid / 2.4)


def run_2d(case: Case, t_end: float | None = None, snapshot_times=(),
           per_doubling: int = PER_DOUBLING, **grid) -> Result:
    g = {**GRID, **grid}
    solver = Conjugate2D(case, **g)
    res = solver.run(t_end or t_end_for(case), dt0=1e-4, per_doubling=per_doubling,
                     snapshot_times=snapshot_times)
    res.solver = solver
    return res


def tail_time_constant(res: Result, lo: float = 0.90, hi: float = 0.995) -> float:
    """Fit 1 - F ~ exp(-t / tau) over the late part of the uptake curve."""
    m = (res.F > lo) & (res.F < hi)
    if m.sum() < 3:
        return np.nan
    slope = np.polyfit(res.t[m], np.log(1.0 - res.F[m]), 1)[0]
    return -1.0 / slope


def driving_force_split(res: Result):
    """Plate-averaged partition of the total driving force (1 - w_col) into
    the gas boundary layer (1 - c_wall), the interface (c_wall - w_surf) and
    the sorbent interior (w_surf - w_col).  Returns fractions (gas, int, solid)."""
    avg = res.plate_avg
    gas = avg(1.0 - res.c_wall)
    inter = avg(res.c_wall - res.w_surf)
    solid = avg(res.w_surf - res.w_col)
    tot = gas + inter + solid
    with np.errstate(invalid="ignore", divide="ignore"):
        return gas / tot, inter / tot, solid / tot
