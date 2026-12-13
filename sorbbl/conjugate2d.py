"""Transient 2-D conjugate mass transfer: laminar air flow over a flat plate
coated with a sorbent layer.

Domain (per unit span)
----------------------
gas    0 < x < L,  0 < y < Hg     advection by the Blasius (or plug) velocity
                                  field + molecular diffusion, transient
solid  0 < x < L, -Ls < y < 0     diffusion of adsorbate (apparent Ds), transient
                                  impermeable substrate at y = -Ls

Interface y = 0: flux continuity, and the surface loading is either in local
equilibrium with the gas touching it (k_int = inf) or set by a finite
interfacial rate  N = k_int (c_wall - w_surface).

Unknowns: gas c (normalised by c_inf) and solid w = q/(K c_inf).
Finite volumes on stretched grids; the velocity enters through face
volume fluxes taken from the stream function at the cell corners, so the
discrete flow field is exactly divergence-free.  x-convection is upwind
(second order, linear-upwind by default), y-convection hybrid central/
upwind, diffusion central.  Time: variable-step BDF2 with a direct sparse
LU factorisation per distinct step size.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.sparse.linalg import splu

from .blasius import stream_function
from .case import Case


# ---------------------------------------------------------------------------
# grids
# ---------------------------------------------------------------------------
def geometric_faces(total: float, n: int, first: float) -> np.ndarray:
    """n cells from 0 to `total`, first cell `first`, constant growth ratio."""
    if abs(first * n - total) <= 1e-12 * total:
        return np.linspace(0.0, total, n + 1)
    if first * n > total:
        raise ValueError("first cell too large for a growing grid")
    r = brentq(lambda r: first * (r ** n - 1.0) / (r - 1.0) - total, 1.0 + 1e-12, 3.0)
    faces = np.concatenate([[0.0], np.cumsum(first * r ** np.arange(n))])
    faces[-1] = total
    return faces


def time_schedule(t_end: float, dt0: float, per_doubling: int = 12) -> np.ndarray:
    """Step sizes: blocks of `per_doubling` equal steps, dt doubling per block."""
    dts, t, dt = [], 0.0, dt0
    while t < t_end * (1 - 1e-12):
        for _ in range(per_doubling):
            dts.append(dt)
            t += dt
            if t >= t_end * (1 - 1e-12):
                break
        dt *= 2.0
    return np.array(dts)


# ---------------------------------------------------------------------------
@dataclass
class Result:
    case: Case
    t: np.ndarray                 # (nt,)   time [s], t[0] = 0
    F: np.ndarray                 # (nt,)   mean fractional uptake of the sorbent
    xc: np.ndarray                # (nx,)   cell centres along the plate
    dx: np.ndarray
    j: np.ndarray                 # (nt,nx) local flux into sorbent / c_inf [m/s]
    c_wall: np.ndarray            # (nt,nx) gas concentration at y = 0+
    w_surf: np.ndarray            # (nt,nx) equilibrium-equivalent loading at y = 0-
    w_col: np.ndarray             # (nt,nx) column-mean loading
    snapshots: dict = field(default_factory=dict)   # t -> (c field, w field)
    grid: dict = field(default_factory=dict)

    def t_at(self, level: float) -> float:
        """Time to reach a fractional uptake `level` (log-linear interpolation)."""
        k = np.searchsorted(self.F, level)
        if k == 0 or k >= len(self.F):
            return np.nan
        t0, t1 = max(self.t[k - 1], 1e-30), self.t[k]
        f0, f1 = self.F[k - 1], self.F[k]
        s = (level - f0) / (f1 - f0)
        return float(np.exp(np.log(t0) + s * (np.log(t1) - np.log(t0))))

    def plate_avg(self, arr):
        return arr @ self.dx / self.dx.sum()


class Conjugate2D:
    def __init__(self, case: Case, nx: int = 200, nyg: int = 90, nys: int = 60,
                 x_first: float = 1e-4, yg_first: float = 2e-6, ys_first: float = 1e-3,
                 Hg_factor: float = 2.5, x_scheme: str = "upwind2",
                 solid_x_diffusion: bool = True, gas_x_diffusion: bool = True):
        self.case = c = case
        self.nx, self.nyg, self.nys = nx, nyg, nys
        self.x_scheme = x_scheme

        # --- grids -------------------------------------------------------
        self.xf = geometric_faces(c.L, nx, x_first * c.L)
        self.xc = 0.5 * (self.xf[1:] + self.xf[:-1])
        self.dx = np.diff(self.xf)
        # same gas grid height for slip and no-slip so the two compare cleanly
        d99 = max(c.replace(flow="noslip").delta99_c(c.L), c.replace(flow="slip").delta99_c(c.L))
        self.Hg = Hg_factor * float(d99)
        self.ygf = geometric_faces(self.Hg, nyg, yg_first)
        self.ygc = 0.5 * (self.ygf[1:] + self.ygf[:-1])
        self.dyg = np.diff(self.ygf)
        self.ysf = geometric_faces(c.Ls, nys, ys_first * c.Ls)    # depth below surface
        self.ysc = 0.5 * (self.ysf[1:] + self.ysf[:-1])
        self.dys = np.diff(self.ysf)

        self.NG = nx * nyg
        self.N = self.NG + nx * nys

        # --- discrete velocity field (face volume fluxes, m^2/s) -----------
        X, Y = np.meshgrid(self.xf, self.ygf, indexing="ij")
        psi = stream_function(X, Y, c.U, c.nu, c.flow)
        self.Fx = psi[:, 1:] - psi[:, :-1]            # (nx+1, nyg) through x = xf[k]
        self.Fy = -(psi[1:, :] - psi[:-1, :])         # (nx, nyg+1) through y = ygf[m]
        self.Fy[:, 0] = 0.0

        # --- interface conductance per cell [m^2/s per unit span] --------
        R = self.ygc[0] / c.Dg + 1.0 / c.k_int + self.ysc[0] / c.Ps
        self.a_int = self.dx / R

        self.V = np.concatenate([(self.dx[:, None] * self.dyg[None, :]).ravel(),
                                 (self.dx[:, None] * self.dys[None, :]).ravel()])
        self.gas_x_diffusion = gas_x_diffusion
        self.A, self.b = self._assemble(solid_x_diffusion)

    # ------------------------------------------------------------------
    def g(self, i, j):
        return i * self.nyg + j

    def s(self, i, j):
        return self.NG + i * self.nys + j

    def _assemble(self, solid_x_diffusion: bool):
        """Steady operator: V dphi/dt = -A phi + b."""
        c = self.case
        nx, nyg, nys = self.nx, self.nyg, self.nys
        rows, cols, vals = [], [], []
        b = np.zeros(self.N)

        def add(r, cc, v):
            r, cc, v = np.broadcast_arrays(np.asarray(r), np.asarray(cc), np.asarray(v, float))
            rows.append(r.ravel()); cols.append(cc.ravel()); vals.append(v.ravel())

        I, J = np.meshgrid(np.arange(nx), np.arange(nyg), indexing="ij")

        # ---- x convection ------------------------------------------------
        b[self.g(0, np.arange(nyg))] += self.Fx[0, :]                  # inlet, c = 1
        for k in range(1, nx + 1):                                     # face x = xf[k]
            F = self.Fx[k, :]
            jj = np.arange(nyg)
            U = self.g(k - 1, jj)
            D = self.g(k, jj) if k < nx else None
            if self.x_scheme == "upwind2":
                if k >= 2:
                    gk = (self.xf[k] - self.xc[k - 1]) / (self.xc[k - 1] - self.xc[k - 2])
                    UU = self.g(k - 2, jj)
                    uu_is_bc = False
                else:
                    gk = (self.xf[1] - self.xc[0]) / self.xc[0]
                    uu_is_bc = True
            else:
                gk, uu_is_bc = 0.0, True
            # face value = (1+gk) phi_U - gk phi_UU
            add(U, U, F * (1 + gk))
            if D is not None:
                add(D, U, -F * (1 + gk))
            if gk != 0.0:
                if uu_is_bc:          # phi_UU is the inlet value c = 1
                    b[U] += F * gk * 1.0
                    if D is not None:
                        b[D] += -F * gk * 1.0
                else:
                    add(U, UU, -F * gk)
                    if D is not None:
                        add(D, UU, F * gk)

        # ---- x diffusion ---------------------------------------------------
        a0 = c.Dg * self.dyg / self.xc[0] * self.gas_x_diffusion
        add(self.g(0, np.arange(nyg)), self.g(0, np.arange(nyg)), a0)
        b[self.g(0, np.arange(nyg))] += a0
        for k in range(1, nx if self.gas_x_diffusion else 1):
            a = c.Dg * self.dyg / (self.xc[k] - self.xc[k - 1])
            P, Q = self.g(k - 1, np.arange(nyg)), self.g(k, np.arange(nyg))
            add(P, P, a); add(P, Q, -a); add(Q, Q, a); add(Q, P, -a)

        # ---- y convection (hybrid) and diffusion, interior faces -----------
        for m in range(1, nyg):
            F = self.Fy[:, m]
            h = self.ygc[m] - self.ygc[m - 1]
            Pe = np.abs(F / self.dx) * h / c.Dg
            wl = (self.ygc[m] - self.ygf[m]) / h
            a_lo = np.where(Pe < 2.0, wl, np.where(F > 0, 1.0, 0.0))
            a_up = 1.0 - a_lo
            lo, up = self.g(np.arange(nx), m - 1), self.g(np.arange(nx), m)
            add(lo, lo, F * a_lo); add(lo, up, F * a_up)
            add(up, lo, -F * a_lo); add(up, up, -F * a_up)
            a = c.Dg * self.dx / h
            add(lo, lo, a); add(lo, up, -a); add(up, up, a); add(up, lo, -a)

        # ---- top boundary: c = 1 far field --------------------------------
        top = self.g(np.arange(nx), nyg - 1)
        Ft = self.Fy[:, nyg]
        add(top, top, np.where(Ft > 0, Ft, 0.0))
        b[top] += np.where(Ft < 0, -Ft, 0.0)
        at = c.Dg * self.dx / (self.Hg - self.ygc[-1])
        add(top, top, at)
        b[top] += at

        # ---- interface -----------------------------------------------------
        gi, si = self.g(np.arange(nx), 0), self.s(np.arange(nx), 0)
        a = self.a_int
        add(gi, gi, a); add(gi, si, -a)
        # solid rows are divided by K: storage V, conductances Ds-based
        add(si, si, a / c.K); add(si, gi, -a / c.K)

        # ---- solid diffusion ------------------------------------------------
        for j in range(nys - 1):
            a = c.Ds * self.dx / (self.ysc[j + 1] - self.ysc[j])
            P, Q = self.s(np.arange(nx), j), self.s(np.arange(nx), j + 1)
            add(P, P, a); add(P, Q, -a); add(Q, Q, a); add(Q, P, -a)
        if solid_x_diffusion:
            for i in range(nx - 1):
                a = c.Ds * self.dys / (self.xc[i + 1] - self.xc[i])
                P, Q = self.s(i, np.arange(nys)), self.s(i + 1, np.arange(nys))
                add(P, P, a); add(P, Q, -a); add(Q, Q, a); add(Q, P, -a)

        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(self.N, self.N))
        return A, b

    # ------------------------------------------------------------------
    def split(self, phi):
        cg = phi[: self.NG].reshape(self.nx, self.nyg)
        ws = phi[self.NG:].reshape(self.nx, self.nys)
        return cg, ws

    def diagnostics(self, phi):
        cg, ws = self.split(phi)
        N = self.a_int * (cg[:, 0] - ws[:, 0])
        j = N / self.dx
        c_wall = cg[:, 0] - j * self.ygc[0] / self.case.Dg
        w_surf = ws[:, 0] + j * self.ysc[0] / self.case.Ps
        w_col = ws @ self.dys / self.case.Ls
        F = float(w_col @ self.dx / self.case.L)
        return F, j, c_wall, w_surf, w_col

    def run(self, t_end: float, dt0: float = 1e-4, per_doubling: int = 12,
            snapshot_times=(), w0: float = 0.0, c0: float = 1.0) -> Result:
        """Step change: sorbent at loading w0, air at c0 = 1 from t = 0.

        Adsorption: w0 = 0.  (Desorption into clean air is the mirror image
        for a linear isotherm: c -> 1 - c, w -> 1 - w.)
        """
        phi = np.concatenate([np.full(self.NG, c0), np.full(self.N - self.NG, w0)])
        dts = time_schedule(t_end, dt0, per_doubling)
        Vd = self.V
        out_t, out = [0.0], [self.diagnostics(phi)]
        snaps, want = {}, sorted(snapshot_times)
        t, phi_prev, dt_prev = 0.0, None, None
        lu_cache = {}
        for n, dt in enumerate(dts):
            if phi_prev is None:
                coef, hist = 1.0, phi
            else:
                w = dt / dt_prev
                coef = (1 + 2 * w) / (1 + w)
                hist = (1 + w) * phi - (w * w / (1 + w)) * phi_prev
            key = (dt, coef)
            if key not in lu_cache:
                lu_cache.clear()
                M = (sp.diags(coef * Vd / dt) + self.A).tocsc()
                lu_cache[key] = splu(M)
            rhs = Vd / dt * hist + self.b
            new = lu_cache[key].solve(rhs)
            phi_prev, phi, dt_prev = phi, new, dt
            t += dt
            out_t.append(t)
            out.append(self.diagnostics(phi))
            while want and t >= want[0] * (1 - 1e-9):
                snaps[want.pop(0)] = tuple(a.copy() for a in self.split(phi))
        F, j, cw, wsur, wcol = (np.array(a) for a in zip(*out))
        return Result(self.case, np.array(out_t), F, self.xc, self.dx, j, cw, wsur, wcol,
                      snaps, grid=dict(xf=self.xf, ygf=self.ygf, ygc=self.ygc,
                                       ysf=self.ysf, ysc=self.ysc, Hg=self.Hg))

    # ------------------------------------------------------------------
    def steady_sink(self):
        """Gas only, wall held at c = 0 (perfect sink).  Returns local
        Sherwood number Sh_x = j x / Dg evaluated at the cell centres."""
        c = self.case
        NG = self.NG
        A = self.A[:NG, :NG].tolil()
        gi = self.g(np.arange(self.nx), 0)
        # replace interface conductance by gas half-cell conductance to c = 0
        a_old = self.a_int
        a_new = c.Dg * self.dx / self.ygc[0]
        for k in range(self.nx):
            A[gi[k], gi[k]] += a_new[k] - a_old[k]
        cg = splu(A.tocsc()).solve(self.b[:NG]).reshape(self.nx, self.nyg)
        j = a_new * cg[:, 0] / self.dx
        return self.xc * j / c.Dg, cg
