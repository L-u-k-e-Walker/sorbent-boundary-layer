"""Non-isothermal 2-D conjugate heat and mass transfer for WATER sorption on a
coated flat plate.

Vapour variable.  At constant total pressure P the diffusion flux of a dilute vapour
is J = -c_tot D grad(y) = -(D / R T) grad(p_v), i.e. it is driven by the partial
pressure, not by the molar density p_v / R T (which would add a spurious flux down
the temperature gradient).  With constant air properties (c_tot = P / R T_inf) the
transported variable is therefore

    c = p_v / (R T_inf)          [mol/m3; equals the molar density at T_inf]

in the air AND in the pores, so p_v = c R T_inf everywhere and the interface carries
continuity of p_v.  Pore-gas storage eps*c is taken at T_inf too (it is ~1e-4 of
the adsorbed inventory).

Layers (y up):
  air        0 < y < Hg       vapour c and temperature T, advected by the Blasius
                              (or plug) flow, molecular diffusion / conduction
  sorbent  -Ls < y < 0        pore vapour c and temperature T; loading in local
                              equilibrium q = q*(p_v = c R T_inf, T)
                                d/dt[eps c + rho_s q / M_W] = div(Ps grad c)
                                C(q) dT/dt = div(lam_s grad T) + rho_s Q_st/M_W dq/dt
  substrate -Ls-ts < y < -Ls  temperature only (aluminium by default); back face
                              adiabatic (sheet coated on both sides) or held at T_inf
                              (cooled heat-exchanger wall)

Interface y = 0: continuity of vapour pressure and temperature and of their
fluxes.  Isosteric heat Q_st comes from the isotherm (latent heat + adsorption
potential).  Constant air properties, dilute vapour (no Stefan flow).

Discretisation as in conjugate2d (finite volumes, divergence-free face fluxes,
linear-upwind x-convection) with variable-step BDF2 under local error control.
The storage terms are nonlinear and are
solved by Newton iteration with a reused (chord) factorisation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .blasius import eta_at_theta, stream_function, theta_wall_gradient
from .conjugate2d import geometric_faces
from .water import M_W, R, SILICA_LIKE


@dataclass(frozen=True)
class ThermalCase:
    # flow / air (25 C, 1 atm)
    U: float = 2.0
    L: float = 0.10
    nu: float = 1.56e-5
    Dg: float = 2.5e-5
    rho_a: float = 1.184
    cp_a: float = 1006.0
    lam_a: float = 0.0262
    flow: str = "noslip"
    # inlet air state
    T_inf: float = 298.15
    p_inf: float = 0.5 * 3168.53           # Pa (50 % RH at 25 C)
    # sorbent coating
    Ls: float = 200e-6
    rho_s: float = 650.0                   # kg dry sorbent per m3 of coating
    eps: float = 0.4                       # vapour-accessible porosity
    Ps_factor: float = 0.1                 # Ps / Dg  (pore diffusion: eps/tau)
    cp_s: float = 900.0
    lam_s: float = 0.2
    isotherm: object = SILICA_LIKE
    heat: bool = True                      # False: no heat of adsorption (isothermal)
    # substrate
    ts: float = 100e-6
    rho_sub: float = 2700.0
    cp_sub: float = 900.0
    lam_sub: float = 205.0
    back: str = "adiabatic"                # "adiabatic" | "cooled" (back face held at T_back)
    T_back: float | None = None            # default T_inf
    # initial sorbent state (equilibrium at p0, T0); default dry at T_inf
    p0: float = 0.0
    T0: float | None = None

    def replace(self, **kw):
        return replace(self, **kw)

    @property
    def alpha_a(self):
        return self.lam_a / (self.rho_a * self.cp_a)

    @property
    def Sc(self):
        return self.nu / self.Dg

    @property
    def Pr(self):
        return self.nu / self.alpha_a

    @property
    def Le(self):
        return self.alpha_a / self.Dg

    @property
    def Ps(self):
        return self.Ps_factor * self.Dg

    @property
    def c_inf(self):
        return self.p_inf / (R * self.T_inf)

    @property
    def T_wall_back(self):
        return self.T_inf if self.T_back is None else self.T_back

    @property
    def T_init(self):
        return self.T_inf if self.T0 is None else self.T0

    @property
    def k_avg(self):
        return 2 * self.Dg * theta_wall_gradient(self.Sc, self.flow) * np.sqrt(self.U / (self.nu * self.L))

    @property
    def h_avg(self):
        return 2 * self.lam_a * theta_wall_gradient(self.Pr, self.flow) * np.sqrt(self.U / (self.nu * self.L))

    def lewis_slope(self, Qst: float) -> float:
        """Quasi-steady surface heat balance h (T_s - T_inf) = Q_st k (c_inf - c_s):
        dT_s / d(c_inf - c_s) = Q_st k / h   [K per mol/m3].  Local k/h is
        x-independent for similarity boundary layers."""
        return Qst * self.Dg * theta_wall_gradient(self.Sc, self.flow) / (
            self.lam_a * theta_wall_gradient(self.Pr, self.flow))

    def q_eq_inf(self):
        return float(self.isotherm.q(self.p_inf, self.T_inf))

    def q_init(self):
        return float(self.isotherm.q(self.p0, self.T_init))


@dataclass
class ThermalResult:
    case: ThermalCase
    t: np.ndarray
    qbar: np.ndarray              # mean loading kg/kg
    F: np.ndarray                 # (qbar - q0)/(q_eq_inf - q0)
    xc: np.ndarray
    dx: np.ndarray
    p_wall: np.ndarray            # (nt, nx) vapour pressure at y = 0 [Pa]
    T_wall: np.ndarray            # (nt, nx) K at y = 0
    q_surf: np.ndarray            # (nt, nx) loading at the surface
    q_col: np.ndarray             # (nt, nx) column-mean loading
    T_sorb: np.ndarray            # (nt, nx) column-mean sorbent temperature
    T_sub: np.ndarray             # (nt, nx) substrate temperature (mean)
    jm: np.ndarray                # (nt, nx) vapour flux into sorbent mol/m2/s
    jh: np.ndarray                # (nt, nx) heat flux sorbent -> air W/m2
    newton_its: np.ndarray
    E_released: np.ndarray = None  # cumulative heat of adsorption released, J per m span
    E_cw: np.ndarray = None        # cumulative sum (T - T_inf) c_w dm_ads, J per m span
    snapshots: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)

    def t_at(self, level):
        F = self.F
        k = np.searchsorted(F, level)
        if k == 0 or k >= len(F):
            return np.nan
        t0, t1 = max(self.t[k - 1], 1e-30), self.t[k]
        s = (level - F[k - 1]) / (F[k] - F[k - 1])
        return float(np.exp(np.log(t0) + s * (np.log(t1) - np.log(t0))))

    def plate_avg(self, a):
        return a @ self.dx / self.dx.sum()


class ThermalConjugate2D:
    def __init__(self, case: ThermalCase, nx=100, nyg=60, nys=24, nsub=4,
                 x_first=1e-4, yg_first=2e-6, ys_first=2e-3, Hg_factor=2.5):
        self.case = c = case
        self.nx, self.nyg, self.nys, self.nsub = nx, nyg, nys, nsub
        self.xf = geometric_faces(c.L, nx, x_first * c.L)
        self.xc = 0.5 * (self.xf[1:] + self.xf[:-1])
        self.dx = np.diff(self.xf)
        eta99 = max(eta_at_theta(0.99, c.Sc, c.flow), eta_at_theta(0.99, c.Pr, c.flow),
                    eta_at_theta(0.99, c.Sc, "slip"))
        self.Hg = Hg_factor * eta99 * np.sqrt(c.nu * c.L / c.U)
        self.ygf = geometric_faces(self.Hg, nyg, yg_first)
        self.ygc = 0.5 * (self.ygf[1:] + self.ygf[:-1])
        self.dyg = np.diff(self.ygf)
        self.ysf = geometric_faces(c.Ls, nys, ys_first * c.Ls)           # depth
        self.ysc = 0.5 * (self.ysf[1:] + self.ysf[:-1])
        self.dys = np.diff(self.ysf)
        self.dsub = np.full(nsub, c.ts / nsub) if nsub else np.zeros(0)

        NG, NS, NB = nx * nyg, nx * nys, nx * nsub
        self.NG, self.NS, self.NB = NG, NS, NB
        self.o_gc, self.o_gT = 0, NG
        self.o_sc, self.o_sT = 2 * NG, 2 * NG + NS
        self.o_bT = 2 * NG + 2 * NS
        self.N = 2 * NG + 2 * NS + NB

        X, Y = np.meshgrid(self.xf, self.ygf, indexing="ij")
        psi = stream_function(X, Y, c.U, c.nu, c.flow)
        self.Fx = psi[:, 1:] - psi[:, :-1]
        self.Fy = -(psi[1:, :] - psi[:-1, :])
        self.Fy[:, 0] = 0.0

        Vg = (self.dx[:, None] * self.dyg[None, :]).ravel()
        Vs = (self.dx[:, None] * self.dys[None, :]).ravel()
        Vb = (self.dx[:, None] * self.dsub[None, :]).ravel()
        self.Vg, self.Vs, self.Vb = Vg, Vs, Vb

        # interface conductances (per unit span)
        self.Gv = self.dx / (self.ygc[0] / c.Dg + self.ysc[0] / c.Ps)                  # m2/s
        self.Gh = self.dx / (self.ygc[0] / c.lam_a + self.ysc[0] / c.lam_s)            # W/K
        self.A, self.b = self._assemble()

    # ------------------------------------------------------------ indexing
    def gc(self, i, j): return self.o_gc + i * self.nyg + j
    def gT(self, i, j): return self.o_gT + i * self.nyg + j
    def sc(self, i, j): return self.o_sc + i * self.nys + j
    def sT(self, i, j): return self.o_sT + i * self.nys + j
    def bT(self, i, j): return self.o_bT + i * self.nsub + j

    # ------------------------------------------------------------ assembly
    def _assemble(self):
        c = self.case
        nx, nyg, nys, nsub = self.nx, self.nyg, self.nys, self.nsub
        rows, cols, vals = [], [], []
        b = np.zeros(self.N)

        def add(r, cc, v):
            r, cc, v = np.broadcast_arrays(np.asarray(r), np.asarray(cc), np.asarray(v, float))
            rows.append(r.ravel()); cols.append(cc.ravel()); vals.append(v.ravel())

        def couple(P, Q, a):
            add(P, P, a); add(P, Q, -a); add(Q, Q, a); add(Q, P, -a)

        jj = np.arange(nyg)
        ii = np.arange(nx)
        # gas: same advection, two diffusivities, two far-field values
        for idx, D, phi_inf in ((self.gc, c.Dg, c.c_inf), (self.gT, c.alpha_a, c.T_inf)):
            b[idx(0, jj)] += self.Fx[0, :] * phi_inf
            for k in range(1, nx + 1):
                F = self.Fx[k, :]
                U = idx(k - 1, jj)
                D_ = idx(k, jj) if k < nx else None
                if k >= 2:
                    gk = (self.xf[k] - self.xc[k - 1]) / (self.xc[k - 1] - self.xc[k - 2])
                    UU = idx(k - 2, jj)
                    add(U, U, F * (1 + gk)); add(U, UU, -F * gk)
                    if D_ is not None:
                        add(D_, U, -F * (1 + gk)); add(D_, UU, F * gk)
                else:
                    gk = (self.xf[1] - self.xc[0]) / self.xc[0]
                    add(U, U, F * (1 + gk)); b[U] += F * gk * phi_inf
                    if D_ is not None:
                        add(D_, U, -F * (1 + gk)); b[D_] += -F * gk * phi_inf
            a0 = D * self.dyg / self.xc[0]
            add(idx(0, jj), idx(0, jj), a0); b[idx(0, jj)] += a0 * phi_inf
            for k in range(1, nx):
                couple(idx(k - 1, jj), idx(k, jj), D * self.dyg / (self.xc[k] - self.xc[k - 1]))
            for m in range(1, nyg):
                F = self.Fy[:, m]
                h = self.ygc[m] - self.ygc[m - 1]
                Pe = np.abs(F / self.dx) * h / D
                wl = (self.ygc[m] - self.ygf[m]) / h
                a_lo = np.where(Pe < 2.0, wl, np.where(F > 0, 1.0, 0.0))
                a_up = 1.0 - a_lo
                lo, up = idx(ii, m - 1), idx(ii, m)
                add(lo, lo, F * a_lo); add(lo, up, F * a_up)
                add(up, lo, -F * a_lo); add(up, up, -F * a_up)
                couple(lo, up, D * self.dx / h)
            top = idx(ii, nyg - 1)
            Ft = self.Fy[:, nyg]
            add(top, top, np.where(Ft > 0, Ft, 0.0))
            b[top] += np.where(Ft < 0, -Ft, 0.0) * phi_inf
            at = D * self.dx / (self.Hg - self.ygc[-1])
            add(top, top, at); b[top] += at * phi_inf

        # interface: vapour (mol rows) and heat (gas T row in K m2/s, sorbent T row in W)
        g0c, s0c = self.gc(ii, 0), self.sc(ii, 0)
        couple(g0c, s0c, self.Gv)
        g0T, s0T = self.gT(ii, 0), self.sT(ii, 0)
        rc = c.rho_a * c.cp_a
        add(g0T, g0T, self.Gh / rc); add(g0T, s0T, -self.Gh / rc)
        add(s0T, s0T, self.Gh); add(s0T, g0T, -self.Gh)

        # sorbent: pore diffusion and conduction
        for j in range(nys - 1):
            hj = self.ysc[j + 1] - self.ysc[j]
            couple(self.sc(ii, j), self.sc(ii, j + 1), c.Ps * self.dx / hj)
            couple(self.sT(ii, j), self.sT(ii, j + 1), c.lam_s * self.dx / hj)
        for i in range(nx - 1):
            hx = self.xc[i + 1] - self.xc[i]
            js = np.arange(nys)
            couple(self.sc(i, js), self.sc(i + 1, js), c.Ps * self.dys / hx)
            couple(self.sT(i, js), self.sT(i + 1, js), c.lam_s * self.dys / hx)

        # substrate
        if nsub:
            last = nys - 1
            Gsb = self.dx / ((c.Ls - self.ysc[last]) / c.lam_s + 0.5 * self.dsub[0] / c.lam_sub)
            couple(self.sT(ii, last), self.bT(ii, 0), Gsb)
            for j in range(nsub - 1):
                couple(self.bT(ii, j), self.bT(ii, j + 1),
                       c.lam_sub * self.dx / (0.5 * (self.dsub[j] + self.dsub[j + 1])))
            for i in range(nx - 1):
                hx = self.xc[i + 1] - self.xc[i]
                jb = np.arange(nsub)
                couple(self.bT(i, jb), self.bT(i + 1, jb), c.lam_sub * self.dsub / hx)
            if c.back == "cooled":
                Gb = c.lam_sub * self.dx / (0.5 * self.dsub[-1])
                add(self.bT(ii, nsub - 1), self.bT(ii, nsub - 1), Gb)
                b[self.bT(ii, nsub - 1)] += Gb * c.T_wall_back
        elif c.back == "cooled":
            Gb = c.lam_s * self.dx / (c.Ls - self.ysc[-1])
            add(self.sT(ii, nys - 1), self.sT(ii, nys - 1), Gb)
            b[self.sT(ii, nys - 1)] += Gb * c.T_wall_back

        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(self.N, self.N))
        return A, b

    # ------------------------------------------------------------ state helpers
    def split(self, phi):
        nx = self.nx
        cg = phi[self.o_gc:self.o_gT].reshape(nx, self.nyg)
        Tg = phi[self.o_gT:self.o_sc].reshape(nx, self.nyg)
        cs = phi[self.o_sc:self.o_sT].reshape(nx, self.nys)
        Ts = phi[self.o_sT:self.o_bT].reshape(nx, self.nys)
        Tb = phi[self.o_bT:].reshape(nx, self.nsub)
        return cg, Tg, cs, Ts, Tb

    def loading(self, phi):
        cs = phi[self.o_sc:self.o_sT]
        Ts = phi[self.o_sT:self.o_bT]
        return self.case.isotherm.eval(cs * (R * self.case.T_inf), Ts), cs, Ts

    def diagnostics(self, phi):
        c = self.case
        cg, Tg, cs, Ts, Tb = self.split(phi)
        (q, _, _), _, _ = self.loading(phi)
        q = q.reshape(self.nx, self.nys)
        jm = self.Gv * (cg[:, 0] - cs[:, 0]) / self.dx
        jh = self.Gh * (Ts[:, 0] - Tg[:, 0]) / self.dx                  # sorbent -> air
        p_wall = (cg[:, 0] - jm * self.ygc[0] / c.Dg) * R * c.T_inf
        T_wall = Tg[:, 0] + jh * self.ygc[0] / c.lam_a
        q_surf = c.isotherm.q(p_wall, T_wall)
        q_col = q @ self.dys / c.Ls
        T_sorb = Ts @ self.dys / c.Ls
        T_sub = Tb.mean(axis=1) if self.nsub else T_sorb
        qbar = float(q_col @ self.dx / c.L)
        return qbar, p_wall, T_wall, q_surf, q_col, T_sorb, T_sub, jm, jh

    def initial_state(self):
        c = self.case
        T0 = c.T_init
        cp0 = c.p0 / (R * c.T_inf)
        return np.concatenate([np.full(self.NG, c.c_inf), np.full(self.NG, c.T_inf),
                               np.full(self.NS, cp0), np.full(self.NS, T0),
                               np.full(self.NB, T0)])

    # ------------------------------------------------------------ time stepping
    def _newton(self, phi, phi_nm1, q_n, q_nm1, dt, a0, a1, a2, guess, state,
                tol_c, tol_T, max_it):
        """Solve one implicit step.  Returns (x, iterations) or (None, its)."""
        c = self.case
        iso = c.isotherm
        Kq = c.rho_s / M_W
        Vg, Vs, Vb = self.Vg, self.Vs, self.Vb
        sl_gc = slice(self.o_gc, self.o_gT)
        sl_gT = slice(self.o_gT, self.o_sc)
        sl_sc = slice(self.o_sc, self.o_sT)
        sl_sT = slice(self.o_sT, self.o_bT)
        sl_bT = slice(self.o_bT, self.N)
        Csub = c.rho_sub * c.cp_sub
        q_inf = max(c.q_eq_inf(), c.q_init(), 1e-6)
        # residual scales (per row) so that one norm mixes mol and W sensibly
        scale = np.empty(self.N)
        scale[sl_gc] = Vg * c.c_inf / dt
        scale[sl_gT] = Vg * 1.0 / dt
        scale[sl_sc] = Vs * (c.eps * c.c_inf + Kq * q_inf) / dt
        scale[sl_sT] = Vs * c.rho_s * c.cp_s / dt
        scale[sl_bT] = Vb * Csub / dt

        def bd(now, n, nm1):
            return (a0 * now + a1 * n + a2 * nm1) / dt

        def residual(x):
            (q, qp, qT), cs, Ts = self.loading(x)
            Ceff = c.rho_s * (c.cp_s + 4186.0 * q)
            Qst = iso.Qst(cs * (R * c.T_inf), Ts) if c.heat else np.zeros_like(Ts)
            Rv = self.A @ x - self.b
            Rv[sl_gc] += Vg * bd(x[sl_gc], phi[sl_gc], phi_nm1[sl_gc])
            Rv[sl_gT] += Vg * bd(x[sl_gT], phi[sl_gT], phi_nm1[sl_gT])
            dq_dt = bd(q, q_n, q_nm1)
            Rv[sl_sc] += Vs * (c.eps * bd(x[sl_sc], phi[sl_sc], phi_nm1[sl_sc]) + Kq * dq_dt)
            Rv[sl_sT] += Vs * (Ceff * bd(x[sl_sT], phi[sl_sT], phi_nm1[sl_sT]) - Kq * Qst * dq_dt)
            Rv[sl_bT] += Vb * Csub * bd(x[sl_bT], phi[sl_bT], phi_nm1[sl_bT])
            return Rv, (q, qp, qT, cs, Ts, Ceff, Qst)

        def jacobian(aux):
            q, qp, qT, cs, Ts, Ceff, Qst = aux
            qc = qp * R * c.T_inf
            qTt = qT
            d = np.zeros(self.N)
            d[sl_gc] = Vg * a0 / dt
            d[sl_gT] = Vg * a0 / dt
            d[sl_sc] = Vs * (c.eps + Kq * qc) * a0 / dt
            d[sl_sT] = Vs * (Ceff - Kq * Qst * qTt) * a0 / dt
            d[sl_bT] = Vb * Csub * a0 / dt
            ii_sc = np.arange(self.o_sc, self.o_sT)
            ii_sT = np.arange(self.o_sT, self.o_bT)
            off = sp.csc_matrix((np.concatenate([Vs * Kq * qTt * a0 / dt,
                                                 -Vs * Kq * Qst * qc * a0 / dt]),
                                 (np.concatenate([ii_sc, ii_sT]), np.concatenate([ii_sT, ii_sc]))),
                                shape=(self.N, self.N))
            return splu((self.A + sp.diags(d) + off).tocsc())

        x = guess.copy()
        Rv, aux = residual(x)
        rn = np.max(np.abs(Rv / scale))
        key = (dt, a0)
        for it in range(max_it):
            if state.get("lu") is None or state.get("key") != key or it >= 2:
                state["lu"], state["key"] = jacobian(aux), key
            dxv = -state["lu"].solve(Rv)
            # backtracking line search on the scaled residual
            lam = 1.0
            for _ in range(12):
                xt = x + lam * dxv
                xt[sl_sc] = np.maximum(xt[sl_sc], 0.0)
                Rt, auxt = residual(xt)
                rt = np.max(np.abs(Rt / scale))
                if np.isfinite(rt) and (rt < (1 - 1e-4 * lam) * rn or rt < 1e-10):
                    break
                lam *= 0.5
            else:
                return None, it + 1
            step = xt - x
            x, Rv, aux, rn = xt, Rt, auxt, rt
            ec = np.max(np.abs(step[sl_gc])) + np.max(np.abs(step[sl_sc]))
            eT = max(np.max(np.abs(step[sl_gT])), np.max(np.abs(step[sl_sT])),
                     np.max(np.abs(step[sl_bT])) if self.NB else 0.0)
            if ec < tol_c * max(c.c_inf, 1e-12) and eT < tol_T:
                return x, it + 1
        return None, max_it

    def run(self, t_end, rtol=1e-2, dt0=1e-4, snapshot_times=(), F_stop=None,
            tol_c=1e-7, tol_T=1e-5, max_it=30, dt_max=None, verbose=False):
        """Variable-step BDF2 with local error control.

        After each step the converged state is compared with the linear-extrapolation
        predictor; the difference (~ x'' dt^2) is measured in the max norm with scales
        c_scale for air-side vapour (largest of p_inf, p0 and p*(q0, T_hottest), over
        R T_inf), T_scale = max(5 K, |T_inf - T0|, |T_back - T0|) for temperatures, and
        q_scale for loading, and must not exceed rtol.  Loading is measured as the
        depth-RMS over each sorbent column (max over x), so that sub-micron cells near
        the surface, which hold almost no water, do not dictate the step.  Pore vapour is
        left out of the norm: where q > 0 it is slaved to q and T through the isotherm,
        and where a cell has emptied it relaxes almost instantly (tiny eps storage),
        which BDF2 damps without needing to resolve it.

        Rejected steps are retried with a smaller dt; accepted steps set the next dt by
        dt * clip(0.9 sqrt(rtol / err), 0.5, 2), with no growth straight after a
        rejection.  Snapshot times and t_end are hit exactly.  rtol = 1e-2 keeps t50 and
        t90 within ~0.05 % of rtol = 2.5e-3 and resolves the abrupt end of desorption of
        each column on a step isotherm (no spurious p_wall < p_inf dips at mid-plate).
        """
        c = self.case
        phi = self.initial_state()
        q_now = self.loading(phi)[0][0]
        q0 = c.q_init()
        q_inf = c.q_eq_inf()
        q_scale = max(abs(q_inf), abs(q0), 1e-6)
        T_hot = max(c.T_inf, c.T_init, c.T_wall_back)
        p_hot = float(np.asarray(c.isotherm.p_eq(q0, T_hot))) if q0 > 0 else 0.0
        c_scale = max(c.p_inf, c.p0, p_hot) / (R * c.T_inf)
        T_scale = max(5.0, abs(c.T_inf - c.T_init), abs(c.T_wall_back - c.T_init))
        sc_vec = np.full(self.N, T_scale)
        sc_vec[self.o_gc:self.o_gT] = c_scale
        sc_vec[self.o_sc:self.o_sT] = np.inf        # pore vapour: slaved to q (in the norm)
        out_t, out, its = [0.0], [self.diagnostics(phi)], [0]
        snaps, want = {}, sorted(snapshot_times)
        t = 0.0
        phi_prev, q_prev, dt_prev = None, None, None
        state = {}
        n_rej = n_fail = 0
        Kq = c.rho_s / M_W
        E_rel, E_cw = [0.0], [0.0]

        def heat_terms(x):
            (q, _, _), cs, Ts = self.loading(x)
            Q = c.isotherm.Qst(cs * (R * c.T_inf), Ts) if c.heat else np.zeros_like(Ts)
            return q, Q, Ts
        hq, hQ, hT = heat_terms(phi)

        dt_prop = dt0
        just_rejected = False
        while t < t_end * (1 - 1e-12):
            dt = min(dt_prop, t_end - t)
            if dt_max is not None:
                dt = min(dt, dt_max)
            if want and want[0] > t * (1 + 1e-12):
                dt = min(dt, want[0] - t)
            if phi_prev is None:
                a0, a1, a2 = 1.0, -1.0, 0.0
                phi_nm1, q_nm1, guess = phi, q_now, phi.copy()
                w = None
            else:
                w = dt / dt_prev
                a0, a1, a2 = (1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w)
                phi_nm1, q_nm1 = phi_prev, q_prev
                guess = phi + w * (phi - phi_prev)
                guess[self.o_sc:self.o_sT] = np.maximum(guess[self.o_sc:self.o_sT], 0.0)
            x, it = self._newton(phi, phi_nm1, q_now, q_nm1, dt, a0, a1, a2, guess, state,
                                 tol_c, tol_T, max_it)
            if x is None and phi_prev is not None:          # retry from the old state
                x, it = self._newton(phi, phi_nm1, q_now, q_nm1, dt, a0, a1, a2, phi.copy(),
                                     state, tol_c, tol_T, max_it)
            if verbose >= 2:
                print(f"  try t={t:.5g} dt={dt:.3g} newton={'ok' if x is not None else 'FAIL'} its={it}")
            if x is None:
                n_fail += 1
                just_rejected = True
                dt_prop = 0.25 * dt
                if dt_prop < 1e-12:
                    raise RuntimeError(f"Newton failed down to dt = {dt:.3g} s at t = {t:.4g} s")
                continue
            q_new = self.loading(x)[0][0]
            fac = 2.0
            if w is not None and len(out_t) >= 3:
                pred = phi + w * (phi - phi_prev)
                q_pred = q_now + w * (q_now - q_prev)
                dq2 = ((q_new - q_pred).reshape(self.nx, self.nys) ** 2) @ self.dys / c.Ls
                err = max(np.max(np.abs(x - pred) / sc_vec), np.sqrt(np.max(dq2)) / q_scale)
                if verbose >= 2:
                    kk = int(np.argmax(np.abs(x - pred) / sc_vec))
                    print(f"     err={err:.3g} worst var idx {kk} (sc={self.o_sc}, sT={self.o_sT}, bT={self.o_bT})"
                          f" q-err={np.sqrt(np.max(dq2)) / q_scale:.3g}")
                if err > rtol:
                    n_rej += 1
                    just_rejected = True
                    dt_prop = dt * max(0.2, 0.9 * np.sqrt(rtol / err))
                    continue
                fac = min(1.0 if just_rejected else 2.0,
                          max(0.5, 0.9 * np.sqrt(rtol / max(err, 1e-14))))
                just_rejected = False
            # ---- accept
            nq, nQ, nT = heat_terms(x)
            dq = nq - hq
            E_rel.append(E_rel[-1] + float(np.sum(self.Vs * Kq * 0.5 * (hQ + nQ) * dq)))
            E_cw.append(E_cw[-1] + float(np.sum(self.Vs * c.rho_s * 4186.0
                                                * (0.5 * (hT + nT) - c.T_inf) * dq)))
            hq, hQ, hT = nq, nQ, nT
            phi_prev, q_prev = phi, q_now
            phi, q_now, dt_prev = x, q_new, dt
            t += dt
            dt_prop = dt * fac
            out_t.append(t)
            out.append(self.diagnostics(phi))
            its.append(it)
            while want and t >= want[0] * (1 - 1e-9):
                snaps[want.pop(0)] = self.split(phi)
            if verbose and len(out_t) % 50 == 0:
                print(f"t={t:.4g} dt={dt:.3g} qbar={out[-1][0]:.4f} its={it} rej={n_rej}")
            if F_stop is not None and q_inf != q0 and not want:
                if (out[-1][0] - q0) / (q_inf - q0) >= F_stop:
                    break
        self.n_rejected, self.n_newton_fail = n_rej, n_fail
        cols = list(zip(*out))
        qbar = np.array(cols[0])
        F = (qbar - q0) / (q_inf - q0) if q_inf != q0 else np.zeros_like(qbar)
        arr = [np.array(a) for a in cols[1:]]
        return ThermalResult(c, np.array(out_t), qbar, F, self.xc, self.dx, *arr,
                             newton_its=np.array(its), E_released=np.array(E_rel),
                             E_cw=np.array(E_cw), snapshots=snaps,
                             grid=dict(xf=self.xf, ygf=self.ygf, ygc=self.ygc, ysf=self.ysf,
                                       ysc=self.ysc, dsub=self.dsub, Hg=self.Hg))
