"""Validation of the 2-D solver.

1. Blasius constants and the Pohlhausen wall gradient.
2. Steady gas phase over a perfect-sink wall: local Sh_x vs the exact
   similarity solution, no-slip and slip, with and without axial diffusion.
3. Solid-limited limit (Bi = 1000): 2-D uptake vs the exact slab series.
4. Grid / time-step convergence of t10, t50, t90 for Bi = 0.1, 1, 10.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from sorbbl import Case, Conjugate2D
from sorbbl import models as M
from sorbbl import plotting as P
from sorbbl.blasius import blasius, eta_at_theta
from sorbbl.runs import run_2d, t_end_for, tail_time_constant

P.setup()
base = Case()
out = {"case": {k: float(v) if not isinstance(v, str) else v for k, v in base.summary().items()}}

# 1 ------------------------------------------------------------------------
t = blasius()
out["blasius_fpp0"] = t.fpp0
out["blasius_beta"] = t.beta
out["pohlhausen_theta0_Sc"] = {"Sc": base.Sc, "noslip": base.theta0,
                               "slip": base.replace(flow="slip").theta0,
                               "approx_0.332Sc^1/3": 0.332 * base.Sc ** (1 / 3)}
out["eta99_conc_noslip"] = eta_at_theta(0.99, base.Sc)

# 2 ------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
ax = axs[0]
sh = {}
for flow, col in (("noslip", P.BLUE), ("slip", P.ORANGE)):
    c = base.replace(flow=flow)
    for gx, ls in ((True, "-"), (False, (0, (2, 2)))):
        s = Conjugate2D(c, nx=200, nyg=100, gas_x_diffusion=gx)
        Sh, _ = s.steady_sink()
        Rex = c.U * s.xc / c.nu
        ax.plot(s.xc / c.L, Sh / np.sqrt(Rex), color=col, ls=ls, lw=2,
                label=f"{'no-slip' if flow == 'noslip' else 'slip'}, 2-D, "
                      f"{'with' if gx else 'without'} axial diffusion")
        kavg = (Sh * c.Dg / s.xc) @ s.dx / c.L
        mid = np.interp(0.5 * c.L, s.xc, Sh / (c.theta0 * np.sqrt(Rex)))
        sh[f"{flow}_xdiff{gx}"] = {"kavg_over_theory": kavg / c.k_avg, "Sh_ratio_mid": mid}
    ax.axhline(c.theta0, color=P.TEXT2, lw=1, zorder=0)
    ax.text(1.0, c.theta0, f"similarity θ'(0) = {c.theta0:.4f}", ha="right", va="bottom",
            color=P.TEXT2, fontsize=8)
out["steady_sink"] = sh
ax.set_xscale("log")
ax.set_xlabel("x / L")
ax.set_ylabel(r"Sh$_x$ / Re$_x^{1/2}$")
ax.set_title("a. Gas side: local Sh over a perfect-sink wall")
ax.set_ylim(0.2, 0.6)
ax.set_xlim(1e-3, 1)
ax.legend(loc="center right", fontsize=8)

# 3 ------------------------------------------------------------------------
ax = axs[1]
c = base.with_Bi(1000.0)
r = run_2d(c)
tau = c.Ds * r.t / c.Ls ** 2
Fex = M.slab_solid_only(c, r.t[1:])
err = np.max(np.abs(r.F[1:] - Fex))
out["solid_limit_Bi1000_max_abs_err_F"] = float(err)
ax.plot(tau[1:], Fex, color=P.BLUE, lw=5, alpha=0.35, label="exact slab series (Bi → ∞)")
ax.plot(tau[1:], r.F[1:], color=P.TEXT, lw=1.6, label="2-D conjugate, Bi = 1000")
ax.set_xscale("log")
ax.set_xlabel(r"D$_s$ t / L$_s^2$")
ax.set_ylabel("mean fractional uptake F")
ax.set_title("b. Solid side: diffusion-limited uptake (Bi = 1000)")
ax.text(0.03, 0.62, f"max |ΔF| = {err:.1e}", transform=ax.transAxes, color=P.TEXT2)
ax.legend(loc="upper left")
ax.set_xlim(1e-6, 3)
P.save(fig, "validation.png")

# 4 ------------------------------------------------------------------------
conv = {}
for Bi in (0.1, 1.0, 10.0):
    c = base.with_Bi(Bi)
    rows = []
    for nx, nyg, nys, pd in ((100, 60, 40, 12), (160, 80, 50, 30), (320, 120, 80, 48)):
        s = Conjugate2D(c, nx=nx, nyg=nyg, nys=nys)
        rr = s.run(t_end_for(c), dt0=1e-4, per_doubling=pd)
        rows.append({"grid": f"{nx}x({nyg}+{nys})", "steps_per_doubling": pd,
                     "t10": rr.t_at(0.1), "t50": rr.t_at(0.5), "t90": rr.t_at(0.9),
                     "tau_tail": tail_time_constant(rr)})
    ref = rows[-1]
    for row in rows:
        row["max_rel_dev_vs_finest"] = max(abs(row[k] / ref[k] - 1)
                                           for k in ("t10", "t50", "t90", "tau_tail"))
    conv[f"Bi={Bi}"] = rows
    print(Bi, [round(r_["max_rel_dev_vs_finest"], 5) for r_ in rows])
out["convergence"] = conv

(P.RES / "validation.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=2, default=float)[:2500])
