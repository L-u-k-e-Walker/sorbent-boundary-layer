"""Validation of the non-isothermal water solver (sorbbl.thermal2d).

a. Heat-transfer similarity: steady heated wall (no sorption), local Nu_x vs
   the Pohlhausen solution at Pr = 0.71.
b. Isothermal limit: Henry isotherm with no heat of adsorption must reproduce
   the validated isothermal solver (sorbbl.conjugate2d).
c. Conservation: vapour taken up vs sorbent inventory; heat released vs heat
   carried away by the air + heat still stored (silica-like, adiabatic sheet).
d. Grid / time-step convergence of t50, t90 and the peak surface temperature.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from sorbbl import Case, Conjugate2D
from sorbbl import plotting as P
from sorbbl.blasius import theta_wall_gradient
from sorbbl.thermal2d import ThermalCase, ThermalConjugate2D
from sorbbl.water import M_W, R, SILICA_LIKE, HenryIsotherm

P.setup()
out = {}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))

# ---- a: Nusselt number over a heated wall --------------------------------
tc = ThermalCase(isotherm=HenryIsotherm("none", 0.0), heat=False, back="cooled",
                 T_back=308.15, T0=308.15)
s = ThermalConjugate2D(tc, nx=120, nyg=70)
r = s.run(4000.0)
n = -1
Nu = r.jh[n] * r.xc / (tc.lam_a * (r.T_wall[n] - tc.T_inf))
Rex = tc.U * r.xc / tc.nu
th0 = theta_wall_gradient(tc.Pr)
ratio = Nu / np.sqrt(Rex) / th0
ax = axs[0]
ax.plot(r.xc / tc.L, Nu / np.sqrt(Rex), color=P.RED, lw=2, label="2-D, heated wall (35 °C)")
ax.axhline(th0, color=P.TEXT2, lw=1)
ax.text(1.0, th0 - 0.004, f"similarity θ'(0; Pr = {tc.Pr:.2f}) = {th0:.4f}", ha="right", va="top",
        fontsize=8, color=P.TEXT2)
ax.set_xscale("log")
ax.set_xlim(1e-3, 1)
ax.set_ylim(0.2, 0.45)
ax.set_xlabel("x / L")
ax.set_ylabel(r"Nu$_x$ / Re$_x^{1/2}$")
ax.set_title("a. Heat side: local Nusselt number")
ax.legend(loc="upper right", fontsize=8)
out["nusselt"] = {"Pr": tc.Pr, "theta0_Pr": th0,
                  "ratio_mid": float(np.interp(0.5 * tc.L, r.xc, ratio)),
                  "wall_T_mid_C": float(np.interp(0.5 * tc.L, r.xc, r.T_wall[n]) - 273.15)}

# ---- b: isothermal limit --------------------------------------------------
tc0 = ThermalCase(heat=False, ts=0.0)
K = 1e4
H = (K - tc0.eps) / (tc0.rho_s / M_W * R * tc0.T_inf)
tcH = tc0.replace(isotherm=HenryIsotherm("henry", H))
lin = Case(U=tcH.U, L=tcH.L, nu=tcH.nu, Dg=tcH.Dg, Ls=tcH.Ls, K=K, Ds=tcH.Ps / K)
rt = ThermalConjugate2D(tcH, nx=100, nyg=60, nys=24, nsub=0).run(1500, rtol=1e-4)
rl = Conjugate2D(lin, nx=100, nyg=60, nys=24, ys_first=2e-3).run(1500, dt0=1e-4, per_doubling=60)
dev = max(abs(rt.t_at(l) / rl.t_at(l) - 1) for l in (0.1, 0.5, 0.9))
out["isothermal_limit_max_rel_dev_t10_t50_t90"] = dev
ax = axs[1]
ax.plot(rl.t[1:], rl.F[1:], color=P.BLUE, lw=5, alpha=0.35, label="isothermal solver (conjugate2d)")
ax.plot(rt.t[1:], rt.F[1:], color=P.TEXT, lw=1.6, label="water solver, Henry isotherm, no heat")
ax.set_xscale("log")
ax.set_xlim(0.5, 1500)
ax.set_ylim(0, 1.02)
ax.set_xlabel("time [s]")
ax.set_ylabel("fractional uptake F")
ax.set_title(f"b. Isothermal limit (max Δt/t = {dev:.0e})")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
P.save(fig, "thermal_validation.png")

# ---- c: conservation --------------------------------------------------------
# The sorbent energy equation is C_eff dT/dt = div(lam grad T) + Kq Q_st dq/dt with
# C_eff = rho_s (cp_s + c_w q).  Integrated over time and volume:
#   heat to air + C_eff (T - T_inf)|_end - sum (T - T_inf) c_w rho_s dq = heat released.
# The ledger (E_released, E_cw) and the time integral of the wall heat flux are
# trapezoid sums over the solver's steps, so closure should improve as O(dt^2), i.e.
# roughly in proportion to the step-control tolerance rtol.
# Vapour is balanced over [t_a, t_end] with t_a = 1 s: at t = 0 the step-change initial
# state puts c_inf against a dry sorbent across a 1 um cell, and a trapezoid through that
# artificial t = 0 flux would add a fixed ~0.16 % that has nothing to do with the solver.
tcs = ThermalCase(isotherm=SILICA_LIKE)
t_end = 3000.0
Kq = tcs.rho_s / M_W
cons = []
for rtol in (4e-2, 1e-2, 2.5e-3):
    s = ThermalConjugate2D(tcs)
    r = s.run(t_end, rtol=rtol, snapshot_times=[1.0, t_end])
    Vs = s.dx[:, None] * s.dys[None, :]
    Vb = s.dx[:, None] * s.dsub[None, :]

    def inventory(snap):
        _, _, cs_, Ts_, _ = snap
        return float(np.sum(Vs * (tcs.eps * cs_ + Kq * tcs.isotherm.q(cs_ * R * tcs.T_inf, Ts_))))
    ka = int(np.searchsorted(r.t, 1.0 * (1 - 1e-9)))
    taken = float(np.trapezoid(r.jm[ka:] @ r.dx, r.t[ka:]))
    inv_change = inventory(r.snapshots[t_end]) - inventory(r.snapshots[1.0])
    cg, Tg, cs, Ts, Tb = r.snapshots[t_end]
    q_field = tcs.isotherm.q(cs * R * tcs.T_inf, Ts)
    to_air = float(np.trapezoid(r.jh @ r.dx, r.t))
    stored = float(np.sum(Vs * tcs.rho_s * (tcs.cp_s + 4186 * q_field) * (Ts - tcs.T_inf))
                   + np.sum(Vb * tcs.rho_sub * tcs.cp_sub * (Tb - tcs.T_inf)))
    released = float(r.E_released[-1])
    cons.append({"rtol": rtol, "steps": len(r.t) - 1, "F_end": float(r.F[-1]),
                 "vapour_closure_1s_to_end": taken / inv_change,
                 "heat_released_J_per_m": released, "heat_to_air_J_per_m": to_air,
                 "heat_still_stored_J_per_m": stored,
                 "adsorbed_water_sensible_term_J_per_m": float(r.E_cw[-1]),
                 "energy_closure": (to_air + stored - r.E_cw[-1]) / released})
    print(cons[-1])
out["conservation_silica_adiabatic"] = cons

# ---- d: convergence ----------------------------------------------------------
conv = []
for g, rtol in (((70, 45, 16, 3), 2e-2), ((100, 60, 24, 4), 1e-2), ((150, 90, 36, 6), 2.5e-3)):
    rr = ThermalConjugate2D(tcs, nx=g[0], nyg=g[1], nys=g[2], nsub=g[3]).run(
        6000, rtol=rtol, F_stop=0.95)
    conv.append({"grid": f"{g[0]}x({g[1]}+{g[2]}+{g[3]})", "rtol": rtol,
                 "t50": rr.t_at(0.5), "t90": rr.t_at(0.9),
                 "Tsurf_max_C": float(np.max(rr.plate_avg(rr.T_wall)) - 273.15)})
    print(conv[-1])
ref = conv[-1]
for row in conv:
    row["max_rel_dev_t"] = max(abs(row[k] / ref[k] - 1) for k in ("t50", "t90"))
    row["dT_max_K"] = row["Tsurf_max_C"] - ref["Tsurf_max_C"]
out["convergence_silica_adiabatic"] = conv
(P.RES / "thermal_validation.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=2, default=float))
