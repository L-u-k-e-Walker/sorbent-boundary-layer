"""If diffusion inside the sorbent were infinitely fast, the sorbent would be
uniform and in equilibrium with the air touching it - but not with the bulk
air.  How thick is the air layer that separates the two?

Run with Bi = 1e-3 (Ds effectively infinite).  Measures, from the 2-D field:
  delta_99(x, t)  where (c - c_wall)/(c_inf - c_wall) = 0.99
  delta_f(x, t)   equivalent stagnant film  Dg (c_inf - c_wall) / flux
and compares them with the Pohlhausen similarity solution.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from sorbbl import Case
from sorbbl import plotting as P
from sorbbl.blasius import eta_at_theta, fprime_of_eta, theta_profile
from sorbbl.runs import run_2d

P.setup()
c = Case().with_Bi(1e-3)
snap_t = [-np.log(1 - F) * c.t_gas for F in (0.2, 0.5, 0.8)]
r = run_2d(c, t_end=-np.log(1 - 0.95) * c.t_gas, snapshot_times=snap_t)
g = r.grid
yc = g["ygc"]


def thickness(cg, cw):
    """delta_99 per x from a gas field."""
    out = np.empty(cg.shape[0])
    for i in range(cg.shape[0]):
        th = np.concatenate([[0.0], (cg[i] - cw[i]) / (1.0 - cw[i])])
        yy = np.concatenate([[0.0], yc])
        k = np.argmax(th >= 0.99)
        out[i] = np.interp(0.99, th[k - 1:k + 1], yy[k - 1:k + 1])
    return out


def nearest(t):
    return int(np.argmin(np.abs(r.t - t)))


summary = {"case": {k: (float(v) if not isinstance(v, str) else v) for k, v in c.summary().items()},
           "theory": {"eta99_conc": eta_at_theta(0.99, c.Sc), "theta0": c.theta0}}

fig = plt.figure(figsize=(14.5, 8.6))
gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1], hspace=0.45, wspace=0.42)

# ---- a: concentration field at F ~ 0.5 -----------------------------------
ax = fig.add_subplot(gs[0, :2])
tmid = snap_t[1]
cg, ws = r.snapshots[tmid]
n = nearest(tmid)
xx = g["xf"] / c.L
yy = g["ygf"] * 1e3
pc = ax.pcolormesh(xx, yy, cg.T, cmap=P.CMAP_C, vmin=0.0, vmax=1.0, shading="flat",
                   rasterized=True)
d99 = thickness(cg, r.c_wall[n])
df = c.Dg * (1 - r.c_wall[n]) / r.j[n]
ax.plot(r.xc / c.L, d99 * 1e3, color=P.TEXT, lw=2, label="δ₉₉  (2-D)")
ax.plot(r.xc / c.L, c.delta99_c(r.xc) * 1e3, color=P.TEXT, lw=1.2, ls=(0, (3, 2)),
        label="δ₉₉  similarity")
ax.plot(r.xc / c.L, df * 1e3, color=P.ORANGE, lw=2, label="film  Dg/k  (2-D)")
ax.plot(r.xc / c.L, c.film_thickness(r.xc) * 1e3, color=P.ORANGE, lw=1.2, ls=(0, (3, 2)),
        label="film  similarity")
ax.grid(False)
ax.set_ylim(0, 6.5)
ax.set_xlim(0, 1)
ax.set_xlabel("x / L   (L = 10 cm)")
ax.set_ylabel("height above sorbent surface [mm]")
ax.set_title(f"a. Air concentration c/c∞, t = {r.t[n]:.0f} s (sorbent {r.F[n]*100:.0f} % loaded), "
             f"U = {c.U:g} m/s, Ds → ∞")
ax.legend(loc="upper left", ncol=2, fontsize=8)
cb = fig.colorbar(pc, ax=ax, pad=0.015, fraction=0.025)
cb.set_label("c / c∞")
cb.outline.set_visible(False)

# ---- b: wall concentration = what the sorbent equilibrates with -------------
ax = fig.add_subplot(gs[0, 2])
cols = P.ordinal_blues(len(snap_t))
for tt, col in zip(snap_t, cols):
    k = nearest(tt)
    ax.plot(r.xc / c.L, r.c_wall[k], color=col, lw=2)
    ax.plot(r.xc / c.L, r.w_col[k], color=col, lw=5, alpha=0.25)
    ax.text(1.02, r.c_wall[k][-1], f"t={r.t[k]:.0f} s", fontsize=8, color=P.TEXT2, va="center")
ax.axhline(1.0, color=P.TEXT2, lw=1)
ax.text(0.02, 1.02, "bulk air c∞", fontsize=8, color=P.TEXT2, va="bottom")
ax.plot([], [], color=P.TEXT2, lw=2, label="air at the wall  c_wall/c∞")
ax.plot([], [], color=P.TEXT2, lw=5, alpha=0.25, label="sorbent  q/(K c∞)")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=8)
ax.set_xlim(0, 1.25)
ax.set_ylim(0, 1.1)
ax.set_xlabel("x / L")
ax.set_ylabel("equilibrium-equivalent concentration")
ax.set_title("b. Sorbent equilibrates with c_wall, not c∞")

# ---- c: profile collapse ---------------------------------------------------
ax = fig.add_subplot(gs[1, 0])
eta = np.linspace(0, 9, 300)
ax.plot(theta_profile(eta, c.Sc), eta, color=P.BLUE, lw=6, alpha=0.3,
        label="similarity θ(η)")
ax.plot(fprime_of_eta(eta), eta, color=P.ORANGE, lw=1.6, ls=(0, (3, 2)), label="velocity u/U")
for tt in snap_t:
    cg, _ = r.snapshots[tt]
    k = nearest(tt)
    for xf in (0.25, 0.5, 0.75):
        i = int(np.argmin(np.abs(r.xc - xf * c.L)))
        th = (cg[i] - r.c_wall[k][i]) / (1 - r.c_wall[k][i])
        et = yc * np.sqrt(c.U / (c.nu * r.xc[i]))
        ax.plot(th, et, color=P.TEXT, lw=0.8, alpha=0.6)
ax.plot([], [], color=P.TEXT, lw=0.8, label="2-D, 3 positions × 3 times")
ax.set_ylim(0, 9)
ax.set_xlim(0, 1.02)
ax.set_xlabel("θ = (c − c_wall)/(c∞ − c_wall)   or   u/U")
ax.set_ylabel(r"η = y (U / ν x)$^{1/2}$")
ax.set_title("c. Profiles in similarity coordinates")
ax.legend(loc="upper left", fontsize=8)

# ---- d: thickness vs x, all times -----------------------------------------
ax = fig.add_subplot(gs[1, 1])
xs = np.linspace(0.01, 1, 200) * c.L
ax.plot(xs / c.L, c.delta99_c(xs) * 1e3, color=P.TEXT, lw=1.2, ls=(0, (3, 2)))
ax.plot(xs / c.L, c.film_thickness(xs) * 1e3, color=P.ORANGE, lw=1.2, ls=(0, (3, 2)))
th_rows = []
for tt, col in zip(snap_t, cols):
    cg, _ = r.snapshots[tt]
    k = nearest(tt)
    d99 = thickness(cg, r.c_wall[k])
    df = c.Dg * (1 - r.c_wall[k]) / r.j[k]
    ax.plot(r.xc / c.L, d99 * 1e3, color=P.TEXT, lw=1.5, alpha=0.7)
    ax.plot(r.xc / c.L, df * 1e3, color=P.ORANGE, lw=1.5, alpha=0.7)
    i = int(np.argmin(np.abs(r.xc - 0.5 * c.L)))
    th_rows.append({"t": r.t[k], "F": r.F[k], "delta99_mid_mm": d99[i] * 1e3,
                    "film_mid_mm": df[i] * 1e3, "c_wall_mid": r.c_wall[k][i]})
ax.text(0.98, c.delta99_c(c.L) * 1e3 + 0.15, "δ₉₉", ha="right", color=P.TEXT, fontsize=9)
ax.text(0.98, c.film_thickness(c.L) * 1e3 + 0.15, "film Dg/k", ha="right", color=P.ORANGE,
        fontsize=9)
ax.set_xlim(0, 1)
ax.set_ylim(0, 5.5)
ax.set_xlabel("x / L")
ax.set_ylabel("thickness [mm]")
ax.set_title("d. Thickness along the plate")
ax.plot([], [], color=P.TEXT2, lw=1.5, label="2-D at t = 28, 87, 203 s")
ax.plot([], [], color=P.TEXT2, lw=1.2, ls=(0, (3, 2)), label="similarity (uniform wall)")
ax.legend(loc="upper left", fontsize=8)
summary["snapshots"] = th_rows

# ---- e: how fast the layer forms ------------------------------------------
ax = fig.add_subplot(gs[1, 2])
i = int(np.argmin(np.abs(r.xc - 0.5 * c.L)))
m = r.t > 0
dft = c.Dg * (1 - r.c_wall[m, i]) / r.j[m, i]
ax.plot(r.t[m], dft * 1e3, color=P.ORANGE, lw=2, label="2-D, x = L/2")
tt = np.geomspace(1e-4, 1, 100)
ax.plot(tt, np.sqrt(np.pi * c.Dg * tt) * 1e3, color=P.TEXT2, lw=1.2, ls=(0, (3, 2)),
        label="√(π Dg t)  (pure diffusion)")
ax.axhline(c.film_thickness(0.5 * c.L) * 1e3, color=P.TEXT2, lw=1)
ax.text(1.5e-4, c.film_thickness(0.5 * c.L) * 1e3 * 1.06, "steady similarity film",
        fontsize=8, color=P.TEXT2)
ax.axvline(0.5 * c.L / c.U, color=P.TEXT2, lw=0.8)
ax.text(0.5 * c.L / c.U * 1.15, 2.8, "t = x/U", fontsize=8, color=P.TEXT2)
ax.set_xscale("log")
ax.set_xlim(1e-4, r.t[-1])
ax.set_ylim(0, 3)
ax.set_xlabel("time after exposure [s]")
ax.set_ylabel("film thickness Dg/k at x = L/2 [mm]")
ax.set_title("e. Film at x = L/2 over time")
ax.legend(loc="lower right", fontsize=8)
k_ss = np.searchsorted(r.t, 1.0)
summary["film_mid_at_1s_mm"] = float(c.Dg * (1 - r.c_wall[k_ss, i]) / r.j[k_ss, i] * 1e3)

P.save(fig, "layer_thickness.png")

# design table: thicknesses vs U and x (air, Sc = 0.62)
table = []
for U in (0.5, 1.0, 2.0, 5.0):
    for x in (0.01, 0.05, 0.10, 0.20):
        cc = c.replace(U=U)
        table.append({"U_m_s": U, "x_m": x, "Re_x": U * x / c.nu,
                      "delta99_mm": float(cc.delta99_c(x)) * 1e3,
                      "film_mm": float(cc.film_thickness(x)) * 1e3,
                      "k_local_m_s": float(cc.k_local(x)),
                      "film_slip_mm": float(cc.replace(flow="slip").film_thickness(x)) * 1e3})
summary["design_table"] = table
(P.RES / "layer_thickness.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(th_rows, indent=1, default=float))
print("film at 1 s:", summary["film_mid_at_1s_mm"])
