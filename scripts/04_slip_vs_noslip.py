"""Does the no-slip condition necessarily create a surface transport resistance?

Same plate, same free stream, same sorbent; the only change is the velocity
field: Blasius (no-slip) vs uniform plug flow (perfect slip, u = U to the
wall, v = 0).  The wall is impermeable in both, so the normal velocity is
zero at the surface either way.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from sorbbl import Case, Conjugate2D
from sorbbl import models as M
from sorbbl import plotting as P
from sorbbl.blasius import fprime_of_eta
from sorbbl.runs import run_2d, t_end_for

P.setup()
base = Case()
FLOWS = {"noslip": ("no-slip (Blasius)", P.BLUE), "slip": ("perfect slip (plug flow)", P.ORANGE)}

fig, axs = plt.subplots(1, 4, figsize=(16, 4.3), gridspec_kw=dict(width_ratios=[0.8, 0.8, 1.1, 1.2]))
out = {}
x_mid = 0.5 * base.L
sinks = {}
for flow, (lab, col) in FLOWS.items():
    c = base.replace(flow=flow)
    s = Conjugate2D(c, nx=200, nyg=100)
    Sh, cg = s.steady_sink()
    sinks[flow] = (c, s, Sh, cg)
    i = int(np.argmin(np.abs(s.xc - x_mid)))
    y = s.ygc
    eta = y * np.sqrt(c.U / (c.nu * s.xc[i]))
    u = fprime_of_eta(eta, flow)
    axs[0].plot(u, y * 1e3, color=col, lw=2, label=lab)
    axs[1].plot(cg[i], y * 1e3, color=col, lw=2, label=lab)
    film = c.Dg / (Sh[i] * c.Dg / s.xc[i])
    axs[1].axhline(film * 1e3, color=col, lw=1, ls=(0, (3, 2)))
    axs[1].text(0.03, film * 1e3, f"film {film*1e3:.2f} mm", color=col, fontsize=8, va="bottom")
    k = Sh * c.Dg / s.xc
    axs[2].plot(s.xc / c.L, k * 100, color=col, lw=2, label=f"{lab}, 2-D")
    xs = np.linspace(0.02, 1, 200) * c.L
    axs[2].plot(xs / c.L, c.k_local(xs) * 100, color=col, lw=1.2, ls=(0, (3, 2)))
    out[flow] = {"theta0": c.theta0, "k_avg_similarity": c.k_avg,
                 "k_avg_2d": float(k @ s.dx / c.L), "film_mid_mm": film * 1e3,
                 "Sh_avg_similarity": c.Sh_avg}

ax = axs[0]
ax.set_xlabel("u / U")
ax.set_ylabel("height above surface [mm]  (x = L/2)")
ax.set_ylim(0, 6)
ax.set_xlim(0, 1.05)
ax.set_title("a. Velocity")
ax.legend(loc="upper left", fontsize=8)
ax = axs[1]
ax.set_xlabel("c / c∞   (perfect-sink wall)")
ax.set_ylim(0, 6)
ax.set_xlim(0, 1.05)
ax.set_title("b. Vapour concentration")
ax = axs[2]
ax.set_ylim(0, 6)
ax.set_xlim(0, 1)
ax.set_xlabel("x / L")
ax.set_ylabel("local k [cm/s]")
ax.set_title("c. Air-side mass-transfer coefficient")
ax.plot([], [], color=P.TEXT2, lw=1.2, ls=(0, (3, 2)), label="similarity solution (under 2-D)")
ax.legend(loc="upper right", fontsize=8)
ratio = out["slip"]["k_avg_similarity"] / out["noslip"]["k_avg_similarity"]
ax.text(0.3, 0.55, f"k(slip) / k(no-slip) = √(Sc/π) / θ'(0) = {ratio:.2f}\n"
        "both finite: the wall is impermeable either way",
        transform=ax.transAxes, fontsize=8, color=P.TEXT2)
out["k_ratio_slip_over_noslip"] = ratio

# ---- uptake with the same sorbent under both flows -------------------------
ax = axs[3]
rows = []
for Bi_ns, lw in ((0.3, 2.2),):
    c_ns = base.with_Bi(Bi_ns)
    c_sl = c_ns.replace(flow="slip")
    r_ns = run_2d(c_ns, t_end=t_end_for(c_ns))
    r_sl = run_2d(c_sl, t_end=t_end_for(c_ns))
    tt = np.geomspace(1e-2, r_ns.t[-1], 800)
    ax.plot(tt, M.slab_solid_only(c_ns, tt), color=P.MODEL["solid_exact"], lw=1.6,
            ls=(0, (3, 2)), label="no air-side resistance at all")
    ax.plot(r_sl.t[1:], r_sl.F[1:], color=P.ORANGE, lw=lw, label="perfect slip")
    ax.plot(r_ns.t[1:], r_ns.F[1:], color=P.BLUE, lw=lw, label="no-slip")
    ax.set_title(f"d. Same sorbent (Bi = {Bi_ns:g} under no-slip)")
for Bi_ns in (0.1, 0.3, 1.0, 3.0, 10.0):
    c_ns = base.with_Bi(Bi_ns)
    c_sl = c_ns.replace(flow="slip")
    r_ns = run_2d(c_ns)
    r_sl = run_2d(c_sl, t_end=t_end_for(c_ns))
    tt = np.geomspace(1e-3, r_ns.t[-1], 4000)
    Fs = M.slab_solid_only(c_ns, tt)
    t50_nobl = float(np.interp(0.5, Fs, tt))
    rows.append({"Bi_noslip": Bi_ns, "Bi_slip": c_sl.Bi, "t50_noslip": r_ns.t_at(0.5),
                 "t50_slip": r_sl.t_at(0.5), "t50_no_air_resistance": t50_nobl})
out["uptake"] = rows
ax.set_xscale("log")
ax.set_xlim(0.1, None)
ax.set_ylim(0, 1.02)
ax.set_xlabel("time [s]")
ax.set_ylabel("mean fractional uptake F")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
P.save(fig, "slip_vs_noslip.png")
(P.RES / "slip_vs_noslip.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=2, default=float))
