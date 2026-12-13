"""The visual aid: the three layers between the bulk air and the sorbent
interior, drawn from a real 2-D simulation (Bi = 1, about a third loaded).

  1. sorbent bulk        - solid-phase diffusion (q, Ds), Ls = 200 um
  2. surface + boundary  - u -> 0 at the wall (no slip), v = 0 (impermeable):
     layer                 vapour crosses by molecular diffusion only;
                           the surface is in equilibrium with c_wall
  3. bulk air            - c = c_inf, u = U, mixed by convection

Vertical axis is piecewise-scaled (sorbent magnified ~15x relative to the
air layer) and labelled with real distances.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

from sorbbl import Case
from sorbbl import plotting as P
from sorbbl.blasius import fprime_of_eta
from sorbbl.runs import run_2d

P.setup()
c = Case().with_Bi(1.0)
t_snap = 45.0
r = run_2d(c, t_end=60.0, snapshot_times=[t_snap])
cg, ws = r.snapshots[t_snap]
n = int(np.argmin(np.abs(r.t - t_snap)))
g = r.grid
F_now = r.F[n]

# ---------------------------------------------------------------- mapping
H1 = 6.0e-3                     # top of the boundary-layer band [m]
Y_BL, Y_TOP = 2.0, 2.75         # display heights
Y_SUB = -1.22                   # bottom of substrate band


def Ymap(y):
    y = np.asarray(y, dtype=float)
    out = np.where(y < 0, y / c.Ls, np.where(y <= H1, Y_BL * y / H1,
                                             Y_BL + (Y_TOP - Y_BL) * (y - H1) / (g["Hg"] - H1)))
    return out


X0 = -0.10                       # upstream approach region

CM_AIR = LinearSegmentedColormap.from_list("air", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced"])
CM_SOR = LinearSegmentedColormap.from_list("sor", ["#ffffff", "#fde4d4", "#f8ad7c", "#f47230"])

fig = plt.figure(figsize=(17, 7.8))
axl = fig.add_axes([0.005, 0.13, 0.175, 0.79])
ax = fig.add_axes([0.225, 0.13, 0.455, 0.79], sharey=axl)
axp = fig.add_axes([0.725, 0.13, 0.17, 0.79], sharey=axl)

# ---------------------------------------------------------------- fields
xf = g["xf"] / c.L
pa = ax.pcolormesh(xf, Ymap(g["ygf"]), cg.T, cmap=CM_AIR, vmin=0, vmax=1, shading="flat",
                   rasterized=True)
ps = ax.pcolormesh(xf, -g["ysf"] / c.Ls, ws.T, cmap=CM_SOR, vmin=0, vmax=1, shading="flat",
                   rasterized=True)
ax.add_patch(Rectangle((X0, 0), -X0, Y_TOP, color=CM_AIR(1.0), lw=0))      # approach flow
ax.add_patch(Rectangle((0, Y_SUB), 1, -1 - Y_SUB, facecolor="#d9d9d9", edgecolor="#9a9a9a",
                       hatch="////", lw=0.8))
ax.text(0.5, (Y_SUB - 1) / 2, "impermeable substrate", ha="center", va="center", fontsize=9,
        color=P.TEXT, bbox=dict(boxstyle="round,pad=0.2", fc="#d9d9d9", ec="none"))
ax.plot([0, 1], [0, 0], color=P.TEXT, lw=2.2)
ax.plot([X0, 1], [Y_BL, Y_BL], color="white", lw=0.8, ls=(0, (6, 4)), alpha=0.9)

# boundary-layer edges (2-D data)
d99 = np.empty(len(r.xc))
for i in range(len(r.xc)):
    prof = np.concatenate([[0.0], (cg[i] - r.c_wall[n][i]) / (1 - r.c_wall[n][i])])
    yy = np.concatenate([[0.0], g["ygc"]])
    k = int(np.argmax(prof >= 0.99))
    d99[i] = np.interp(0.99, prof[k - 1:k + 1], yy[k - 1:k + 1])
film = c.Dg * (1 - r.c_wall[n]) / r.j[n]
m = r.xc > 0.004 * c.L
ax.plot(r.xc[m] / c.L, Ymap(d99[m]), color=P.TEXT, lw=1.6, ls=(0, (5, 3)))
ax.plot(r.xc[m] / c.L, Ymap(film[m]), color=P.TEXT, lw=1.2, ls=(0, (1.5, 2)))
def _lab(xfrac, arr, text, dy):
    k = int(np.argmin(np.abs(r.xc - xfrac * c.L)))
    ax.text(xfrac, Ymap(arr[k]) + dy, text, fontsize=8.5, color=P.TEXT, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


_lab(0.83, d99, "δ₉₉: air within 1 % of c∞ above this line", 0.04)
_lab(0.83, film, "equivalent stagnant film  Dg / k", 0.04)
ax.text(0.455, 0.05, "u = 0 at the wall", fontsize=8, color=P.TEXT, va="bottom",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

# velocity profiles (Blasius)
for xs_ in (0.12, 0.45, 0.88):
    x_m = xs_ * c.L
    ys = np.concatenate([np.linspace(0.15e-3, H1 * 0.97, 11), [8e-3, 11e-3]])
    u = fprime_of_eta(ys * np.sqrt(c.U / (c.nu * x_m)))
    scale = 0.085
    yy = np.linspace(0, H1, 120)
    uu = fprime_of_eta(yy * np.sqrt(c.U / (c.nu * x_m)))
    ax.plot(xs_ + scale * uu, Ymap(yy), color=P.TEXT, lw=1.1)
    ax.plot([xs_, xs_], [0, Y_TOP * 0.96], color=P.TEXT, lw=0.8)
    for yv, uv in zip(ys, u):
        if uv * scale < 0.004:
            continue
        ax.add_patch(FancyArrowPatch((xs_, Ymap(yv)), (xs_ + scale * uv, Ymap(yv)),
                                     arrowstyle="-|>", mutation_scale=7, color=P.TEXT, lw=0.9))
for yv in (0.5, 1.0, 1.5, 2.0, 2.4):
    ax.add_patch(FancyArrowPatch((X0 + 0.01, yv), (X0 + 0.01 + 0.085, yv), arrowstyle="-|>",
                                 mutation_scale=7, color=P.TEXT, lw=0.9))
ax.text(X0 + 0.005, 0.12, "U", fontsize=10, color=P.TEXT, fontweight="bold")
ax.text(X0 + 0.005, Y_BL + 0.03, "scale compressed above 6 mm", fontsize=7, color="white",
        va="bottom")

# layer descriptions in the left column, bracketed to their heights
axl.set_xlim(0, 1)
axl.axis("off")


def layer(y0, y1, num, title, body, col):
    axl.plot([0.985, 0.985], [y0 + 0.02, y1 - 0.02], color=col, lw=3, solid_capstyle="butt")
    yt = y1 - 0.06
    axl.text(0.06, yt, num, fontsize=12, fontweight="bold", color="white", ha="center",
             va="top", bbox=dict(boxstyle="circle,pad=0.22", fc=col, ec="none"))
    axl.text(0.14, yt + 0.005, title, fontsize=11, fontweight="bold", color=P.TEXT, va="top")
    axl.text(0.14, yt - 0.14, body, fontsize=8.6, color=P.TEXT, va="top", linespacing=1.4)


layer(Y_BL, Y_TOP, "3", "Bulk air",
      f"c = c∞, u = U ({c.U:g} m/s).\nConvection keeps it mixed:\nno gradient, no resistance.",
      "#1b64be")
layer(0.0, Y_BL, "2", "Surface +\nboundary layer",
      "\n\nNo slip (u → 0) and no flow\nthrough the wall (v = 0):\n"
      "vapour crosses the last few mm\nby molecular diffusion only.\n\n"
      "The sorbent surface is in\nequilibrium with c_wall,\nnot with c∞.\n\n"
      "Resistance ≈ 1/k = film / Dg",
      "#519ced")
layer(-1.0, 0.0, "1", "Sorbent bulk",
      "Adsorbate diffuses inward (Ds).\nSurface-to-mean drop sets the\n"
      "resistance ≈ Ls / (3 K Ds).", P.ORANGE)
axl.text(0.14, -1.12, "sorbent drawn ×15 taller than the air", fontsize=7.5, color=P.TEXT2,
         va="center")

# axes: real-distance ticks
yt_air = [0, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3]
yt_sor = [-200e-6, -100e-6]
ax.set_yticks(list(Ymap(np.array(yt_sor))) + list(Ymap(np.array(yt_air))) + [Ymap(10e-3)])
ax.set_yticklabels([f"−{abs(v)*1e6:.0f} µm" for v in yt_sor] + ["0"] +
                   [f"{v*1e3:.0f} mm" for v in yt_air[1:]] + ["10 mm"])
ax.set_xlim(X0, 1.0)
ax.set_ylim(Y_SUB, Y_TOP)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticklabels(["leading\nedge", "2 cm", "4 cm", "6 cm", "8 cm", "10 cm"])
ax.grid(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_visible(False)
ax.tick_params(length=0)
ax.set_title(f"2-D simulation, t = {r.t[n]:.0f} s after exposure ({F_now*100:.0f} % loaded), "
             f"Bi = {c.Bi:.0f}", loc="left")
fig.text(0.005, 0.99, "Three layers between moving air and the inside of a sorbent",
         fontsize=14, fontweight="bold", color=P.TEXT, va="top")

# colour bars
cax1 = fig.add_axes([0.245, 0.055, 0.2, 0.018])
cb1 = fig.colorbar(pa, cax=cax1, orientation="horizontal")
cb1.set_label("air: water-vapour concentration c / c∞", fontsize=8.5)
cax2 = fig.add_axes([0.49, 0.055, 0.2, 0.018])
cb2 = fig.colorbar(ps, cax=cax2, orientation="horizontal")
cb2.set_label("sorbent: loading q / (K c∞)  (equilibrium-equivalent)", fontsize=8.5)
for cb in (cb1, cb2):
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8)

# ---------------------------------------------------------------- profile
i = int(np.argmin(np.abs(r.xc - 0.5 * c.L)))
yg = np.concatenate([[0.0], g["ygc"]])
cgp = np.concatenate([[r.c_wall[n][i]], cg[i]])
ysd = np.concatenate([[0.0], -g["ysc"]])
wsp = np.concatenate([[r.w_surf[n][i]], ws[i]])
axp.plot(cgp, Ymap(yg), color=P.BLUE, lw=2.4, label="air  c / c∞")
axp.plot(wsp, Ymap(ysd), color=P.ORANGE, lw=2.4, label="sorbent  q / (K c∞)")
uu = fprime_of_eta(yg * np.sqrt(c.U / (c.nu * r.xc[i])))
axp.plot(uu, Ymap(yg), color=P.TEXT2, lw=1.4, ls=(0, (4, 2)), label="velocity  u / U")
axp.axhline(0, color=P.TEXT, lw=2.2)
axp.axhline(Y_BL, color=P.TEXT2, lw=0.8, ls=(0, (6, 4)))
axp.add_patch(Rectangle((0, Y_SUB), 1.6, -1 - Y_SUB, facecolor="#d9d9d9", edgecolor="#9a9a9a",
                        hatch="////", lw=0.8))
cw, wsur, wbar = r.c_wall[n][i], r.w_surf[n][i], r.w_col[n][i]
axp.plot([wbar, wbar], [-1, 0], color=P.ORANGE, lw=1, ls=(0, (2, 2)))
axp.text(wbar + 0.02, -0.93, f"mean q̄ = {wbar:.2f}", fontsize=8, color=P.TEXT2)
xb = 1.08


def bracket(y0, y1, text):
    axp.annotate("", xy=(xb, y0), xytext=(xb, y1),
                 arrowprops=dict(arrowstyle="<->", color=P.TEXT, lw=1.0, shrinkA=0, shrinkB=0))
    axp.text(xb + 0.05, 0.5 * (y0 + y1), text, fontsize=8.5, va="center", color=P.TEXT,
             linespacing=1.3)


Rg = 1.0 / c.k_avg
Rs = c.Ls / (3 * c.Ps)
Ri = 1.0 / (1.0 * 148.0)
bracket(0.0, Ymap(d99[i]), f"Δc_air = 1 − c_wall\n      = {1-cw:.2f}\nR_air ≈ 1/k\n      = {Rg:.0f} s/m")
axp.text(xb + 0.05, -0.06, f"R_interface = 1/(α·148 m/s)\n≈ {Ri*1e3:.0f} ms/m for α = 1 (negligible)",
         fontsize=7.5, va="top", color=P.TEXT2)
bracket(-1.0, -0.25, f"Δ_sorbent = q_s − q̄\n      = {wsur-wbar:.2f}\nR_sorbent ≈ Ls/(3 K Ds)\n      = {Rs:.0f} s/m")
axp.plot([cw], [0], "o", color=P.TEXT, ms=5, zorder=6)
axp.text(cw + 0.08, 0.035, f"c_wall = {cw:.2f}", fontsize=7.5, color=P.TEXT,
         va="bottom", ha="left")
axp.set_xlim(0, 1.95)
axp.set_xticks([0, 0.5, 1.0])
axp.set_xlabel("normalised value  (x = 5 cm)")
axp.tick_params(labelleft=False, length=0)
axp.grid(axis="y", visible=False)
axp.spines["left"].set_visible(False)
axp.legend(loc="upper left", fontsize=8, bbox_to_anchor=(0.0, 1.0), frameon=True,
           framealpha=0.9, edgecolor="none")
axp.set_title("Profile through the layers", loc="left")
P.save(fig, "three_layers.png")
print(f"F={F_now:.3f}, c_wall_mid={cw:.3f}, w_surf={wsur:.3f}, w_mean={wbar:.3f}, "
      f"d99_mid={d99[i]*1e3:.2f} mm, film_mid={film[i]*1e3:.2f} mm, Rg={Rg:.1f}, Rs={Rs:.1f}")
