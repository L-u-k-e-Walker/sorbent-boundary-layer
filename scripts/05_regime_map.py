"""Where is the bottleneck for a given coating?  Regime map in terms of
layer thickness Ls and the sorbent's permeance Ps = K Ds (relative to the
vapour diffusivity in air), using the exact slab result that the 2-D
simulations confirmed (scripts/02).  The 2-D points are overlaid.
"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from sorbbl import Case
from sorbbl import models as M
from sorbbl import plotting as P

P.setup()
base = Case()
Bi50 = float((P.RES / "Bi_equal_split.txt").read_text())

# diverging: air-limited (blue) <-> solid-limited (orange), neutral grey midpoint
CMAP = LinearSegmentedColormap.from_list(
    "split", ["#d95f22", "#f69155", "#fbc9a8", "#efefef", "#b6d5f8", "#519ced", "#1b64be"])

Ls = np.geomspace(5e-6, 5e-3, 220)
pr = np.geomspace(1e-4, 10.0, 220)           # Ps / Dg
LL, PP = np.meshgrid(Ls, pr)


_lb = np.linspace(-5, 6, 2201)
_sh = M.gas_share(10 ** _lb)


def share_grid(case):
    Bi = case.k_avg * LL / (PP * case.Dg)
    return np.interp(np.log10(Bi), _lb, _sh)


fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
S = share_grid(base)
pc = ax.pcolormesh(Ls * 1e6, pr, S, cmap=CMAP, vmin=0, vmax=1, shading="auto", rasterized=True)
ax.grid(False)
# iso-share lines are lines of constant Bi:  Ps/Dg = k_avg Ls / (Bi Dg)
for level, lw, txt in ((0.9, 1.0, "90 % air"), (0.5, 2.2, "50 / 50"), (0.1, 1.0, "10 % air")):
    Bi_l = float(np.interp(level, _sh[::-1], (10 ** _lb)[::-1]))
    line = base.k_avg * Ls / (Bi_l * base.Dg)
    ok = (line >= pr[0]) & (line <= pr[-1])
    ax.plot(Ls[ok] * 1e6, line[ok], color=P.TEXT, lw=lw)
    xl = 12.0 if level == 0.9 else 1500.0
    yl = base.k_avg * xl * 1e-6 / (Bi_l * base.Dg)
    ax.text(xl, yl * 1.25, txt, fontsize=8, color=P.TEXT, rotation=0, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
for U, ls in ((0.5, (0, (1, 1.5))), (10.0, (0, (5, 2)))):
    c = base.replace(U=U)
    Ls50 = Bi50 * pr * c.Dg / c.k_avg
    ok = (Ls50 >= Ls[0]) & (Ls50 <= Ls[-1])
    ax.plot(Ls50[ok] * 1e6, pr[ok], color=P.TEXT, lw=1.4, ls=ls,
            label=f"50/50 line if U = {U:g} m/s")

# 2-D simulation points (Ls = 200 um, Bi sweep)
rows = list(csv.DictReader(open(P.RES / "biot_sweep.csv")))
for row in rows:
    Ps = float(row["Ps"])
    sh = float(row["gas_share_tail_2d"])
    ax.scatter(base.Ls * 1e6, Ps / base.Dg, s=55, c=[CMAP(sh)], edgecolors=P.TEXT, linewidths=1.2,
               zorder=5)
ax.scatter([], [], s=55, c="white", edgecolors=P.TEXT, linewidths=1.2,
           label="2-D simulations (fill = simulated share)")

# illustrative property bands (order of magnitude, pore-diffusion estimates)
bands = [(0.05, 0.25, "macroporous coating: Ps ≈ ε·Dg/τ"),
         (0.002, 0.01, "mesoporous, Knudsen pores 2–10 nm")]
for lo, hi, lab in bands:
    ax.axhspan(lo, hi, xmin=0, xmax=1, facecolor="none", edgecolor=P.TEXT2, hatch="////",
               lw=0, alpha=0.5)
    ax.text(7, np.sqrt(lo * hi), lab, fontsize=8, color=P.TEXT, va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(Ls[0] * 1e6, Ls[-1] * 1e6)
ax.set_ylim(pr[0], pr[-1])
ax.set_xlabel("sorbent layer thickness Ls [µm]")
ax.set_ylabel("sorbent permeance  Ps / Dg = K·Ds / Dg")
ax.set_title(f"a. Air-side share of uptake time  (U = {base.U:g} m/s, L = {base.L*100:g} cm)")
ax.legend(loc="lower right", fontsize=8, framealpha=0.9, frameon=True, edgecolor="none")
cb = fig.colorbar(pc, ax=ax, pad=0.015)
cb.set_label("share of uptake time caused by the air boundary layer")
cb.outline.set_visible(False)

# ---- b: crossover thickness vs velocity ----------------------------------
ax = axs[1]
U = np.geomspace(0.2, 20, 100)
prs = (1e-3, 1e-2, 1e-1)
cols = P.ordinal_blues(len(prs))
table = []
for p_, col in zip(prs, cols):
    Ls50 = np.array([Bi50 * p_ * base.Dg / base.replace(U=u).k_avg for u in U])
    ax.plot(U, Ls50 * 1e6, color=col, lw=2)
    ax.text(U[-1] * 1.05, Ls50[-1] * 1e6, f"Ps/Dg = {p_:g}", fontsize=8, color=P.TEXT2,
            va="center")
    for u in (0.5, 1, 2, 5, 10):
        table.append({"Ps_over_Dg": p_, "U": u,
                      "Ls_equal_split_um": Bi50 * p_ * base.Dg / base.replace(U=u).k_avg * 1e6})
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.2, 60)
ax.set_xlabel("free-stream velocity U [m/s]")
ax.set_ylabel("crossover thickness Ls* [µm]")
ax.set_title("b. Thickness where air and sorbent resist equally")
ax.text(0.03, 0.04, "thicker than Ls*: sorbent-limited\nthinner than Ls*: boundary-layer-limited\n"
        f"Ls* = {Bi50:.2f}·(Ps/Dg)·(Dg/k_avg),  L = {base.L*100:g} cm",
        transform=ax.transAxes, fontsize=8, color=P.TEXT2, va="bottom")
fig.tight_layout()
P.save(fig, "regime_map.png")
(P.RES / "regime_crossover.json").write_text(json.dumps({"Bi_equal_split": Bi50, "table": table},
                                                        indent=2))

# interfacial (kinetic) resistance, Hertz-Knudsen, water at 25 C
R, T, Mw = 8.314, 298.15, 0.018015
vk = np.sqrt(R * T / (2 * np.pi * Mw))
hk = {"k_int_per_alpha_m_s": vk, "k_avg_air_m_s": base.k_avg,
      "alpha_for_equal_resistance": base.k_avg / vk}
(P.RES / "interface_kinetics.json").write_text(json.dumps(hk, indent=2))
print(hk)
