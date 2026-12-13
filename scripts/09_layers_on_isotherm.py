"""The profile through the layers for water vapour, projected onto the isotherm.

Top row (shared vertical axis = position through the layers, same piecewise scale
as figures/three_layers.png):
  a. vapour pressure: bulk air -> boundary layer -> coating surface -> pore vapour
  b. temperature through the same layers, down into the aluminium

Bottom row (sharing the horizontal axis of the panel above, so every value in the
profile drops straight down onto the equilibrium curve):
  c. isotherm q*(p) at the air temperature and at the surface temperature.  The gap
     between bulk air and the coating interior, p_inf - p*(q_mean, T_inf) (the LDF
     driving force written in pressure), splits into
        air boundary layer   p_inf  - p_wall
        heat of adsorption   p_wall - p*(q_s, T_inf)      (surface hotter than the air)
        sorbent              p*(q_s, T_inf) - p*(q_mean, T_inf)
  d. isobar q*(T) at the wall vapour pressure: how much loading the surface loses
     because it is hot.

One figure per isotherm shape (silica-like, MOF-like step), adiabatic sheet, at the
moment the coating is 25 % loaded.  Outputs figures/layers_on_isotherm_<iso>.png and
results/layers_on_isotherm.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle

from sorbbl import plotting as P
from sorbbl.blasius import fprime_of_eta
from sorbbl.thermal2d import ThermalCase, ThermalConjugate2D
from sorbbl.water import R, SILICA_LIKE, STEP_MOF

F_TARGET = 0.25
ISO = {"silica": SILICA_LIKE, "step": STEP_MOF}
ISO_TITLE = {"silica": "silica-gel-like coating (gradual isotherm)",
             "step": "MOF-like coating (isotherm step at RH 0.3)"}

H1 = 6.0e-3                     # top of the boundary-layer band [m]
Y_BL, Y_TOP = 2.0, 2.75
Y_SUB = -1.5                    # bottom of the aluminium band


def run(iso):
    case = ThermalCase(isotherm=ISO[iso])
    r1 = ThermalConjugate2D(case).run(8000.0, F_stop=F_TARGET + 0.05)
    t_snap = r1.t_at(F_TARGET)
    s = ThermalConjugate2D(case)
    r = s.run(t_snap, snapshot_times=[t_snap])
    return iso, (r, t_snap)


def make_ymap(c, Hg):
    def Ymap(y):
        y = np.asarray(y, dtype=float)
        sub = -1.0 + (y + c.Ls) / c.ts * (-Y_SUB - 1.0)
        sor = y / c.Ls
        bl = Y_BL * y / H1
        top = Y_BL + (Y_TOP - Y_BL) * (y - H1) / (Hg - H1)
        return np.where(y < -c.Ls, sub, np.where(y < 0, sor, np.where(y <= H1, bl, top)))
    return Ymap


def figure(iso, r, t_snap):
    c = r.case
    g = r.grid
    Ymap = make_ymap(c, g["Hg"])
    cg, Tg, cs, Ts, Tb = r.snapshots[t_snap]
    n = len(r.t) - 1
    i = int(np.argmin(np.abs(r.xc - 0.5 * c.L)))
    Ti = c.T_inf
    kPa = 1e-3
    isoT = c.isotherm

    # ---- profile data at x = L/2
    p_inf = c.p_inf
    p_w, T_w = float(r.p_wall[n, i]), float(r.T_wall[n, i])
    yg = np.concatenate([[0.0], g["ygc"]])
    p_air = np.concatenate([[p_w], cg[i] * R * Ti])
    T_air = np.concatenate([[T_w], Tg[i]])
    ys = np.concatenate([[0.0], -g["ysc"], [-c.Ls]])
    p_pore = np.concatenate([[p_w], cs[i] * R * Ti, [cs[i, -1] * R * Ti]])
    T_sor = np.concatenate([[T_w], Ts[i], [Ts[i, -1]]])
    q_sor = isoT.q(p_pore, T_sor)
    p_eq_Tinf = isoT.p_eq(q_sor, np.full_like(q_sor, Ti))
    yb = -c.Ls - (np.arange(c.ts and len(Tb[i])) + 0.5) * (c.ts / max(len(Tb[i]), 1))
    q_s = float(isoT.q(p_w, T_w))
    q_bar = float(r.q_col[n, i])
    q_eq = c.q_eq_inf()
    p1 = float(isoT.p_eq(q_s, Ti))              # surface loading, at air temperature
    p2 = float(isoT.p_eq(q_bar, Ti))            # column-mean loading, at air temperature
    q_wT = float(isoT.q(p_w, Ti))               # wall pressure, at air temperature
    parts = {"air": p_inf - p_w, "heat": p_w - p1, "sorbent": p1 - p2}
    total = p_inf - p2

    fig = plt.figure(figsize=(13.5, 11.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], width_ratios=[1.45, 1.0],
                          hspace=0.12, wspace=0.08, left=0.08, right=0.97, top=0.9, bottom=0.07)
    axp = fig.add_subplot(gs[0, 0])
    axT = fig.add_subplot(gs[0, 1], sharey=axp)
    axi = fig.add_subplot(gs[1, 0], sharex=axp)
    axb = fig.add_subplot(gs[1, 1], sharex=axT)

    pmax = 1.12 * p_inf * kPa
    Tlo, Thi = Ti - 273.15 - 1.0, max(T_w - 273.15 + 3.0, Ti - 273.15 + 6.0)

    # ---------------------------------------------------------------- a. vapour profile
    for ax, xlo, xhi in ((axp, 0, pmax), (axT, Tlo, Thi)):
        ax.add_patch(Rectangle((xlo, Y_SUB), xhi - xlo, -1 - Y_SUB, facecolor="#d9d9d9",
                               edgecolor="#9a9a9a", hatch="////", lw=0.6, zorder=0))
        ax.add_patch(Rectangle((xlo, -1), xhi - xlo, 1, facecolor=P.ORANGE_RAMP[0], alpha=0.45,
                               lw=0, zorder=0))
        ax.add_patch(Rectangle((xlo, Y_BL), xhi - xlo, Y_TOP - Y_BL, facecolor=P.BLUE_RAMP[0],
                               alpha=0.55, lw=0, zorder=0))
        ax.axhline(0, color=P.TEXT, lw=2.0, zorder=2)
        ax.axhline(Y_BL, color=P.TEXT2, lw=0.8, ls=(0, (6, 4)), zorder=1)
        ax.grid(axis="y", visible=False)

    u = fprime_of_eta(yg * np.sqrt(c.U / (c.nu * r.xc[i])))
    axp.plot(u * p_inf * kPa, Ymap(yg), color=P.TEXT2, lw=1.3, ls=(0, (4, 2)), zorder=3,
             label="velocity u/U (drawn to the p∞ scale)")
    axp.plot(p_air * kPa, Ymap(yg), color=P.BLUE, lw=2.6, zorder=4, label="air: vapour pressure")
    axp.plot(p_pore * kPa, Ymap(ys), color=P.ORANGE, lw=2.6, zorder=4,
             label="coating: pore vapour pressure = p*(q, T)")
    axp.plot(p_eq_Tinf * kPa, Ymap(ys), color=P.ORANGE, lw=1.4, ls=(0, (2, 1.5)), zorder=4,
             label="p*(q, 25 °C): same loading at air temperature")
    axp.plot([p2 * kPa] * 2, [-1, 0], color=P.ORANGE_RAMP[5], lw=1.0, ls=":", zorder=3)
    axp.text(p2 * kPa, -0.97, f" mean q̄ = {q_bar:.3f}\n p*(q̄, 25 °C)", fontsize=7.5,
             color=P.TEXT2, va="bottom", ha="left" if p2 < 0.6 * p_inf else "right")
    axp.plot([p_w * kPa], [0], "o", color=P.TEXT, ms=6, zorder=6)
    axp.annotate(f"wall  p = {p_w * kPa:.2f} kPa\nq_s = {q_s:.3f} kg/kg", (p_w * kPa, 0),
                 xytext=(-10, 10), ha="right", textcoords="offset points", fontsize=8, color=P.TEXT,
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5), zorder=7)
    axp.plot([p_inf * kPa], [Y_TOP - 0.06], "s", color=P.BLUE, mec="white", ms=8, zorder=6)
    axp.annotate("bulk air  p∞", (p_inf * kPa, Y_TOP - 0.06), xytext=(-8, 0),
                 textcoords="offset points", ha="right", va="center", fontsize=8, color=P.TEXT)
    # layer names
    for y0, y1, name in ((Y_BL, Y_TOP, "3  bulk air"), (0, Y_BL, "2  boundary layer"),
                         (-1, 0, "1  coating (pores + adsorbate)"), (Y_SUB, -1, "aluminium")):
        axp.text(0.01 * pmax, y1 - 0.04, name, fontsize=8.5, fontweight="bold",
                 color=P.TEXT if name != "aluminium" else P.TEXT2, va="top", ha="left", zorder=5,
                 bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.4))
    yt_air = [0, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3]
    yt_sor = [-c.Ls - c.ts, -c.Ls, -100e-6]
    axp.set_yticks(list(Ymap(np.array(yt_sor))) + list(Ymap(np.array(yt_air))) + [Ymap(10e-3)])
    axp.set_yticklabels([f"−{abs(v) * 1e6:.0f} µm" for v in yt_sor] + ["0"]
                        + [f"{v * 1e3:.0f} mm" for v in yt_air[1:]] + ["10 mm"])
    axp.set_ylim(Y_SUB, Y_TOP)
    axp.set_xlim(0, pmax)
    axp.tick_params(axis="x", labelbottom=False)
    axp.set_title("a. Water vapour pressure through the layers (x = 5 cm)")
    axp.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor="none",
               framealpha=0.9, bbox_to_anchor=(0.0, 0.775))
    axp.text(0.99 * pmax, -0.5, "sorbent drawn ×15\ntaller than the air", fontsize=7,
             color=P.TEXT2, ha="right", va="center")

    # ---------------------------------------------------------------- b. temperature
    axT.plot(T_air - 273.15, Ymap(yg), color=P.RED, lw=2.6, zorder=4)
    axT.plot(T_sor - 273.15, Ymap(ys), color=P.RED, lw=2.6, zorder=4)
    if len(Tb[i]):
        axT.plot(np.concatenate([[T_sor[-1]], Tb[i]]) - 273.15,
                 Ymap(np.concatenate([[-c.Ls], yb])), color=P.RED, lw=2.6, zorder=4)
    axT.plot([T_w - 273.15], [0], "o", color=P.TEXT, ms=6, zorder=6)
    axT.annotate(f"surface {T_w - 273.15:.1f} °C", (T_w - 273.15, 0), xytext=(-8, -8),
                 textcoords="offset points", ha="right", va="top", fontsize=8, color=P.TEXT,
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5), zorder=7)
    axT.plot([Ti - 273.15], [Y_TOP - 0.06], "s", color=P.BLUE, mec="white", ms=8, zorder=6)
    axT.annotate(f"bulk air {Ti - 273.15:.0f} °C", (Ti - 273.15, Y_TOP - 0.06), xytext=(8, 0),
                 textcoords="offset points", va="center", fontsize=8, color=P.TEXT)
    dT_sor = float(T_sor.max() - T_sor.min())
    axT.text(Tlo + 0.4, -0.6, f"coating + aluminium nearly isothermal\n(ΔT = {dT_sor:.2f} K): "
             "λ/L ≫ h, so the heat\nof adsorption leaves through the air",
             fontsize=7.5, color=P.TEXT2, ha="left", va="center")
    xb = Ti - 273.15 + 0.12 * (Thi - Tlo)
    axT.annotate("", xy=(Ti - 273.15, 0.55), xytext=(T_w - 273.15, 0.55),
                 arrowprops=dict(arrowstyle="<->", color=P.TEXT, lw=1.0, shrinkA=0, shrinkB=0))
    axT.text(0.5 * (Ti + T_w) - 273.15, 0.6, f"ΔT across the air\nboundary layer {T_w - Ti:.1f} K",
             fontsize=8, ha="center", va="bottom", color=P.TEXT,
             bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4))
    del xb
    axT.set_xlim(Tlo, Thi)
    axT.tick_params(axis="y", labelleft=False)
    axT.tick_params(axis="x", labelbottom=False)
    axT.set_title("b. Temperature through the layers")

    # ---------------------------------------------------------------- c. isotherm
    pp = np.linspace(1.0, pmax / kPa, 500)
    axi.plot(pp * kPa, isoT.q(pp, Ti), color=P.ORANGE, lw=2.2, zorder=3)
    axi.plot(pp * kPa, isoT.q(pp, T_w), color=P.RED, lw=1.6, ls=(0, (5, 2.5)), zorder=3)
    p_lab = 0.57 * pmax / kPa
    axi.text(p_lab * kPa, float(isoT.q(p_lab, Ti)) + 0.02 * max(q_eq, 0.1),
             f"isotherm at {Ti - 273.15:.0f} °C (air)", fontsize=8, color=P.TEXT, ha="right",
             va="bottom")
    q_topT = float(isoT.q(pp[-1], T_w))
    axi.text(pp[-1] * kPa, q_topT, f"isotherm at {T_w - 273.15:.1f} °C (surface)  ", fontsize=8,
             color=P.TEXT, ha="right", va="top")
    pts = [  # (p, q, marker, face, label, text offset)
        (p_inf, q_eq, "s", P.BLUE, "B  bulk air: target q*", (-8, 6), "right"),
        (p_w, q_s, "o", P.TEXT, "W  surface (at its own T)", (8, -4), "left"),
        (p1, q_s, "o", "white", "W′  same q, at 25 °C", (-8, 7), "right"),
        (p2, q_bar, "o", P.ORANGE, "M  column mean q̄", (-10, -3), "right"),
    ]
    for pv, qv, mk, fc, lab, off, ha in pts:
        axi.plot(pv * kPa, qv, mk, ms=8, mfc=fc, mec=P.TEXT if fc == "white" else "white",
                 mew=1.2, zorder=6)
        axi.annotate(lab, (pv * kPa, qv), xytext=off, textcoords="offset points", fontsize=8,
                     color=P.TEXT, ha=ha, zorder=7,
                     bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.3))
    axi.annotate("", xy=(p1 * kPa, q_s), xytext=(p_w * kPa, q_s),
                 arrowprops=dict(arrowstyle="-|>", color=P.RED, lw=1.2, shrinkA=4, shrinkB=4))
    # vertical connectors from the profile
    conns = [(p_inf, Y_TOP - 0.06, q_eq), (p_w, 0.0, q_s), (p1, 0.0, q_s), (p2, -1.0, q_bar)]
    for pv, yv, qv in conns:
        con = ConnectionPatch(xyA=(pv * kPa, yv), coordsA=axp.transData,
                              xyB=(pv * kPa, qv), coordsB=axi.transData,
                              color=P.TEXT2, lw=0.8, ls=(0, (1.5, 2)), zorder=1)
        fig.add_artist(con)
    # budget bar below the isotherm
    qmax_plot = 1.08 * max(isoT.q(pmax / kPa, Ti), q_eq)
    yb0, yb1 = -0.14 * qmax_plot, -0.075 * qmax_plot
    segs = [(p2, p1, P.ORANGE, "sorbent", parts["sorbent"]),
            (p1, p_w, P.RED, "heat of\nadsorption", parts["heat"]),
            (p_w, p_inf, P.BLUE, "air boundary\nlayer", parts["air"])]
    for a_, b_, col, name, val in segs:
        axi.add_patch(Rectangle((a_ * kPa, yb0), (b_ - a_) * kPa, yb1 - yb0, facecolor=col,
                                edgecolor="white", lw=1.5, zorder=4))
        mid = 0.5 * (a_ + b_) * kPa
        axi.text(mid, yb0 - 0.015 * qmax_plot, f"{name}\n{val * kPa:.2f} kPa ({val / total:.0%})",
                 fontsize=7.5, color=P.TEXT, ha="center", va="top", linespacing=1.15)
    axi.annotate("", xy=(p2 * kPa, yb1 + 0.025 * qmax_plot), xytext=(p_inf * kPa, yb1 + 0.025 * qmax_plot),
                 arrowprops=dict(arrowstyle="<->", color=P.TEXT, lw=0.9, shrinkA=0, shrinkB=0))
    axi.text(0.5 * (p2 + p_inf) * kPa, yb1 + 0.035 * qmax_plot,
             f"LDF driving force  p∞ − p*(q̄, 25 °C) = {total * kPa:.2f} kPa", fontsize=8,
             ha="center", va="bottom", color=P.TEXT,
             bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.3))
    axi.axhline(0, color="#b3b3b3", lw=0.8)
    axi.set_ylim(-0.34 * qmax_plot, qmax_plot)
    axi.set_yticks([t for t in axi.get_yticks() if t >= 0])
    axi.set_xlabel("water vapour pressure [kPa]")
    axi.set_ylabel("loading q [kg water / kg sorbent]")
    axi.set_title("c. The same values on the isotherm", y=1.0)

    # ---------------------------------------------------------------- d. isobar
    TT = np.linspace(Tlo, Thi, 300) + 273.15
    axb.plot(TT - 273.15, isoT.q(np.full_like(TT, p_w), TT), color=P.ORANGE, lw=2.2, zorder=3)
    axb.plot(TT - 273.15, isoT.q(np.full_like(TT, p_inf), TT), color=P.BLUE, lw=1.4,
             ls=(0, (5, 2.5)), zorder=3)
    Tm = 0.5 * (Tlo + Thi) + 273.15
    axb.text(Tm - 273.15, float(isoT.q(p_w, Tm)) + 0.012 * qmax_plot,
             f"isobar at the wall p = {p_w * kPa:.2f} kPa", fontsize=8, ha="left", va="bottom",
             color=P.TEXT)
    axb.text(Tm - 273.15, float(isoT.q(p_inf, Tm)) + 0.012 * qmax_plot,
             f"isobar at p∞ = {p_inf * kPa:.2f} kPa", fontsize=8, ha="left", va="bottom",
             color=P.TEXT)
    pts_b = [(Ti, q_eq, "s", P.BLUE, "B", (-6, 6), "right"),
             (Ti, q_wT, "o", "white", "wall p, 25 °C", (8, 5), "left"),
             (T_w, q_s, "o", P.TEXT, "W  surface", (8, 2), "left")]
    for Tv, qv, mk, fc, lab, off, ha in pts_b:
        axb.plot(Tv - 273.15, qv, mk, ms=8, mfc=fc, mec=P.TEXT if fc == "white" else "white",
                 mew=1.2, zorder=6)
        axb.annotate(lab, (Tv - 273.15, qv), xytext=off, textcoords="offset points", fontsize=8,
                     color=P.TEXT, ha=ha, zorder=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.3))
    for Tv, yv, qv in ((Ti, Y_TOP - 0.06, q_eq), (T_w, 0.0, q_s)):
        con = ConnectionPatch(xyA=(Tv - 273.15, yv), coordsA=axT.transData,
                              xyB=(Tv - 273.15, qv), coordsB=axb.transData,
                              color=P.TEXT2, lw=0.8, ls=(0, (1.5, 2)), zorder=1)
        fig.add_artist(con)
    axb.annotate("", xy=(Ti - 273.15 + 0.15, q_s), xytext=(Ti - 273.15 + 0.15, q_wT),
                 arrowprops=dict(arrowstyle="<->", color=P.RED, lw=1.1, shrinkA=0, shrinkB=0))
    axb.text(Ti - 273.15 + 0.4, q_s + 0.3 * (q_wT - q_s),
             f"loading lost to heating\n{q_wT - q_s:.3f} kg/kg", fontsize=7.5, color=P.TEXT,
             va="center", ha="left")
    axb.axhline(q_s, color=P.TEXT2, lw=0.6, ls=":")
    axb.set_ylim(-0.34 * qmax_plot, qmax_plot)
    axb.set_yticks([t for t in axb.get_yticks() if t >= 0])
    axb.tick_params(axis="y", labelleft=False)
    axb.set_xlabel("temperature [°C]")
    axb.set_title("d. …and on the isobar at the wall pressure")

    fig.suptitle(f"Water on a {ISO_TITLE[iso]}: t = {t_snap:.0f} s, coating {F_TARGET:.0%} loaded "
                 f"(adiabatic sheet, {c.T_inf - 273.15:.0f} °C / 50 % RH air at {c.U:g} m/s)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=P.TEXT, y=0.975)
    fig.text(0.01, 0.94, "Dotted verticals carry each value in the profile down to the equilibrium "
             "curve.  The coloured bar is the LDF driving force in pressure units, split into where "
             "it is spent.", fontsize=9, color=P.TEXT2)
    P.save(fig, f"layers_on_isotherm_{iso}.png")
    return {"t_snap": t_snap, "F": float(r.F[-1]), "x_m": float(r.xc[i]),
            "p_inf_Pa": p_inf, "p_wall_Pa": p_w, "p_eq_qs_Tinf_Pa": p1, "p_eq_qbar_Tinf_Pa": p2,
            "T_wall_C": T_w - 273.15, "q_s": q_s, "q_bar_col": q_bar, "q_eq": q_eq,
            "q_wall_p_at_Tinf": q_wT, "dT_within_coating_K": dT_sor,
            "budget_Pa": parts, "budget_share": {k: v / total for k, v in parts.items()},
            "LDF_driving_force_Pa": total}


def main():
    P.setup()
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = dict(ex.map(run, ISO))
    out = {iso: figure(iso, *res[iso]) for iso in ISO}
    (P.RES / "layers_on_isotherm.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
