"""Water vapour on a coated plate with the heat of adsorption.

Adsorption: dry coating, 25 C / 50 % RH air at 2 m/s, two isotherm shapes
(silica-gel-like gradual, MOF-like step at RH 0.3) x three thermal conditions:
  isothermal        heat of adsorption switched off (the classical assumption)
  adiabatic sheet   coated aluminium sheet, back face insulated (or coated both sides)
  cooled wall       aluminium wall held at 25 C behind the coating (coated heat exchanger)

Regeneration: coating equilibrated at 25 C / 50 % RH, purged with 60 C air of the same
humidity ratio (p_v = 1.58 kPa, RH 8 %):
  air-heated sheet        heat comes from the purge air only
  no heat of desorption   same, Q_st switched off
  back face held at 60 C  heat supplied through the aluminium (heat-exchanger regeneration)

Outputs: figures thermal_uptake.png, thermal_budget.png, regeneration.png,
lewis_path.png; results/water_thermal.json.
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from sorbbl import plotting as P
from sorbbl.thermal2d import ThermalCase, ThermalConjugate2D
from sorbbl.water import R, SILICA_LIKE, STEP_MOF, air_properties, p_sat

T25, T60 = 298.15, 333.15
P50 = 0.5 * float(p_sat(T25))
ISO = {"silica": SILICA_LIKE, "step": STEP_MOF}
ISO_TITLE = {"silica": "silica-gel-like isotherm (gradual)",
             "step": "MOF-like isotherm (step at RH 0.3)"}
COND = {"isothermal": dict(heat=False),
        "adiabatic": dict(heat=True, back="adiabatic"),
        "cooled": dict(heat=True, back="cooled")}
COND_STYLE = {"isothermal": dict(color=P.TEXT2, ls=(0, (4, 2)), lw=1.6),
              "adiabatic": dict(color=P.RED, lw=2),
              "cooled": dict(color=P.AQUA, lw=2)}
COND_LABEL = {"isothermal": "isothermal (no heat of adsorption)",
              "adiabatic": "adiabatic sheet",
              "cooled": "wall held at 25 °C"}
REGEN = {"air-heated": dict(heat=True, back="adiabatic"),
         "no-Qst": dict(heat=False, back="adiabatic"),
         "back-heated": dict(heat=True, back="cooled", T_back=T60)}
REGEN_STYLE = {"air-heated": COND_STYLE["adiabatic"], "no-Qst": COND_STYLE["isothermal"],
               "back-heated": COND_STYLE["cooled"]}
REGEN_LABEL = {"air-heated": "60 °C air only, adiabatic sheet",
               "no-Qst": "same, no heat of desorption",
               "back-heated": "back face held at 60 °C"}


def adsorption_case(iso, cond):
    return ThermalCase(isotherm=ISO[iso], T_inf=T25, p_inf=P50, **COND[cond])


def regen_case(iso, mode):
    return ThermalCase(isotherm=ISO[iso], T_inf=T60, p_inf=P50, p0=P50, T0=T25,
                       **air_properties(T60), **REGEN[mode])


def run(args):
    kind, iso, mode = args
    case = adsorption_case(iso, mode) if kind == "ads" else regen_case(iso, mode)
    r = ThermalConjugate2D(case).run(8000.0, rtol=1e-2, F_stop=0.995)
    return args, r


def lewis_line(case, p_end, n=200):
    """Quasi-steady surface states: h (T_s - T_inf) = Q_st k (p_inf - p_s) / (R T_inf),
    k/h from the similarity solutions, Q_st from the isotherm at the local state."""
    ps = np.linspace(case.p_inf, p_end, n)
    Ts = np.full(n, case.T_inf)
    for _ in range(30):
        Q = case.isotherm.Qst(ps, Ts)
        Ts = case.T_inf + case.lewis_slope(1.0) * Q * (case.p_inf - ps) / (R * case.T_inf)
    return Ts, ps


def label_exit(ax, T, p, lim, text, color, box):
    """Label a curve just inside the point where it leaves the plotting box."""
    Tlo, Thi, plo, phi = lim
    inside = np.nonzero((p >= plo) & (p <= phi) & (T >= Tlo) & (T <= Thi))[0]
    if not len(inside):
        return
    k = inside[-1]
    if p[k] > phi - 0.03 * (phi - plo):           # leaves through the top
        ax.text(T[k], phi - 0.015 * (phi - plo), text, fontsize=7, color=color, ha="right",
                va="top", bbox=box, zorder=2)
    else:                                          # leaves through the right edge
        ax.text(Thi - 0.01 * (Thi - Tlo), p[k], text, fontsize=7, color=color, ha="right",
                va="bottom", bbox=box, zorder=2)


def budget(r):
    """Driving-force budget at mid-plate in vapour-pressure units [Pa]:
    air BL  p_inf - p_wall;  heat  p_wall - p_eq(q_s, T_inf);
    sorbent p_eq(q_s, T_inf) - p_eq(q_col, T_inf)."""
    c = r.case
    im = int(np.argmin(np.abs(r.xc - 0.5 * c.L)))
    p_inf = c.p_inf
    p_w = r.p_wall[:, im]
    p1 = c.isotherm.p_eq(r.q_surf[:, im], np.full(len(r.t), c.T_inf))
    p2 = c.isotherm.p_eq(r.q_col[:, im], np.full(len(r.t), c.T_inf))
    return np.array([p_inf - p_w, p_w - p1, p1 - p2])


def main():
    P.setup()
    jobs = ([("ads", i, m) for i in ISO for m in COND]
            + [("reg", i, m) for i in ISO for m in REGEN])
    cache = P.RES / "water_thermal.pkl"
    if "--cached" in sys.argv and cache.exists():
        res = pickle.loads(cache.read_bytes())
    else:
        with ProcessPoolExecutor(max_workers=min(12, len(jobs))) as ex:
            res = dict(ex.map(run, jobs))
        cache.write_bytes(pickle.dumps(res))
    out = {"adsorption": {}, "regeneration": {}}
    for (kind, iso, mode), r in res.items():
        Tw = r.plate_avg(r.T_wall) - 273.15
        rec = {"t10": r.t_at(0.1), "t50": r.t_at(0.5), "t90": r.t_at(0.9),
               "q0": r.case.q_init(), "q_eq": r.case.q_eq_inf(),
               "Tsurf_max_C": float(Tw.max()), "Tsurf_min_C": float(Tw.min()),
               "Tsurf_at_t50_C": float(np.interp(np.log(r.t_at(0.5)), np.log(r.t[1:]), Tw[1:])),
               "t_at_Tsurf_max": float(r.t[np.argmax(Tw)])}
        out["adsorption" if kind == "ads" else "regeneration"][f"{iso}/{mode}"] = rec
    for iso in ISO:
        a = out["adsorption"]
        a[f"{iso}/slowdown_t50_adiabatic_over_isothermal"] = (
            a[f"{iso}/adiabatic"]["t50"] / a[f"{iso}/isothermal"]["t50"])
        a[f"{iso}/slowdown_t50_cooled_over_isothermal"] = (
            a[f"{iso}/cooled"]["t50"] / a[f"{iso}/isothermal"]["t50"])
        g = out["regeneration"]
        g[f"{iso}/slowdown_t50_with_over_without_Qst"] = (
            g[f"{iso}/air-heated"]["t50"] / g[f"{iso}/no-Qst"]["t50"])
    c0 = adsorption_case("silica", "adiabatic")
    out["lewis"] = {"k_over_h_m3K_per_J": c0.lewis_slope(1.0),
                    "h_avg_W_m2K": c0.h_avg, "k_avg_m_s": c0.k_avg, "Le": c0.Le}

    # ------------------------------------------------------------ uptake figure
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for col, iso in enumerate(ISO):
        ax, axT = axs[0, col], axs[1, col]
        for m in COND:
            r = res[("ads", iso, m)]
            z = 3 if m == "isothermal" else 2
            ax.plot(r.t[1:], r.F[1:], label=COND_LABEL[m], zorder=z, **COND_STYLE[m])
            axT.plot(r.t[1:], r.plate_avg(r.T_wall)[1:] - 273.15, zorder=z, **COND_STYLE[m])
        a = out["adsorption"]
        ax.text(0.03, 0.62, "t₅₀ relative to isothermal:\n"
                f"adiabatic sheet  ×{a[f'{iso}/slowdown_t50_adiabatic_over_isothermal']:.2f}\n"
                f"wall at 25 °C     ×{a[f'{iso}/slowdown_t50_cooled_over_isothermal']:.2f}",
                transform=ax.transAxes, fontsize=8, color=P.TEXT2, va="top")
        ax.set_title(f"{'ab'[col]}. {ISO_TITLE[iso]}")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("fractional uptake F")
        axT.set_xscale("log")
        axT.set_xlim(0.1, 6000)
        axT.set_ylim(24, 42)
        axT.set_xlabel("time [s]")
        axT.set_ylabel("surface temperature, plate average [°C]")
        axT.set_title(f"{'cd'[col]}. Surface temperature")
        if iso == "step":
            T_stall = None
            for T in np.linspace(298.15, 330, 4000):          # RH_surface = 0.3 at p_inf
                if P50 / p_sat(T) < 0.30:
                    T_stall = T - 273.15
                    break
            axT.axhline(T_stall, color=P.TEXT2, lw=0.8, ls=":")
            axT.text(0.12, T_stall + 0.25, f"{T_stall:.1f} °C: surface RH falls below the 0.3 step",
                     fontsize=8, color=P.TEXT2)
            out["adsorption"]["step/T_stall_C"] = T_stall
    axs[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Water uptake from 25 °C / 50 % RH air at 2 m/s on a 200 µm coating "
                 "(10 cm plate)", x=0.01, ha="left", fontsize=11, color=P.TEXT2)
    fig.tight_layout()
    P.save(fig, "thermal_uptake.png")

    # ------------------------------------------------------------ budget figure
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.0), sharex=True, sharey=True)
    names = ["air boundary layer", "heat of adsorption (surface hotter than air)",
             "sorbent (loading gradient)"]
    cols = [P.BLUE, P.RED, P.ORANGE]
    out["budget_at_F"] = {}
    for row, iso in enumerate(ISO):
        for col, m in enumerate(["adiabatic", "cooled"]):
            ax = axs[row, col]
            r = res[("ads", iso, m)]
            b = budget(r)
            tot = b.sum(axis=0)
            ok = (r.F > 0.01) & (r.F < 0.95) & (tot > 1.0)
            F = r.F[ok]
            frac = b[:, ok] / tot[ok]
            base = np.zeros_like(F)
            for k in range(3):
                ax.fill_between(F, base, base + frac[k], color=cols[k], lw=0,
                                label=names[k] if (row, col) == (0, 0) else None)
                if k:
                    ax.plot(F, base, color="white", lw=1.5)
                base = base + frac[k]
            ax.set_xlim(0, 0.95)
            ax.set_ylim(0, 1)
            ax.grid(False)
            ax.set_title(f"{'abcd'[2 * row + col]}. {iso}, {COND_LABEL[m]}")
            if col == 0:
                ax.set_ylabel("share of driving force  p∞ − p*(q̄, 25 °C)")
            if row == 1:
                ax.set_xlabel("fractional uptake F")
            rec = {}
            for Fq in (0.1, 0.25, 0.5, 0.75, 0.9):
                k = int(np.searchsorted(r.F, Fq))
                rec[str(Fq)] = {"air": float(b[0, k] / tot[k]), "heat": float(b[1, k] / tot[k]),
                                "sorbent": float(b[2, k] / tot[k]), "total_Pa": float(tot[k])}
            out["budget_at_F"][f"{iso}/{m}"] = rec
    fig.legend(loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Where the vapour-pressure driving force is spent (mid-plate, adsorption)",
                 x=0.01, ha="left", fontsize=11, color=P.TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    P.save(fig, "thermal_budget.png")

    # ------------------------------------------------------------ regeneration figure
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for col, iso in enumerate(ISO):
        ax, axT = axs[0, col], axs[1, col]
        for m in REGEN:
            r = res[("reg", iso, m)]
            z = 3 if m == "no-Qst" else 2
            ax.plot(r.t[1:], r.F[1:], label=REGEN_LABEL[m], zorder=z, **REGEN_STYLE[m])
            axT.plot(r.t[1:], r.plate_avg(r.T_wall)[1:] - 273.15, zorder=z, **REGEN_STYLE[m])
        g = out["regeneration"]
        ax.text(0.03, 0.62, "t₅₀ with / without\nheat of desorption: "
                f"×{g[f'{iso}/slowdown_t50_with_over_without_Qst']:.2f}",
                transform=ax.transAxes, fontsize=8, color=P.TEXT2, va="top")
        ax.set_title(f"{'ab'[col]}. {ISO_TITLE[iso]}")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("fraction regenerated")
        axT.set_xscale("log")
        axT.set_xlim(0.1, 8000)
        axT.set_ylim(15, 62)
        axT.set_xlabel("time [s]")
        axT.set_ylabel("surface temperature, plate average [°C]")
        axT.set_title(f"{'cd'[col]}. Surface temperature")
    axs[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Regeneration with 60 °C air (p_v = 1.58 kPa, RH 8 %) of a coating "
                 "equilibrated at 25 °C / 50 % RH", x=0.01, ha="left", fontsize=11, color=P.TEXT2)
    fig.tight_layout()
    P.save(fig, "regeneration.png")

    # ------------------------------------------------------------ Lewis path figure
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.4))
    box = dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85)
    for col, iso in enumerate(ISO):
        for row, kind in enumerate(["ads", "reg"]):
            ax = axs[row, col]
            main_mode = "adiabatic" if kind == "ads" else "air-heated"
            alt_mode = "cooled" if kind == "ads" else "back-heated"
            case = res[(kind, iso, main_mode)].case
            lim = (22, 54, 0.0, 2.2) if kind == "ads" else (20, 63, 1.0, 5.0)
            Tlo, Thi, plo, phi = lim
            Tg = np.linspace(Tlo, Thi, 400) + 273.15
            for rhv in ((0.1, 0.5, 1.0) if kind == "ads" else (0.1, 1.0)):
                pv = rhv * p_sat(Tg) / 1e3
                ax.plot(Tg - 273.15, pv, color="#c8c8c8", lw=0.9 if rhv < 1 else 1.6, zorder=1)
                label_exit(ax, Tg - 273.15, pv, lim, "sat." if rhv == 1 else f"{rhv:.0%}",
                           P.TEXT2, box)
            if iso == "silica":
                for qv in (0.05, 0.10, 0.15, 0.20):
                    pv = case.isotherm.p_eq(np.full_like(Tg, qv), Tg) / 1e3
                    ax.plot(Tg - 273.15, pv, color=P.ORANGE_RAMP[2], lw=1.1, zorder=1)
                    label_exit(ax, Tg - 273.15, pv, lim, f"{qv:.2f}", P.ORANGE_RAMP[6], box)
            else:
                lo_ = case.isotherm.p_eq(np.full_like(Tg, 0.02), Tg) / 1e3
                hi_ = case.isotherm.p_eq(np.full_like(Tg, 0.32), Tg) / 1e3
                ax.fill_between(Tg - 273.15, lo_, hi_, color=P.ORANGE_RAMP[0], lw=0, zorder=0)
                k = int(np.argmin(np.abs(Tg - 273.15 - (35.5 if kind == "ads" else 49.0))))
                y_lab = min(0.5 * (lo_[k] + hi_[k]), lo_[k] + 0.4 * (phi - lo_[k]))
                ax.text(Tg[k] - 273.15, y_lab, "step\nq 0.02→0.32", fontsize=7,
                        color=P.ORANGE_RAMP[6], ha="center", va="center", bbox=box, zorder=2)
            if kind == "ads":
                TL, pL = lewis_line(case, 1.0)
            else:
                TL, pL = lewis_line(case, 4.0 * case.p_inf, n=600)
                keep = pL < p_sat(TL)
                TL, pL = TL[keep], pL[keep]
            ax.plot(TL - 273.15, pL / 1e3, color=P.TEXT, lw=1.0, ls=(0, (5, 3)), zorder=2)
            for mode, colr in ((main_mode, P.RED), (alt_mode, P.AQUA)):
                r = res[(kind, iso, mode)]
                im = int(np.argmin(np.abs(r.xc - 0.5 * case.L)))
                Ts = r.T_wall[1:, im] - 273.15
                ps = r.p_wall[1:, im] / 1e3
                ax.plot(Ts, ps, color=colr, lw=2, zorder=3)
                if mode == main_mode:
                    for tm in (1, 10, 100):
                        k = int(np.searchsorted(r.t[1:], tm))
                        ax.plot(Ts[k], ps[k], "o", ms=5, color=colr, mec="white", mew=1, zorder=4)
                        ax.annotate(f"{tm} s", (Ts[k], ps[k]), xytext=(6, -11),
                                    textcoords="offset points", fontsize=7, color=P.TEXT2)
                    k30 = int(np.searchsorted(r.t, 30.0))
                    ax.plot(r.T_wall[k30, ::6] - 273.15, r.p_wall[k30, ::6] / 1e3, "o", ms=3,
                            color=P.TEXT, zorder=5)
                elif ps.max() > phi:
                    k = int(np.argmax(ps))
                    ky = int(np.argmax(ps > 0.85 * phi))
                    ax.annotate(f"← heats at nearly constant q;\n   peaks at {ps[k]:.1f} kPa, {Ts[k]:.0f} °C",
                                (Ts[ky], ps[ky]), xytext=(5, 0), textcoords="offset points",
                                fontsize=7, color=P.TEXT2, ha="left", va="center", bbox=box, zorder=6)
            ax.plot(case.T_inf - 273.15, case.p_inf / 1e3, "s", ms=7, color=P.BLUE, mec="white",
                    zorder=6)
            ax.annotate("inlet air", (case.T_inf - 273.15, case.p_inf / 1e3),
                        xytext=(-6, -13) if kind == "reg" else (6, 6),
                        ha="right" if kind == "reg" else "left",
                        textcoords="offset points", fontsize=8, color=P.TEXT)
            ax.set_xlim(Tlo, Thi)
            ax.set_ylim(plo, phi)
            ax.set_xlabel("surface temperature [°C]")
            ax.set_ylabel("surface vapour pressure [kPa]")
            ax.set_title(f"{'abcd'[2 * row + col]}. {iso}, "
                         f"{'adsorption (25 °C, 50 % RH air)' if kind == 'ads' else 'regeneration (60 °C air)'}")
    handles = [
        Line2D([], [], color=P.TEXT, lw=1.0, ls=(0, (5, 3)),
               label="Lewis line: h (T_s − T∞) = Q_st k (p∞ − p_s) / R T∞  (quasi-steady surface)"),
        Line2D([], [], color=P.RED, lw=2, label="heat leaves through the air only (adiabatic sheet), x = L/2"),
        Line2D([], [], color=P.AQUA, lw=2,
               label="aluminium wall held at the air temperature (25 °C / 60 °C), x = L/2"),
        Line2D([], [], color=P.TEXT, marker="o", ms=3, ls="none", label="every 6th cell along the plate at t = 30 s"),
        Line2D([], [], color="#c8c8c8", lw=1, label="relative humidity (labelled in %)"),
        Line2D([], [], color=P.ORANGE_RAMP[2], lw=1.1, label="isostere, constant loading (labelled in kg/kg)"),
        Line2D([], [], color=P.BLUE, marker="s", ms=6, ls="none", label="inlet air state"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Coating surface state at mid-plate on a psychrometric chart: once the sheet's heat "
                 "capacity is charged it rides the Lewis line to the inlet state",
                 x=0.01, ha="left", fontsize=10.5, color=P.TEXT2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    P.save(fig, "lewis_path.png")

    (P.RES / "water_thermal.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
