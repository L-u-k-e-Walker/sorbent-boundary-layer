"""Is the gradient inside the sorbent the bottleneck, or the air boundary layer?

Same flow (U = 2 m/s, 10 cm plate) and same sorbent capacity; the sorbent's
internal diffusivity is varied so that the mass Biot number
Bi = k_avg Ls / (K Ds) spans 0.03 ... 100.  Each case is run as a full 2-D
conjugate simulation and compared with the reduced models.
"""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from sorbbl import Case
from sorbbl import models as M
from sorbbl import plotting as P
from sorbbl.runs import driving_force_split, run_2d, tail_time_constant

P.setup()
base = Case()
BIS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
MODELS = {
    "solid_exact": M.slab_solid_only,
    "ldf_solid": M.ldf_solid,
    "ldf_series": M.ldf_series,
    "slab_kavg": M.slab_robin,
    "strip": M.strip,
}
LEVELS = (0.1, 0.5, 0.9)


def t_at(F, t, level):
    k = np.searchsorted(F, level)
    if k == 0 or k >= len(F):
        return np.nan
    return float(np.exp(np.interp(level, F[k - 1:k + 1], np.log(t[k - 1:k + 1]))))


runs, rows, curves = {}, [], {}
for Bi in BIS:
    c = base.with_Bi(Bi)
    r = run_2d(c)
    runs[Bi] = r
    tt = np.geomspace(1e-3, r.t[-1] * 3, 1500)
    mF = {name: f(c, tt) for name, f in MODELS.items()}
    curves[Bi] = (tt, mF)
    tau2d = tail_time_constant(r)
    tau_solid = 4 * c.Ls ** 2 / (np.pi ** 2 * c.Ds)
    g, i, s = driving_force_split(r)
    msk = (r.F > 0.05) & (r.F < 0.95)
    row = dict(Bi=Bi, Ds=c.Ds, Ps=c.Ps, t_solid=c.t_solid, t_gas=c.t_gas,
               tau_tail_2d=tau2d, tau_tail_solid_only=tau_solid,
               gas_share_tail_2d=1 - tau_solid / tau2d,
               gas_share_tail_theory=float(M.gas_share(Bi)[0]),
               gas_share_ldf_series=3 / (3 + Bi),
               gas_driving_force_mean=float(np.mean(g[msk])))
    for lev in LEVELS:
        t2 = r.t_at(lev)
        row[f"t{int(lev*100)}_2d"] = t2
        for name in MODELS:
            row[f"t{int(lev*100)}_{name}_over_2d"] = t_at(mF[name], tt, lev) / t2
    rows.append(row)
    print(f"Bi={Bi:>6}: t50={row['t50_2d']:.1f}s  gas share(tail) 2D={row['gas_share_tail_2d']:.3f} "
          f"theory={row['gas_share_tail_theory']:.3f}  "
          + "  ".join(f"{n}={row[f't50_{n}_over_2d']:.2f}" for n in MODELS))

with open(P.RES / "biot_sweep.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(P.RES / "biot_sweep_case.json").write_text(json.dumps(
    {k: (float(v) if not isinstance(v, str) else v) for k, v in base.summary().items()}, indent=2))
np.savez(P.RES / "biot_sweep.npz", **{f"Bi{b}_t": runs[b].t for b in BIS},
         **{f"Bi{b}_F": runs[b].F for b in BIS})

# ---------------------------------------------------------------- figure 1
order = ["2d", "solid_exact", "ldf_solid", "ldf_series", "strip"]
fig, axs = plt.subplots(2, 2, figsize=(11, 7.6), sharey=True)
regime = {0.1: "boundary-layer limited", 1.0: "mixed", 10.0: "mostly solid limited",
          100.0: "solid limited"}
for ax, Bi in zip(axs.ravel(), (0.1, 1.0, 10.0, 100.0)):
    r = runs[Bi]
    tt, mF = curves[Bi]
    for name in order[1:]:
        ax.plot(tt, mF[name], color=P.MODEL[name], lw=1.8,
                ls=(0, (4, 2)) if name.startswith("ldf") else "-", label=P.MODEL_LABEL[name])
    ax.plot(r.t[1:], r.F[1:], color=P.MODEL["2d"], lw=3.2, label=P.MODEL_LABEL["2d"], zorder=5)
    ax.set_xscale("log")
    lo = r.t_at(0.01)
    ax.set_xlim(lo, r.t[-1])
    ax.set_title(f"Bi = {Bi:g}  ({regime[Bi]})")
    ax.set_xlabel("time [s]")
    ax.set_ylim(0, 1.02)
for ax in axs[:, 0]:
    ax.set_ylabel("mean fractional uptake F")
h, l = axs[0, 0].get_legend_handles_labels()
h, l = h[-1:] + h[:-1], l[-1:] + l[:-1]
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
P.save(fig, "uptake_vs_models.png")

# ---------------------------------------------------------------- figure 2
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, lev in zip(axs, (0.5, 0.9)):
    ax.axhspan(0.9, 1.1, color="#f2f2f2", zorder=0)
    ax.axhline(1.0, color=P.TEXT2, lw=1)
    for name in ("solid_exact", "ldf_solid", "ldf_series", "slab_kavg", "strip"):
        y = [row[f"t{int(lev*100)}_{name}_over_2d"] for row in rows]
        ax.plot(BIS, y, "o-", color=P.MODEL[name], ms=6, lw=1.8, label=P.MODEL_LABEL[name],
                mec="white", mew=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mass Biot number  Bi = k Ls / (K Ds)")
    ax.set_title(f"{'a' if lev == 0.5 else 'b'}. time to {int(lev*100)} % uptake: model / 2-D")
    ax.text(0.03, 0.93, "grey band: ±10 %", transform=ax.transAxes, color=P.TEXT2, fontsize=8)
axs[0].set_ylabel("predicted time / 2-D time")
axs[0].set_ylim(0.02, 3)
axs[1].legend(loc="lower right", fontsize=8)
fig.tight_layout()
P.save(fig, "model_error_vs_Bi.png")

# ---------------------------------------------------------------- figure 3
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
cols = P.ordinal_blues(len(BIS))
ends = []
for Bi, col in zip(BIS, cols):
    r = runs[Bi]
    c = r.case
    g, _, _ = driving_force_split(r)
    m = (r.t > 0) & (r.F < 0.995)
    ax.plot(r.t[m], g[m], color=col, lw=2)
    ends.append((r.t[m][-1] * 1.15, g[m][-1], f"Bi={Bi:g}"))
    # early-time crossover: semi-infinite solid conductance Ps/sqrt(pi Ds t) = k
    tstar = c.K * c.Ps / (np.pi * c.k_avg ** 2)
    if r.t[1] < tstar < r.t[m][-1]:
        ax.plot(tstar, np.interp(tstar, r.t[m], g[m]), "o", color=col, ms=6, mec="white", mew=1.2)
ax.set_ylim(0, 1)
P.label_ends(ax, [e[0] for e in ends], [e[1] for e in ends], [e[2] for e in ends])
ax.plot([], [], "o", color=P.TEXT2, ms=6, mec="white",
        label="t* = K Ps / (π k²):\nearly-time crossover estimate")
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), fontsize=8)
ax.set_xscale("log")
ax.set_xlim(1e-2, 3e5)
ax.set_ylim(0, 1)
ax.set_xlabel("time [s]")
ax.set_ylabel("share of driving force spent in the air")
ax.set_title("a. Where the concentration drop sits, over time")

ax = axs[1]
bb = np.geomspace(1e-2, 1e3, 200)
ax.plot(bb, M.gas_share(bb), color=P.BLUE, lw=2, label="exact slab, slowest mode")
ax.plot(bb, 3 / (3 + bb), color=P.AQUA, lw=1.8, ls=(0, (4, 2)), label="LDF series: 3/(3+Bi)")
ax.plot(BIS, [row["gas_share_tail_2d"] for row in rows], "o", color=P.TEXT, ms=7, mec="white",
        mew=1.5, label="2-D conjugate (late-time fit)")
ax.axhline(0.5, color=P.TEXT2, lw=0.8)
Bi50 = float(M.BI_EQUAL_SPLIT)
ax.axvline(Bi50, color=P.TEXT2, lw=0.8)
ax.text(Bi50 * 1.15, 0.9, f"equal split at Bi ≈ {Bi50:.2f}", color=P.TEXT2, fontsize=8)
ax.set_xscale("log")
ax.set_ylim(0, 1)
ax.set_xlabel("mass Biot number  Bi = k Ls / (K Ds)")
ax.set_ylabel("share of uptake time due to the air side")
ax.set_title("b. Boundary-layer share of the resistance")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
P.save(fig, "resistance_split.png")
(P.RES / "Bi_equal_split.txt").write_text(f"{Bi50:.4f}\n")

# ---------------------------------------------------------------- figure 4
# conjugate effect: effective film coefficient during uptake, and why the
# local-k strip model is too slow
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
ends = []
for Bi, col in zip(BIS, cols):
    r = runs[Bi]
    keff = r.plate_avg(r.j) / r.plate_avg(1.0 - r.c_wall)
    m = (r.F > 0.01) & (r.F < 0.99)
    ax.plot(r.F[m], keff[m] / r.case.k_avg, color=col, lw=2)
    ends.append((keff[m][-1] / r.case.k_avg, f"Bi={Bi:g}"))
ax.axhline(1.0, color=P.TEXT2, lw=1)
ax.set_xlim(0, 1.14)
ax.set_ylim(0.97, 1.3)
P.label_ends(ax, 1.0, [e[0] for e in ends], [e[1] for e in ends], min_gap=0.016)
ax.set_xlabel("mean fractional uptake F")
ax.set_ylabel(r"k$_{eff}$ / k$_{avg}$")
ax.set_title("a. Effective air-side coefficient during uptake")
ax.text(0.03, 0.93, r"k$_{eff}$ = <flux> / <1 − c$_{wall}$>;  k$_{avg}$ = uniform-wall similarity value",
        transform=ax.transAxes, fontsize=8, color=P.TEXT2)

ax = axs[1]
r = runs[0.1]
c = r.case
targets = (0.25, 0.5, 0.75, 0.95)
tc = P.ordinal_blues(len(targets))
s_strip = np.array([float(c.k_local(x)) for x in r.xc]) * c.Ls / c.Ps
for Ft, col in zip(targets, tc):
    n = int(np.searchsorted(r.F, Ft))
    tn = r.t[n]
    ax.plot(r.xc / c.L, r.w_col[n], color=col, lw=2)
    strip_w = np.array([M.slab_uptake(b, c.Ds * tn / c.Ls ** 2)[0] for b in s_strip])
    ax.plot(r.xc / c.L, strip_w, color=col, lw=1.6, ls=(0, (3, 2)))
    ax.text(1.01, r.w_col[n][-1], f"t={tn:.0f} s", fontsize=8, color=P.TEXT2, va="center")
ax.plot([], [], color=P.TEXT2, lw=2, label="2-D conjugate")
ax.plot([], [], color=P.TEXT2, lw=1.6, ls=(0, (3, 2)), label="local k(x) strips")
ax.legend(loc="lower left", fontsize=8)
ax.set_xlim(0, 1.15)
ax.set_ylim(0, 1.02)
ax.set_xlabel("x / L")
ax.set_ylabel("column-mean loading  q / (K c∞)")
ax.set_title("b. Bi = 0.1: loading along the plate")
fig.tight_layout()
P.save(fig, "conjugate_effect.png")
