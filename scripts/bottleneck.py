"""Where is the bottleneck for YOUR plate and sorbent?

Example (silica-gel-like coating, 200 um, 2 m/s over a 10 cm plate):
    python scripts/bottleneck.py --U 2 --L 0.1 --Ls 200e-6 --K 1.5e4 --Ds 1.1e-11

K  = dq/dc: sorbent loading per sorbent volume per gas concentration
     (isotherm slope at your operating point, dimensionless)
Ds = apparent diffusivity of adsorbate in the sorbent on a total-loading basis
     (or give --Ps = K*Ds directly, e.g. eps_p * D_pore for pore diffusion)

Uses the laminar flat-plate similarity coefficient and the exact slab
result, both checked against the 2-D conjugate simulation in this repo.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sorbbl import Case  # noqa: E402
from sorbbl import models as M  # noqa: E402

BI_EQUAL = float(M.BI_EQUAL_SPLIT)   # 2.2414: air and sorbent contribute equally


def report(c: Case, alpha: float | None = None, T: float = 298.15, M_mol: float = 0.018015) -> str:
    lines = []
    add = lines.append
    add(f"flow        U = {c.U:g} m/s over L = {c.L*100:g} cm   Re_L = {c.Re_L:,.0f}   Sc = {c.Sc:.3f}")
    if c.Re_L > 5e5:
        add("            WARNING: Re_L > 5e5, the boundary layer is probably turbulent; "
            "laminar results below underestimate k.")
    add(f"air side    k_avg = {c.k_avg*100:.3f} cm/s   Sh_avg = {c.Sh_avg:.1f}   "
        f"(similarity; the 2-D solution with axial diffusion is ~3 % higher)")
    add(f"            equivalent film Dg/k: {c.Dg/c.k_avg*1e3:.2f} mm plate-average, "
        f"{float(c.film_thickness(c.L/2))*1e3:.2f} mm at mid-plate, "
        f"{float(c.film_thickness(c.L))*1e3:.2f} mm at trailing edge")
    add(f"            99 % concentration layer: {float(c.delta99_c(c.L/2))*1e3:.2f} mm at mid-plate, "
        f"{float(c.delta99_c(c.L))*1e3:.2f} mm at trailing edge")
    add(f"sorbent     Ls = {c.Ls*1e6:.1f} um   K = {c.K:.3g}   Ds = {c.Ds:.3g} m2/s   "
        f"Ps = K*Ds = {c.Ps:.3g} m2/s  (Ps/Dg = {c.Ps/c.Dg:.3g})")
    Bi = c.Bi
    share = float(M.gas_share(Bi)[0])
    add(f"Biot        Bi = k_avg Ls / (K Ds) = {Bi:.3g}")
    add(f"            share of the (late-time) uptake time caused by the air boundary layer: "
        f"{share*100:.0f} %")
    Ls_star = BI_EQUAL * c.Ps / c.k_avg
    add(f"            crossover thickness Ls* (equal split) = {Ls_star*1e6:.1f} um "
        f"-> your layer is {'THICKER (sorbent-limited side)' if c.Ls > Ls_star else 'THINNER (boundary-layer-limited side)'}")
    tstar = c.K * c.Ps / (np.pi * c.k_avg ** 2)
    add(f"            early times t < t* = K Ps/(pi k^2) = {tstar:.3g} s: the air side dominates "
        "regardless of Bi (matters for short cycles)")
    tau_ser = c.t_ldf_series
    tau_long = M.long_time_constant(Bi, c.Ls, c.Ds)
    add(f"times       film-only K Ls/k = {c.t_gas:.3g} s   solid-only Ls^2/(3 Ds) = {c.t_solid/3:.3g} s")
    add(f"            LDF with both in series: 1/k_LDF = {tau_ser:.3g} s  (k_LDF = {1/tau_ser:.3g} 1/s)")
    add(f"            exact slowest-mode time constant: {tau_long:.3g} s")
    if alpha is not None:
        vk = np.sqrt(8.314 * T / (2 * np.pi * M_mol))
        k_int = alpha * vk
        add(f"interface   Hertz-Knudsen k_int = alpha*sqrt(RT/2piM) = {k_int:.3g} m/s "
            f"({k_int / c.k_avg:.3g} x k_air) -> "
            f"{'negligible' if k_int > 20 * c.k_avg else 'NOT negligible'}")
    if share > 0.67:
        verdict = "the AIR BOUNDARY LAYER is the bottleneck"
    elif share < 0.33:
        verdict = "DIFFUSION INSIDE THE SORBENT is the bottleneck"
    else:
        verdict = "MIXED control: both matter"
    add(f"verdict     {verdict}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--U", type=float, default=2.0, help="free-stream velocity [m/s]")
    p.add_argument("--L", type=float, default=0.10, help="plate length in flow direction [m]")
    p.add_argument("--Ls", type=float, default=200e-6, help="sorbent layer thickness [m]")
    p.add_argument("--K", type=float, default=1.0e4, help="isotherm slope dq/dc (volume basis) [-]")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--Ds", type=float, help="apparent diffusivity in sorbent [m2/s]")
    g.add_argument("--Ps", type=float, help="sorbent permeance K*Ds [m2/s]")
    p.add_argument("--nu", type=float, default=1.56e-5, help="air kinematic viscosity [m2/s]")
    p.add_argument("--Dg", type=float, default=2.5e-5, help="vapour diffusivity in air [m2/s]")
    p.add_argument("--alpha", type=float, default=None,
                   help="sticking/accommodation coefficient for an interface-kinetics check")
    a = p.parse_args(argv)
    Ds = a.Ds if a.Ds is not None else (a.Ps / a.K if a.Ps is not None else 3e-10)
    c = Case(U=a.U, L=a.L, nu=a.nu, Dg=a.Dg, Ls=a.Ls, K=a.K, Ds=Ds)
    print(report(c, a.alpha))


if __name__ == "__main__":
    main()
