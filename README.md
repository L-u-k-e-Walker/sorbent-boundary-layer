# sorbent-boundary-layer

**Is the air boundary layer, rather than diffusion inside the sorbent, what limits
adsorption and desorption on a flat sorbent surface in forced convection?**

This repo simulates air flowing over a flat plate coated with an active sorbent. It
solves the full transient 2-D conjugate problem: a laminar boundary layer in the air
coupled to diffusion inside the sorbent layer. It then measures how the resistance
splits between the air and the sorbent, and compares the result with the linear
driving force (LDF) model and its usual corrections.

![Three layers between moving air and the inside of a sorbent](figures/three_layers.png)

*The visual aid. Left: the three layers. Middle: a real 2-D simulation 45 s after a
step in humidity (Bi = 1, 24 % loaded). The air is coloured by vapour concentration, the
sorbent by loading, and the arrows show the Blasius velocity profile. Right: the profile
through all three layers at x = 5 cm. The air concentration and the sorbent loading are
drawn on the same equilibrium-equivalent scale, so the drop across each layer is its share
of the driving force. Note that the sorbent is drawn 15× taller than the air.*

---

## The questions, and what the simulations say

Base case unless stated: water vapour in air at 25 °C (ν = 1.56×10⁻⁵ m²/s,
D_g = 2.5×10⁻⁵ m²/s, Sc = 0.62). Free stream U = 2 m/s over a plate of length L = 10 cm
(Re_L = 12 800, laminar). Sorbent layer L_s = 200 µm on an impermeable substrate, linear
isotherm q = K c with K = 10⁴. The sorbent's internal diffusivity D_s is varied.

The whole problem is governed by one number, the **mass Biot number**:

```
Bi = k L_s / (K D_s) = (sorbent resistance) / (air-film resistance) = (L_s / δ_film) · (D_g / P_s)
```

- k is the air-side mass-transfer coefficient.
- δ_film = D_g/k is the equivalent stagnant-film thickness.
- P_s = K·D_s is the sorbent's *permeance*: its diffusive conductance expressed against a
  gas-phase concentration difference. For a sorbent whose internal transport is pore
  diffusion, P_s ≈ ε_p·D_pore, independent of K.

### 1. "I think surface transport may be limiting the rate of desorption or adsorption."

**Sometimes, and you can tell in advance which regime you are in.** The air
boundary layer and the sorbent are resistances in series. The air side contributes half
of the uptake time when **Bi = 2.24**: exactly λ tan λ with λ = π/(2√2), from the slowest
mode of a slab with a film.

| Bi | air-side share of the late-time constant, 2-D sim | same, exact slab | t₅₀ (s), 2-D |
|---|---|---|---|
| 0.1 | 95 % | 96 % | 89 |
| 1 | 67 % | 70 % | 114 |
| 3 | 40 % | 42 % | 166 |
| 10 | 16 % | 17 % | 342 |
| 100 | 2 % | 2 % | 2 570 |

Two consequences:

- **Thin, permeable coatings are boundary-layer-limited.** The crossover thickness is
  `L_s* = 2.24 · (P_s/D_g) · δ̄_film`, where δ̄_film ≈ 1.6 mm is the plate-averaged film in the
  base case. For a macroporous coating (P_s/D_g ≈ 0.1) that is about 350 µm at 2 m/s. For a
  Knudsen- or surface-diffusion-limited sorbent (P_s/D_g ≈ 0.01) it is about 35 µm.
  See [regime_map.png](figures/regime_map.png).
- **At short times the air side always dominates, whatever Bi is.** Right after a step,
  the sorbent behaves like a semi-infinite sink with conductance P_s/√(π D_s t), so the
  boundary layer controls until `t* = K·P_s/(π k²) = (L_s²/D_s)/(π Bi²)`. For rapid cycling
  (cycle time below t*) the boundary layer matters even for a sorbent that is
  "diffusion-limited" in a slow test. See [resistance_split.png](figures/resistance_split.png), panel a.

### 2. "What the linear driving force does not account for in flat-plate forced convection is the boundary-layer effect."

**Correct for the solid-only LDF. Adding a film resistance in series fixes most of it,
provided the film coefficient comes from the flat-plate solution.**

The table compares the predicted time to 50 % uptake (model / 2-D):

| Bi | solid-only LDF (`k = 3D_s/L_s²`) | exact solid diffusion, no BL | LDF + film in series | 1-D slab + plate-avg. film | local k(x) strips |
|---|---|---|---|---|---|
| 0.1 | **0.03** | 0.03 | 1.01 | 1.01 | 1.21 |
| 1 | **0.26** | 0.22 | 1.02 | 1.01 | 1.20 |
| 10 | 0.85 | 0.72 | 1.10 | 1.01 | 1.09 |
| 100 | 1.13 | 0.96 | 1.16 | 1.00 | 1.01 |

- **Solid-only models assume the surface is in equilibrium with the bulk air.** At
  Bi ≤ 1 they predict uptake 4–30× too fast, and even at Bi = 10 they are 15–30 % too
  fast. The exact solid-diffusion solution fails in the same way, so the error comes from
  the missing boundary layer, not from the LDF approximation itself.
- **LDF with the film in series** (`1/k_LDF = K L_s/k̄ + L_s²/(3D_s)`, with k̄ the laminar
  flat-plate average `2 θ'(0) Re_L^½ D_g/L`) is within 1–16 % at t₅₀ and within 10 % at t₉₀.
  What remains at high Bi is the LDF's known short-time error (√t behaviour). That error is
  not caused by the boundary layer.
- **A 1-D slab with a uniform, plate-averaged film coefficient** matches the 2-D
  simulation to about 1 % at t₅₀ and about 5 % at t₉₀ for every Bi. This is the cheapest
  model that is right.
- **Using the local coefficient k(x) ∝ x^(−½) strip by strip makes the prediction worse,
  up to 45 % too slow at t₉₀.** The leading edge saturates first. After that, the boundary
  layer effectively restarts downstream of the saturated zone (an unheated-starting-length
  effect), so the downstream coefficient rises above the similarity value. The effective
  plate-average coefficient climbs to 1.26 k̄ near saturation. This is a genuine
  *conjugate* effect: local flat-plate correlations assume a uniform wall, and a loading
  sorbent is not one. See [conjugate_effect.png](figures/conjugate_effect.png).

### 3. "If the bulk had infinitely fast diffusion the surface must be in equilibrium at some level. How thick is that layer?"

**With D_s → ∞ the sorbent is uniform and in equilibrium with c_wall, the vapour
concentration of the air touching it. It is *not* in equilibrium with the bulk air.** The
whole driving force (c∞ − c_wall) then sits across an air layer a few millimetres thick:

- **99 % thickness** `δ₉₉ = 5.89 √(νx/U)` (Sc = 0.62). That is 3.7 mm at x = 5 cm and
  5.2 mm at the trailing edge for U = 2 m/s.
- **Equivalent stagnant film** `δ_film = D_g/k = x / (0.281 Re_x^½)`. That is 2.2 mm at mid-plate
  (1.6 mm plate-averaged). This is the thickness of still air that would give the same
  resistance.
- **It forms almost instantly and then stays.** For the first ~x/U (≈ 0.03 s) it grows like
  pure diffusion, √(π D_g t). It then locks onto the steady value. During uptake it thins
  slowly, to 2.0 → 1.6 → 1.3 mm at mid-plate for 20 → 50 → 80 % loading, as the saturated
  leading edge stops depleting the air.
- It scales as `√(x/U)`. Doubling the velocity thins it by √2. It is independent of the
  sorbent.

| U (m/s) | x (cm) | δ₉₉ (mm) | film D_g/k, no-slip (mm) | film, perfect slip (mm) |
|---|---|---|---|---|
| 0.5 | 5 | 7.36 | 4.45 | 2.80 |
| 1 | 5 | 5.21 | 3.14 | 1.98 |
| 2 | 1 | 1.65 | 0.99 | 0.63 |
| 2 | 5 | 3.68 | 2.22 | 1.40 |
| 2 | 10 | 5.21 | 3.14 | 1.98 |
| 5 | 5 | 2.33 | 1.41 | 0.89 |
| 5 | 20 | 4.66 | 2.81 | 1.77 |

(The full table is in [results/layer_thickness.json](results/layer_thickness.json). See also
[layer_thickness.png](figures/layer_thickness.png).)

With finite D_s, a second, *solid-side* layer appears: the sorbent near the surface that
has equilibrated with c_wall. Its depth grows as √(π D_s t) until it reaches the substrate.

### 4. "Is the concentration gradient in the adsorbate the bottleneck?"

**Only when Bi ≳ 2.2, and even then only after t\*.** You can put your own sorbent on the
regime map ([regime_map.png](figures/regime_map.png)) or run the calculator:

```bash
python scripts/bottleneck.py --U 2 --L 0.1 --Ls 200e-6 --K 1.5e4 --Ds 1.1e-11
```

As a rough illustration, take a silica-gel layer whose transport is surface diffusion
(D_s ≈ 1.1×10⁻¹¹ m²/s at 25 °C from the Sakoda–Suzuki correlation, K ≈ 1.5×10⁴ from an
isotherm slope). Both numbers are estimates. This gives Bi ≈ 19, so about 90 % of the late
time is in the sorbent and the gradient in the adsorbate *is* the bottleneck. Thinning the
layer below about 25 µm, or raising P_s with macroporosity, would move it to the
boundary-layer side. A 100 µm macroporous coating (P_s/D_g ≈ 0.1) gives Bi ≈ 0.6, and
about 80 % of the time is in the air.

### 5. "Does the no-slip assumption necessarily imply a surface transport resistance?"

**No. The no-slip condition makes the resistance larger, but it does not create it.** The
resistance exists because:

1. the wall is impermeable, so the *normal* velocity is zero at the surface with or
   without slip, and the last stretch must be crossed by molecular diffusion;
2. each parcel of air spends only a finite time near the surface.

To show this, the same problem was run with perfect slip (plug flow, u = U all the way to
the wall). See [slip_vs_noslip.png](figures/slip_vs_noslip.png).

- With perfect slip the mass-transfer coefficient is `Sh_x = √(Pe_x/π)`, which is
  penetration theory. That is **1.59× the no-slip value** at Sc = 0.62 (film 1.40 mm
  instead of 2.22 mm), but it is still finite.
- For a sorbent with Bi = 0.3, the time to 50 % uptake is 95 s with no-slip, 59 s with
  perfect slip, and 7.4 s with no air-side resistance at all. **Most of the resistance
  survives removing the no-slip condition.**
- What no-slip changes is the scaling. Slow fluid near the wall lets the concentration
  layer grow thicker: Sh ∝ Re^½ Sc^⅓ instead of Re^½ Sc^½. Turbulence does not remove the
  resistance either, because a viscous/diffusive sublayer remains at the wall.
- Molecular slip is irrelevant here (Knudsen number λ/δ ≈ 70 nm / 2 mm ≈ 3×10⁻⁵).
- **Interface kinetics are a third resistance in series, and here a negligible one.**
  Hertz–Knudsen gives `k_int = α √(RT/2πM) = 148 α m/s` for water at 25 °C, against
  k ≈ 0.016 m/s for the air. The surface step would only matter if the
  sticking/accommodation coefficient α were below about 10⁻⁴.

---

## Model

**Air** (0 < x < L, 0 < y < H): transient advection–diffusion of vapour,
`∂c/∂t + u·∇c = D_g ∇²c`, including axial diffusion. The velocity is Blasius (no-slip) or
uniform (slip). It enters as face fluxes from the stream function at cell corners, so
the discrete flow is exactly divergence-free. Boundary conditions: c = c∞ at the inlet
and far field, outflow at x = L.

**Sorbent** (−L_s < y < 0): `∂q/∂t = D_s ∇²q`. The substrate is impermeable and the
plate edges are sealed.

**Interface** (y = 0): flux continuity, and q = K c_wall (local equilibrium). Optionally a
finite interfacial rate `N = k_int (c_wall − q/K)` is used instead.

**Numerics.** Finite volumes on stretched grids: geometric in x from the leading edge,
2 µm first air cell, L_s/1000 first sorbent cell. x-convection uses linear upwind and
y-convection is hybrid. Time stepping is variable-step BDF2 (30 steps per doubling of
Δt), with a sparse direct LU per step size. The default grid is 160 × (80 + 50). A full
run to 99 % uptake takes about 5 s.

**Reduced models compared** ([sorbbl/models.py](sorbbl/models.py)):
- solid-only LDF;
- LDF + film in series;
- exact slab with uniform film (Crank eigen-series plus a semi-infinite short-time limit);
- strip model with local k(x).

## Validation ([figures/validation.png](figures/validation.png), [results/validation.json](results/validation.json))

| check | result |
|---|---|
| Blasius f″(0), displacement constant | 0.332057, 1.72079 |
| Pohlhausen θ′(0) at Sc = 1 equals f″(0); slip gives √(Sc/π) | to 10⁻⁶ |
| 2-D local Sh_x over a perfect sink vs similarity, mid-plate | 0.05 % (no-slip), 0.002 % (slip) |
| plate-averaged k with axial diffusion off | 0.02 % of similarity |
| plate-averaged k with axial diffusion on | +2.8 % (real leading-edge effect that similarity theory omits) |
| sorbent-limited uptake (Bi = 1000) vs exact slab | max \|ΔF\| = 1.3×10⁻³ |
| grid + time-step convergence (t₁₀, t₅₀, t₉₀, late-time constant) | default within 0.3 % of 2× finer |
| interface flux integrated over time vs sorbent inventory (Bi = 1) | 4×10⁻⁵ |

`pytest` runs 22 tests in about 2 s.

## Figures

| file | shows |
|---|---|
| [three_layers.png](figures/three_layers.png) | the three layers (visual aid) |
| [uptake_vs_models.png](figures/uptake_vs_models.png) | uptake curves, 2-D vs reduced models, Bi = 0.1–100 |
| [model_error_vs_Bi.png](figures/model_error_vs_Bi.png) | t₅₀ and t₉₀ error of each model vs Bi |
| [resistance_split.png](figures/resistance_split.png) | air-side share of the driving force over time; share of uptake time vs Bi |
| [conjugate_effect.png](figures/conjugate_effect.png) | effective k during uptake; why local-k strips are too slow |
| [layer_thickness.png](figures/layer_thickness.png) | δ₉₉ and film thickness with D_s → ∞: field, profiles, along x, over time |
| [slip_vs_noslip.png](figures/slip_vs_noslip.png) | velocity, concentration, k(x) and uptake for no-slip vs perfect slip |
| [regime_map.png](figures/regime_map.png) | air-side share vs layer thickness and sorbent permeance; crossover thickness vs U |
| [validation.png](figures/validation.png) | solver checks |

## Run it

```bash
conda env create -f environment.yml      # env "sorbbl" (python 3.12, numpy, scipy, matplotlib, pytest)
conda activate sorbbl
pip install -e . --no-deps
pytest                                   # ~2 s
python scripts/run_all.py                # all results + figures, ~5 min
python scripts/bottleneck.py --help      # regime calculator for your own plate/sorbent
```

```python
from sorbbl import Case
from sorbbl.runs import run_2d
c = Case(U=2.0, L=0.1, Ls=200e-6, K=1e4).with_Bi(1.0)   # or Case(..., Ds=...)
r = run_2d(c)                                           # r.t, r.F, r.j, r.c_wall, r.w_surf, ...
print(c.Bi, r.t_at(0.5))
```

## Assumptions and limits

- **Isothermal.** This is the most important omission. The heat of adsorption has its own
  boundary layer, and with Le = α/D_g ≈ 0.9 it is about as thick as the vapour layer. In
  real desiccant systems heat removal often co-limits. A coupled energy balance is the
  natural next step.
- **Linear isotherm.** Adsorption and desorption are exact mirror images here
  (c → 1 − c). For a nonlinear isotherm, use the local slope K = dq/dc in Bi. A favourable
  (type I) isotherm makes K large at low loading, which pushes desorption towards the
  sorbent-limited side.
- **Laminar, external flow over a single plate** (Re_L < 5×10⁵). The free stream is not
  depleted. In channels (desiccant wheels, monoliths) the bulk concentration changes
  along the flow. The Biot reasoning carries over with a fully developed Sh in place of the
  flat-plate value.
- **Dilute vapour.** Stefan flow (blowing) is neglected. It is a correction of order
  y_v/2, about 1 % at room humidity.
- **Homogeneous sorbent** with one apparent diffusivity. Bidisperse particles in a binder
  need two-scale diffusion.

## Layout

```
sorbbl/          blasius.py    Blasius + Pohlhausen similarity solutions
                 case.py       parameters and dimensionless groups (Bi, film, δ99, …)
                 conjugate2d.py  transient 2-D conjugate FV solver
                 models.py     LDF, film+LDF, exact slab, strip model, gas share
                 runs.py       standard settings and post-processing
                 plotting.py   figure style
scripts/         01–06 studies, run_all.py, bottleneck.py
figures/         all figures
results/         CSV / JSON numbers behind the figures
tests/           pytest suite
```
