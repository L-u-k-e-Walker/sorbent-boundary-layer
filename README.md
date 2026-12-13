# sorbent-boundary-layer

**Is the air boundary layer, rather than diffusion inside the sorbent, what limits
adsorption and desorption on a flat sorbent surface in forced convection?**

This repo simulates air flowing over a flat plate coated with an active sorbent. It
solves the full transient 2-D conjugate problem: a laminar boundary layer in the air
coupled to diffusion inside the sorbent layer. It then measures how the resistance
splits between the air and the sorbent, and compares the result with the linear
driving force (LDF) model and its usual corrections.

The first part is isothermal with a linear isotherm, which isolates the mass-transfer
question. The second part ([Water vapour and the heat of adsorption](#water-vapour-and-the-heat-of-adsorption))
is specific to water: nonlinear isotherms, the heat of adsorption, and temperature
profiles through the same layers.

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

**For water, the heat of adsorption changes the answer.** On a coated sheet that is not
cooled, the gradient inside the coating takes only about 10 % of the driving force. The
surface being hotter than the air takes 40–55 %, and that heat also has to leave through
the boundary layer. See the [water section](#water-vapour-and-the-heat-of-adsorption).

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

## Water vapour and the heat of adsorption

![Water vapour through the layers, projected onto the isotherm](figures/layers_on_isotherm_silica.png)

*The profile through the layers, with each value carried down onto the isotherm. Silica-gel-like
coating, 25 % loaded, 25 °C / 50 % RH air at 2 m/s, x = 5 cm, adiabatic sheet.*

- **a. Vapour pressure.** Blue is the air and orange is the vapour pressure in the
  coating's pores. In the coating, the dashed orange line is the pressure the local
  loading would exert at the air temperature.
- **b. Temperature** through the same layers.
- **c. Isotherm.** The dotted verticals carry each value from panel a down to the
  isotherm:
  - **B**, the bulk air, gives the loading the LDF model aims for, q*.
  - **W**, the surface, sits on the isotherm *at the surface temperature*.
  - **W′** is the same loading at the air temperature.
  - **M** is the column-mean loading.
- **The coloured bar** is the LDF driving force in pressure units, p∞ − p\*(q̄, T∞),
  split into the three gaps:
  - air boundary layer: B → W;
  - heat of adsorption: W → W′;
  - sorbent gradient: W′ → M.
- **d. Isobar** at the wall vapour pressure, showing the loading the hot surface gives up.

The same figure for a step isotherm is in
[layers_on_isotherm_step.png](figures/layers_on_isotherm_step.png).

**Setup** ([sorbbl/water.py](sorbbl/water.py), [sorbbl/thermal2d.py](sorbbl/thermal2d.py)):

- **Coating:** a 200 µm macroporous water-sorbent coating.
  - ρ_s = 650 kg/m³, ε = 0.4, pore permeance P_s = 0.1 D_g.
  - λ_s = 0.2 W/m K, c_p = 900 J/kg K.
- **Substrate:** 100 µm aluminium.
- **Air:** the same plate and flow as above.
- **Isotherms:** Dubinin–Astakhov, with A = RT ln(p_sat/p) and q = q_m exp[−(A/E)ⁿ].
  This makes the isosteric heat thermodynamically consistent: Q_st = ΔH_vap + A(q).
  Two shapes are used:
  - silica-gel-like, gradual (q_m = 0.40, E = 3.0 kJ/mol, n = 1.1);
  - MOF-like, with a step at RH 0.3 (q_m = 0.35, n = 6).

  **These parameters are illustrative shapes, not fits to a specific material.** Pass
  your own q_m, E, n to `DAIsotherm`.
- **Energy:** the coating obeys `C(q) ∂T/∂t = ∇·(λ_s∇T) + ρ_s Q_st/M ∂q/∂t`. The air
  temperature is advected and conducted through the same Blasius layer, and the
  aluminium conducts in x and y.
- **Back face of the aluminium:** either adiabatic (a sheet, or one coated on both sides)
  or held at a fixed temperature (a coated heat-exchanger wall).
- **Vapour transport:** vapour diffuses down the *partial-pressure* gradient, as it must
  at constant total pressure. Using molar density instead would add a spurious flux down
  the temperature gradient.

### What changes with the heat of adsorption

**1. The boundary layer limits twice.** It carries the vapour in, and it carries the heat
of adsorption out, through the same few millimetres of air (Le = α/D_g = 0.88, so the
thermal layer is as thick as the vapour layer). The coating and the aluminium are
practically isothermal: under 0.1 K across them, because λ/L ≫ h. All of the
temperature drop is in the air, 12 K at the moment shown above. Mid-plate budget of the
LDF driving force at 25 / 50 / 90 % uptake ([thermal_budget.png](figures/thermal_budget.png)):

| | air boundary layer | heat of adsorption | sorbent gradient |
|---|---|---|---|
| silica, adiabatic sheet | 49 / 41 / 31 % | 41 / 48 / 55 % | 9 / 12 / 15 % |
| silica, wall held at 25 °C | 72 / 69 / 64 % | < 1 % | 28 / 30 / 35 % |
| step, adiabatic sheet | 41 / 39 / 27 % | 48 / 48 / 55 % | 11 / 13 / 18 % |
| step, wall held at 25 °C | 75 / 70 / 60 % | < 1 % | 25 / 30 / 40 % |

**2. Uptake slows by 1.5–1.8× on a sheet, and not at all on a cooled wall**
([thermal_uptake.png](figures/thermal_uptake.png)). Air at 25 °C / 50 % RH, 2 m/s:

| isotherm | thermal condition | t₅₀ (s) | t₉₀ (s) | peak surface T (plate avg.) |
|---|---|---|---|---|
| silica-like | isothermal (no Q_st) | 154 | 486 | – |
| silica-like | adiabatic sheet | 224 (×1.46) | 874 | 39.2 °C at 35 s |
| silica-like | wall held at 25 °C | 154 (×1.00) | 488 | 25.6 °C |
| step | isothermal (no Q_st) | 370 | 933 | – |
| step | adiabatic sheet | 672 (×1.81) | 1 715 | 31.3 °C at 36 s |
| step | wall held at 25 °C | 372 (×1.01) | 937 | 25.3 °C |

- **The step isotherm suffers more.** A surface only 9 K above the air (33.9 °C) already
  sees RH < 0.3 at p∞, which is below the step, so the uptake regulates itself. The
  surface heats until it sits just on the step.
- **Cooling works because the heat path through the aluminium bypasses the air.** A thin
  coating on a cooled wall, the coated-heat-exchanger design, removes the thermal penalty
  completely. What remains is the isothermal problem of the first part of this README.

**3. The surface rides a "Lewis line"** ([lewis_path.png](figures/lewis_path.png)). The
heat and mass boundary layers are both similarity solutions, so k/h = D_g θ′(Sc) / (λ_a θ′(Pr))
is the same at every x. A quasi-steady surface therefore satisfies

```
h (T_s − T∞) = Q_st k (p∞ − p_s) / (R T∞)
```

This is a straight line through the inlet state on a psychrometric chart: the
adsorption analogue of the wet-bulb line.

- Its dry-surface end is ΔT = 27 K above the air, which bounds the surface temperature.
- The simulated surface starts below the line while the sheet's heat capacity is being
  charged (about 30 s). It joins the line near the peak and then slides back along it to
  the inlet state as the coating fills, crossing isosteres on the way.
- Along the plate the points fan off the line. The aluminium conducts heat along x over
  √(λ_Al t_Al / h) ≈ 3.4 cm, so it warms the loaded leading edge and cools the hot
  downstream region.

**4. Regeneration is held back by the heat of desorption**
([regeneration.png](figures/regeneration.png)). The coating is equilibrated at 25 °C /
50 % RH, then purged with 60 °C air of the same humidity ratio (p_v = 1.58 kPa, RH 8 %):

| isotherm | heat supply | t₅₀ (s) | t₉₀ (s) | surface T at t₅₀ |
|---|---|---|---|---|
| silica-like | 60 °C air only, adiabatic sheet | 122 | 308 | 45.0 °C |
| silica-like | same, Q_st switched off | 58 | 119 | 56.2 °C |
| silica-like | back face held at 60 °C | 25 | 80 | 59.6 °C |
| step | 60 °C air only, adiabatic sheet | 188 | 392 | 43.4 °C |
| step | same, Q_st switched off | 78 | 135 | 57.7 °C |
| step | back face held at 60 °C | 39 | 91 | 59.4 °C |

- **With air-only heating, the heat of desorption doubles the regeneration time**
  (×2.1 silica, ×2.4 step). Desorption cools the surface 15–17 K below the purge air,
  onto the desorption Lewis line, which runs to the saturation curve.
- **Heating through the wall is 5× faster than heating with the purge air.** The heat no
  longer crosses the boundary layer, so the boundary layer is left as a mass-only
  resistance. A wall-heated coating first heats at nearly constant loading, and its pore
  pressure peaks at about 9 kPa.

**Numerics of the water solver.**

- Same finite-volume grid and flow as the isothermal solver.
- Unknowns: vapour (as p/RT∞) and temperature in the air and the pores, plus temperature
  in the aluminium.
- Newton iteration on the nonlinear storage terms, with sparse LU.
- Variable-step BDF2 with local error control on air vapour, temperatures and
  column-averaged loading. The control is needed for the step isotherm: each column stops
  desorbing abruptly, and a fixed step schedule undershoots there.

Validation ([thermal_validation.png](figures/thermal_validation.png),
[results/thermal_validation.json](results/thermal_validation.json)):

| check | result |
|---|---|
| heated wall, local Nu_x / Re_x^½ vs Pohlhausen θ′(0; Pr = 0.71) | +1.2 % at mid-plate (same leading-edge axial-conduction excess as on the mass side) |
| Henry isotherm, no heat, no substrate vs the isothermal solver | t₁₀, t₅₀, t₉₀ agree to 3×10⁻⁵ |
| Q_st from the isotherm vs numerical Clausius–Clapeyron; dq/dp, dq/dT vs finite differences | 10⁻⁵ |
| vapour balance, wall flux vs inventory (silica, adiabatic) | 0.989 / 0.9969 / 0.99905 at rtol 4×10⁻² / 10⁻² / 2.5×10⁻³ |
| energy balance, heat released = to air + stored | 0.989 / 0.9969 / 0.99906, same runs |
| grid 70 → 100 → 150 x-cells (with y refined in step) | t₅₀, t₉₀ within 0.15 %, peak T within 0.03 K |

The balance residual is the trapezoid quadrature of the diagnostic. It shrinks as O(Δt²),
in proportion to rtol.

---

## Model (isothermal study)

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

`pytest` runs 29 tests (22 isothermal, 7 water/thermal) in about 15 s.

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
| [layers_on_isotherm_silica.png](figures/layers_on_isotherm_silica.png), [_step](figures/layers_on_isotherm_step.png) | water: profile through the layers carried down onto the isotherm and isobar; driving-force budget |
| [thermal_uptake.png](figures/thermal_uptake.png) | water uptake and surface temperature: isothermal vs adiabatic sheet vs cooled wall |
| [thermal_budget.png](figures/thermal_budget.png) | share of the driving force spent in the air, on heat, in the sorbent, vs uptake |
| [lewis_path.png](figures/lewis_path.png) | surface state on a psychrometric chart: Lewis line, isosteres, adsorption and regeneration |
| [regeneration.png](figures/regeneration.png) | regeneration with 60 °C air: with and without heat of desorption, air- vs wall-heated |
| [thermal_validation.png](figures/thermal_validation.png) | water solver checks |

## Run it

```bash
conda env create -f environment.yml      # env "sorbbl" (python 3.12, numpy, scipy, matplotlib, pytest)
conda activate sorbbl
pip install -e . --no-deps
pytest                                   # ~15 s
python scripts/run_all.py                # all results + figures, ~15 min
python scripts/bottleneck.py --help      # regime calculator for your own plate/sorbent
```

```python
from sorbbl import Case
from sorbbl.runs import run_2d
c = Case(U=2.0, L=0.1, Ls=200e-6, K=1e4).with_Bi(1.0)   # or Case(..., Ds=...)
r = run_2d(c)                                           # r.t, r.F, r.j, r.c_wall, r.w_surf, ...
print(c.Bi, r.t_at(0.5))

from sorbbl import ThermalCase, ThermalConjugate2D           # water + heat of adsorption
from sorbbl.water import DAIsotherm
iso = DAIsotherm("my sorbent", q_m=0.35, E=3000.0, n=2.0)  # your fitted D-A parameters
tc = ThermalCase(isotherm=iso, back="adiabatic")           # or back="cooled", T_back=...
rt = ThermalConjugate2D(tc).run(5000.0, F_stop=0.99)       # rt.F, rt.T_wall, rt.p_wall, ...
print(rt.t_at(0.5), rt.plate_avg(rt.T_wall).max() - 273.15)
```

## Assumptions and limits

- **The Biot study (questions 1–5) is isothermal with a linear isotherm.** Adsorption and
  desorption are exact mirror images there (c → 1 − c). For a nonlinear isotherm, use the
  local slope K = dq/dc in Bi. The water section drops both assumptions.
- **Water section.**
  - Constant air properties at the inlet temperature; no buoyancy.
  - Local equilibrium inside the pores, with no micropore or crystal kinetics.
  - The adsorbed phase is given the heat capacity of liquid water.
  - Pore-gas storage is taken at T∞, which is negligible (about 10⁻⁴ of the adsorbed
    inventory).
  - The isotherm parameters are illustrative shapes. Real silica gels and MOFs, and
    their hysteresis, need fitted parameters.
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
                 conjugate2d.py  transient 2-D conjugate FV solver (isothermal, linear)
                 water.py      water p_sat, latent heat, Dubinin-Astakhov isotherms, Q_st
                 thermal2d.py  non-isothermal water solver (vapour + heat, Newton, adaptive BDF2)
                 models.py     LDF, film+LDF, exact slab, strip model, gas share
                 runs.py       standard settings and post-processing
                 plotting.py   figure style
scripts/         01–06 isothermal study, 07–09 water + heat, run_all.py, bottleneck.py
figures/         all figures
results/         CSV / JSON numbers behind the figures
tests/           pytest suite
```
