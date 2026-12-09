# Avalanche Simulator — Plan

An interactive, physically based snow avalanche simulator that runs in the browser.
The user cuts or damages a buried weak layer and watches whether the slab fractures,
releases, and flows.

Priorities, in order: **1. performance, 2. physical accuracy/realism, 3. visuals.**

---

## Core decisions

| Topic | Decision | Why |
|---|---|---|
| Method | **MLS-MPM** (Moving Least Squares Material Point Method) | Handles fracture, large deformation, and granular flow in one framework. Research standard for slab avalanche release (Gaume et al. 2018). |
| Compute | **GPU, WebGPU compute shaders (WGSL)** | A CPU/WASM path is 10–100× too slow for the particle counts needed. |
| Host language | **Rust + `wgpu`** compiled to WASM (wasm-bindgen) | One codebase for web and native. Native builds give a fast dev loop, GPU debugging/profiling, and headless tests. |
| UI | **TypeScript (Vite)** | Controls, pointer input, panels. Talks to Rust through a small, coarse-grained API. |
| Rendering | **Done in Rust/wgpu**, drawing into the page's `<canvas>` | Particle data never leaves the GPU, so there are no GPU→JS copies. |
| Dimension | **2D first**, then 3D | Gets the snow physics and fracture right cheaply. A 2D slope cross-section is exactly the geometry of the Propagation Saw Test. |
| Target hardware | Laptops with integrated GPUs (eventually) | Quality settings (particle count, substeps) scale up on better GPUs. |

### Rust + wgpu vs TypeScript + WebGPU: performance

- The **GPU work is identical**: same WGSL shaders, same browser WebGPU implementation, same driver.
- The only extra cost is the **WASM→JS boundary per WebGPU API call** (wgpu's web backend calls the
  browser's WebGPU through web-sys). Rough cost is ~0.1–1 µs per call.
- Budget: ~4–5 dispatches per substep × 20–100 substeps per frame gives ~100–500 calls per frame,
  so **≲0.5 ms per frame worst case**. The GPU solver will take several ms per frame, so the
  boundary cost is noise.
- Rules that keep the overhead negligible:
  - Pre-create all pipelines, buffers, and bind groups.
  - Record one command encoder per frame, with all substeps in as few compute passes as possible.
  - Never read particle data back to the CPU in the hot loop. Interaction (cuts) is uploaded as
    small parameter buffers.
- Other costs to watch:
  - **WASM bundle size** (wgpu adds some weight). Use release builds with `opt-level="z"`/LTO and `wasm-opt`.
  - Ownership and async handling at the JS↔Rust boundary.
  - wgpu's API may lag newly shipped browser features (e.g. subgroups) by a release or two.

---

## Architecture

```
avalanche-simulator/
├── crates/
│   ├── sim-model/       # Pure Rust: terrain, snow materials, layered scene, time step, settling schedule
│   ├── sim-core/        # Rust: wgpu device setup, buffers, WGSL shaders, step loop, renderer
│   │   └── shaders/     # *.wgsl (p2g, grid_update, g2p, render)
│   ├── sim-ref/         # Rust: CPU reference MPM solver (f64), for validating the GPU solver
│   ├── sim-native/      # Native winit app + headless benchmark/test runner
│   └── sim-wasm/        # wasm-bindgen wrapper exposing the JS API
└── web/                 # TypeScript + Vite UI
```

### JS API (coarse-grained)

```ts
const sim = await Simulator.create(canvas, params);
sim.frame(dtSeconds);            // runs N substeps + render
sim.applyCut(polyline, depth);   // damage the weak layer along a path
sim.reset();                     // restore the initial snapshot (GPU buffer copy)
sim.setParams(partialParams);    // slope angle, snow properties, quality
sim.stats();                     // fps, particle count, substeps, released mass
```

---

## Physics model

- **Solver:** MLS-MPM with quadratic B-spline weights and an APIC-style affine velocity field.
- **P2G scatter:** WGSL has no float atomics, so use **fixed-point `atomic<i32>`** for grid
  mass and momentum (as in WebGPU-Ocean). Particle sorting/binning is a later optimisation.
- **Constitutive model** (implemented, Phase 2):
  - Hencky (log-strain) elasticity via closed-form 2×2 SVD.
  - **Cohesive Modified Cam-Clay** yield surface `(1+2β)q² + M²(p+βp0)(p−p0) ≤ 0`
    (Gaume et al. 2018) with hardening `p0 = K·sinh(ξ·max(−α,0))`, α = log J_plastic.
    Return mapping = energy-norm closest point (associative): low-pressure failure dilates and
    softens, high-pressure failure compacts and hardens (collapse).
  - **Damage** D accumulates with plastic strain (per-material softening strain) and scales the
    Cam-Clay strength by (1−D). Fully damaged snow becomes **cohesionless granular debris**
    (Drucker–Prager cone `q ≤ M_res·p`, residual friction angle; stress-free in tension).
    This stage was needed: without it, failed weak-layer snow either re-hardened and re-cohered,
    or became a void the slab collapsed onto, and nothing ever slid.
- **Snowpack:** base / weak layer / slab, each with its own material (`sim-model::presets`).
- **Weak layer:** modelled as a **0.3 m weak zone** (≥ 3 cells at dx 0.1). At 1 cell thick,
  MPM's grid coupling glued the slab to the base across a sawn gap and the layer could not
  localise shear. Thinner at higher resolution is possible but needs re-calibration.
- **Settling:** the snowpack starts stress-free; the first 2 s ramp gravity up with damping and
  plasticity off, then the settled state becomes the reset snapshot.
- **Triggering:** the saw removes particles under the brush (optionally weak layer only, like a
  PST). Holding the pointer grows the brush.
- **Time step:** CFL- and elastic-wave-limited. Real snow stiffness (MPa) forces tiny steps, so
  stiffness scaling is a **quality knob** with its effect on accuracy documented (it slows crack speed).
- **Boundaries:** terrain as an SDF/heightfield collider with Coulomb friction; the domain is
  open at the outflow.

### Validation (what "accurate" means here)

- Reproduce **Propagation Saw Test critical cut lengths** from the literature, in 2D.
  Status (Phase 2, `sim-native --pst <weak_p0_kPa> <slope>`; 38°, 1 m slab, dx 0.1, 4 s per run):

  | weak p0 | behaviour |
  |---|---|
  | 6 kPa | spontaneous release (no trigger needed) |
  | 10 kPa | stable; any cut ≥ 0.1 m releases the slab |
  | 12 kPa (default) | critical cut ≈ 0.5–1 m |
  | 14 kPa | ≈ 2 m (propagates), release from 4 m |
  | 16 kPa | 2–4 m propagates, slab holds |
  | 20 kPa | stable even with an 8 m cut |
  | 10 kPa at **28°** | cracks propagate (up to 45% of the weak layer) but **no slide**: below the 30° residual friction |

  Field PSTs typically give 0.2–0.6 m; the default sits in the right order of magnitude.
  Not yet compared quantitatively (p0 is not directly the field shear strength).
- Crack propagation speed in the right range (tens of m/s).
  Status (3D, `sim-native --crack3 <weak_p0_kPa> [cut_m]`; default snowpack, 42°, 2 m full-width
  weak-layer saw; front = 1st/99th percentile of weak-layer particles with D ≥ 0.5):

  | weak p0 | behaviour |
  |---|---|
  | 9 kPa | whole weak layer fails within 50 ms (faster than the 10 ms sampling resolves) |
  | 11 kPa | downslope ≈ 13 m/s |
  | 13 kPa | upslope ≈ 18 m/s, downslope ≈ 12 m/s (then stops at the box's top wall) |
  | 15 kPa (default) | near-critical: ~150 ms delay, then downslope creep ≈ 4 m/s; slab releases |

  Relative to the material, this is the right physics: well-driven cracks run at 0.7–1.0× the
  slab's shear-wave speed (c_s ≈ 17 m/s for E = 0.2 MPa, ν 0.3, ρ 250), as Gaume et al. (2018)
  found. In absolute terms they are ~3× slower than field/lab values (20–50 m/s), because the
  stiffness is scaled down ~10× for the time step (wave speed ∝ √E). Realistic stiffness would
  need ~2.5× more substeps (dt 2.45 → ~1 ms) and a full re-calibration: a possible
  "accuracy mode" for fast GPUs, not the default.
- Runout compared against **AvaFrame** com1DFA (open-source depth-averaged model) on the same bed and
  release: matches its calibrated small-avalanche friction (see Phase 5).
- GPU solver matches the `sim-ref` CPU solver within tolerance on small scenes (automated test).

---

## Visual direction

- **Isometric diorama box** (3D phase): the simulation domain is shown as a cut-out block of
  mountain in an orthographic, isometric-style view that can be rotated.
  - The box's side walls show the **snowpack strata in cross-section** (slab, weak layer, base,
    ground), like a geological cutaway. The weak-layer fracture is visible on the walls.
  - Clean, stylised framing around physically based snow inside.
- **Snow look:** high albedo, soft subsurface-scattering feel, blue-tinted shadows, sparkle
  (glints), good sky and sun lighting with shadows.
- **Particle surface:** screen-space surface reconstruction (depth smoothing + normals), so it
  isn't rendered as dots.
- **Render-only detail sprites: tried, no gain.** 4 smaller sprites per particle, placed by its
  deformation gradient, with a narrower smoothing filter: lumpier ("cottage cheese"), crack edges
  no crisper; with the normal filter width, no visible difference. Positions derived from one
  particle add no information. Finer surface detail needs finer simulation (High quality) or
  independently advected detail particles.
- **Powder cloud:** removed. Sprite puffs read as a flat white haze that covered the whole slab,
  and fading in and out at a speed threshold looked wrong. A ray-marched density volume would be
  the way back, if ever. MPM doesn't model the suspension layer, so it would be visual only.
- Real-time ray tracing is out of scope while simulating. A progressive path-traced "cinematic
  replay" mode is a possible stretch goal.
- 2D phase: clean side-view cross-section with particles coloured by layer, damage, or velocity.

---

## Phases

### Phase 0 — Scaffolding ✅
Wasm bundle (release): ~62 KB gzipped. Placeholder 2D slope scene: ~0.3 ms GPU in Chrome on M5 Pro.
- [x] Cargo workspace (`sim-core`, `sim-ref`, `sim-native`, `sim-wasm`) + Vite TS app in `web/`.
- [x] wgpu device/surface on both native (winit) and web (canvas); clear-colour render.
- [x] Build script: `wasm-pack`/`wasm-bindgen` → `web/`, dev server with hot reload.
- [x] GPU timestamp queries / frame timing overlay.

### Phase 1 — 2D MLS-MPM on the GPU ✅
GPU matches the f64 CPU reference to <0.1 mm after 300 substeps. Headless benchmark
(`cargo run -p sim-native --release -- --bench`, M5 Pro, solver only, per 60 Hz frame):

| dx | particles | grid | substeps/frame | GPU ms/frame |
|---|---|---|---|---|
| 0.20 m | 3.3k | 320×200 | 15 | 0.3 |
| 0.10 m | 13k | 640×400 | 30 | 1.1 |
| 0.05 m | 53k | 1280×800 | 59 | 11.0 |

Notes for later: at dx 0.05 the dense-grid pass dominates (1M nodes cleared/updated per
substep), so a sparse/active-block grid is the first optimisation. Elastic-only snow bounces
and folds unrealistically in the runout; that's expected until Phase 2 adds plasticity.
Still to do on integrated laptop GPUs: run the benchmark on one.
- [x] Particle and grid buffers; WGSL passes: clear grid → P2G → grid update → G2P.
- [x] Fixed-corotated elastic material; gravity; box/slope boundary.
- [x] Inclined slope scene: slab block on a slope, rendered as points.
- [x] `sim-ref` CPU solver; test that GPU output matches CPU on a small scene.
- [x] Reset via initial-state buffer copy.
- [x] Benchmark: particles × substeps at 60 fps on an integrated GPU.

### Phase 2 — Snow physics in 2D ✅
Saw cuts propagate into slab avalanches with an emergent critical cut length (see Validation).
GPU matches the f64 CPU reference through settling + cut + plastic failure (< 1.5 mm; plastic
state differs on < 0.1% of particles, all at the failure threshold). Default scene: 47k particles,
2.2 ms GPU per 60 Hz frame on M5 Pro (dx 0.05: 189k particles, 27 ms → needs a sparse grid).

Known limitations / follow-ups:
- ~~Upper slab never releases~~: wrong diagnosis from a mid-run screenshot. `sim-native --profile`
  shows the whole slab above the cut releasing; what stays behind is a thin trail of crown debris.
- Debris piles up against the intact runout snowpack instead of overriding it: single-velocity
  MPM makes snow–snow contact sticky. Candidate fixes: lower runout strength, or multi-field contact.
- Stiffness is ~10–50× softer than real snow (time-step budget), which slows crack speed;
  measure crack speed and expose stiffness as a quality knob.
- The weak zone is 0.3 m; recalibrate if made thinner at high resolution.
- Native app has no mouse cutting yet (use the web UI or `--pst`).
- [x] Cohesive Cam-clay with softening; per-particle material parameters.
- [x] Layered snowpack generator (slab / weak layer / base) with UI controls.
- [x] Pointer cut: drag along the weak layer to saw; hold to deepen.
- [x] Critical cut length emerges; validate against PST literature values.
- [x] Visualise damage, stress, velocity; release detection and stats.

### Phase 3 — 3D ✅
- [x] Sparse grid (2D): p2g flags 8×8 node blocks, grid_update skips inactive ones.
      dx 0.05: 22.2 → 9.5 ms/frame; dx 0.1: 1.8 → 1.4 ms (M5 Pro).
- [x] 3D solver (`mpm3d.wgsl`, `Solver3`): 27-node stencil, 4×4×4 sparse blocks, Jacobi-based
      3×3 SVD, same snow model. Matches the f64 3D reference (`sim-ref::three`) to 0.4 mm through
      settling, a cut and 200 plastic steps (3.3k particles yielding).
- [x] Synthetic slope generator: slope profile + cross-slope gully (`bowl`) + roughness.
- [x] Cutting on the 3D surface: pointer ray-marched to the snow surface; the saw removes
      particles under the path down to a depth that grows while the pointer is held
      (or the weak layer only, like a PST).
- [x] Isometric orbit camera, terrain + soil walls (first version of the diorama box),
      shaded sphere-sprite particles. Right-drag orbits, wheel zooms. 2D/3D switch in the UI.
- [x] Quality presets (3D: dx 0.35 / 0.25 / 0.20).

3D calibration (`sim-native --pst3 <weak_p0_kPa> <slope>`; full-width weak-layer cut of length L):

| setup | behaviour |
|---|---|
| 38°, 12 kPa | weak layer fails spontaneously, but the slab stays buttressed by the runout |
| 45°, 12 kPa | spontaneous release |
| **42°, 15 kPa (3D default)** | stable; L = 1 m holds, **L = 2 m releases** (56% of slab) |
| 42°, 18 kPa | L = 4 m releases |
| 42–45°, 24 kPa | holds even at 4 m |

Things learned:
- 3D needs its own calibration: the weak zone must be ≥ 3 cells (0.75 m at dx 0.25), which
  loads it more in shear, and the 30 m diorama slope is short, so runout buttressing matters
  (stauchwall). The box was made taller (24 m) to lengthen the slope.
- The 3D residual Drucker–Prager slope is matched in shear (√3·sin φ, like 2D); the
  triaxial-compression match made debris ~5° too frictional and slabs never slid.
- **Mesh regularisation of softening** (as Gaume et al. 2018 scale their softening factor with dx):
  `softening_strain` is calibrated at dx 0.1 (2D) / 0.25 (3D) and scaled by `ref_dx / dx`
  (`SnowMaterial::regularized`), so fracture energy no longer grows with the cell size. In
  practice it barely matters: the weak layer is so brittle that release is strength-driven.
  Critical cut (`PST_DX=… PST_CUTS=… --pst3`, 42°, 15 kPa), before → after:

  | dx | critical cut |
  |---|---|
  | 0.35 (Low) | 1.0–1.1 m → 1.0–1.1 m |
  | 0.25 (Medium) | 1.4–1.6 m (calibration, unchanged) |
  | 0.20 (High) | 1.1–1.2 m → 1.1–1.2 m |

  So Low/High release from somewhat shorter cuts than Medium for reasons other than
  softening (not monotonic in dx: likely cut and weak-zone discretisation). Open item.
- **Snow type slider** (3D, after Stomakhin et al. 2013's powdery ↔ chunky control): −1 dry powder …
  +1 wet and sticky. Changes only how released snow breaks up and flows: slab/bed softening
  strain ×2^t, fast-debris friction 8.5° / 12° / 17°, and up to 150 Pa debris cohesion for wet
  snow (never in the weak layer). Release is unchanged at every setting (`SNOW_TYPE=… --pst3`:
  1 m holds, 2 m releases). Runout (`SNOW_TYPE=… --runout3`):

  | snow type | runout x | peak mean speed |
  |---|---|---|
  | −1 dry powder | 51.5 m | 4.9 m/s |
  | 0 default | 42.5 m | 3.7 m/s |
  | +1 wet | 28.5 m | 2.2 m/s |

  Limits found: >2× ductility or >~250 Pa cohesion glue a sliding slab to its bed (on a 42°
  slope, debris at rest has only ~300 Pa of driving stress to spare).

Performance (`sim-native --bench3`, M5 Pro, solver only per 60 Hz frame):

| dx | particles | grid | GPU ms/frame |
|---|---|---|---|
| 0.35 | 124k | 86×69×35 | 7.2 |
| 0.25 (default) | 362k | 120×96×48 | 27.8 |
| 0.20 | 733k | 150×120×60 | 65.3 |

Performance pass (after Phase 3):
- **Lag spiral fixed:** substeps per frame are capped from the measured GPU cost
  (`gpu_budget_ms`, 12 ms), so heavy scenes run in slow motion instead of stalling.
- Per-kernel profiling (`--bench3` prints p2g / grid_update / g2p) showed **g2p** dominating:
  the Jacobi SVD indexed function-local arrays dynamically (spilled to memory). Unrolled to
  scalar closed-form rotations, 4 sweeps instead of 6 (CPU reference mirrors it): 3D default
  39.9 → 13.7 ms/frame.
- g2p now stores the Kirchhoff stress for p2g, so each substep does one SVD instead of two
  (neutral on M5 Pro, should help ALU-limited GPUs).
- CFL 0.3 → 0.45 in 2D and 3D: ~35% fewer substeps; `--pst` and `--pst3` calibrations unchanged.
- In the browser: 3D default now ~120 fps, ~7 ms GPU (was 38–55 fps).
- Remaining: p2g atomics and g2p memory traffic. Next lever if needed: particle sorting with
  workgroup-shared accumulation.

Visual fixes:
- Initial particle positions are jittered (±40% of spacing, deterministic hash). The perfect
  lattice produced moiré/contour bands where the smooth slope cut through it.
- Soil strata stripes fade out as they approach pixel size (`fwidth`), so they can't alias.
- Picking uses the undeformed snow surface, so cutting debris after a release is approximate.

### Phase 4 — Visuals ✅ (first pass)
- [x] Isometric diorama box: soil walls with anti-aliased strata, darker towards the box floor;
      the snowpack layers read on the cut faces.
- [x] Terrain shading, sky gradient, sun + sky ambient, **shadow map** (2048², 3×3 PCF) on
      terrain, walls and snow.
- [x] **Screen-space snow surface:** sphere imposters → eye depth (R32F) + albedo, two-pass
      bilateral blur (constant pixel radius thanks to the orthographic camera), normals
      reconstructed from the smoothed depth.
- [x] Snow material: wrap lighting (cheap subsurface look), blue-tinted shadow/scatter, soft
      highlight, sparse sparkle glints, ACES tone curve.
- [x] ~~Powder cloud~~ (removed later: it hid the avalanche in a flat white haze).
- [x] Per-pass GPU timing in the stats panel (`sim · shadow · scene · particles · blur · composite · powder`).
- Canvas pixel ratio capped at 1.5 (the smoothed surface doesn't need 2×).
- WebGPU uncaptured errors are logged in the browser (Chrome rejected a derivative in
  non-uniform control flow that naga accepted, and the 2D view silently went black).

Typical frame (M5 Pro, Chrome, 1800×1143, stable 3D default): ~12.5 ms GPU = sim 3.7 + shadow 1.1 +
scene 0.5 + particles 2.0 + blur 3.3 + composite 2.0 (+ powder ~1.6 while flowing).

Lighting fixes (after user feedback: "super long shadows on small particles"):
- The sun shone from the uphill side and grazed the 42° slope at ~14°, so every surface bump
  cast a streak. Now it shines onto the slope face from downslope and slightly across,
  ~41° above the slope; snow sun intensity lowered so the relief isn't washed out.
- Fully damaged debris moving faster than 1.5 m/s no longer casts shadows (airborne spray is
  translucent); the intact sliding slab still does. Particle shadow casters are drawn at
  ~70% of the visible sprite size, and shadows use a 12-tap Poisson disc (~6 cm), so specks
  only darken partially.

Snow look pass (reference: EPFL slab-avalanche render; diorama box kept):
- **Natural** colour mode (default): white snow; layer colours only in a band at the box walls,
  so the cut faces read as a cutaway section and an exposed bed stays snow-coloured.
  "Layers" colours every particle.
- Screen-space ambient occlusion from the smoothed snow depth (12-tap ring, 0.7 m): gives the
  crown, cracks, block gaps and the toe pile their depth.
- Fine world-space grain on snow normals/albedo; softer, sky-dominated light.
- Ground: procedural damp mountain soil (mottled mud/peat/clay, fine grit, sparse pebbles, damper
  near the surface). All octaves fade with pixel footprint: no stripes, bands or moiré.
- Not yet: crisp angular slab blocks and a localized release with flank cuts. Those need
  finer resolution, a more brittle slab and a domain wider than the release.

Follow-ups:
- Render-scale option and half-resolution blur for integrated GPUs.
- Airborne debris could cast a faint, translucent shadow (opacity/deep shadow map) instead of none.
- Snow surface at the box walls is smoothed like the top surface; a dedicated strata cutaway
  shader would read more like a geological section.
- Powder is a visual effect only (no suspension-layer physics).
- Progressive path-traced "cinematic replay" remains a stretch goal.

### Snowpack editor + explainer (before Phase 5) ✅
- `sim-model::snowpack`: `LayerKind` (fresh snow, wind slab, settled snow, ice crust, weak layer
  / surface hoar, depth hoar, old base) with material presets, colours, roles and minimum
  thickness (weak kinds ≥ 3 cells); `Snowpack` holds up to 8 layers (still `Copy`).
- Roles (Bed / Weak / Slab) are derived from the layering and stored in the GPU material table
  together with a packed colour, so the stats, the weak-only saw and the colours follow any
  layering. The top layer is always drawn white.
- Scenarios with **calibrated suggested weak-layer strengths** (3D, 42°, `--pst3 <kPa> 42 <id>`):

  | scenario | strength | behaviour |
  |---|---|---|
  | Slab on a buried weak layer | 15 kPa | releases from ~2 m cut |
  | Storm snow on a crust | 13 kPa | releases from ~2 m cut |
  | Wind slab | 20 kPa | releases from ~4 m cut (15 kPa: spontaneous) |
  | Deep instability (depth hoar) | 55 kPa | releases from ~4 m cut (40 kPa: spontaneous) |

  Heavier slabs need stronger weak layers to be stable (strength vs load), as in reality.
  2D values use the Classic 2D/3D ratio and are not separately calibrated.
- Layer editor in the UI (kind, thickness, reorder, add/remove); thicknesses are clamped to
  per-resolution minimums by the simulator.
- Help dialog (`?`, opens on first visit): slab / weak layer / bed surface diagram, the three
  ingredients, critical length and the Propagation Saw Test, layer kinds, how to use the app,
  and the model's limitations.
- Fixed-point scale raised to 4e5 (grid sums are normalised by the heaviest layer, now possibly
  ice at 700 kg/m³); GPU still matches the CPU references.

Ideas for later: per-layer temperature/age, wind loading as a trigger, a snow-profile view
(hardness vs depth) like a field pit.

### Performance pass 2 ✅
Measured in Chrome on M5 Pro (3D default, 387k particles): the avalanche went from ~30% of real
time to **90–100% of real time at 120 fps**, ~12 ms GPU per frame at 1.5× render scale.
- **Sleep at rest**: once settled and quiet for 1 s (no motion, no change in failure stats, no
  pending action) the simulation stops and frames are skipped unless the view changes. Idle GPU
  cost ≈ 0. Wakes on any cut/trigger/reset/rebuild/pause.
- Time step budgets 12 m/s flow instead of 25 (diorama flows peak ~5 m/s): dt 1.91 → 2.45 ms;
  calibrations re-checked.
- **Fused G2P→P2G kernel** (`g2p2g`): one particle read/write per substep; sequence per frame is
  p2g, (grid_update, g2p2g)×(n−1), grid_update, g2p so the grid ends each frame cleared.
  1.01 → 0.69 ms/substep natively; GPU still matches the CPU reference.
- Particle workgroup 128 (64/128/256 within 1.5%).
- Rendering: bilateral blur ≤ 9 taps/direction, powder from every 8th particle,
  **dynamic render resolution** (Auto/High/Medium/Low; Auto keeps GPU ≤ ~14 ms).
- "Sim speed" in the stats panel (% of real time, or "at rest").
- Native solver-only cost per 60 Hz frame (`--bench3`): dx 0.35 → 1.2 ms, dx 0.25 → 4.7 ms
  (was 39.9 ms before the first perf pass), dx 0.20 → 12.5 ms.
- **Half-resolution snow pipeline**: terrain depth, particle depth/albedo and both blur passes
  run at 0.5× screen resolution; the full-resolution composite samples them bilinearly (depth
  renormalised over snow texels, coverage → alpha for soft silhouettes). Relative to the
  unchanged scene pass, particles/blur/composite got ~3× cheaper.
- Note for measuring: GPU timings vary a lot with other GPU-heavy apps running; compare passes
  within one run, or use interleaved A/B binaries natively.

### Performance pass 3 ✅
Measured natively on M5 Pro with nothing else using the GPU (`--bench3`, `--bench3-flow`,
`--bench-render [flow]`; interleaved A/B binaries).
- Simulation: **0.65 → 0.54 ms/substep** (3D default, 387k particles).
  - Particle 160 → 112 bytes: no cached stress (computed in the fused kernel, recomputed from F
    in the standalone p2g), C/F packed without padding.
  - The grid carries the last substep's scatter into the next frame (one p2g less per frame);
    cuts/triggers/reset mark it stale.
  - Particles sorted by grid block at build time (−10%); during a full avalanche the order
    degrades only ~3%, so no GPU re-sort.
  - Scatter marks only its base block; grid_update checks itself + 7 lower neighbours
    (ping-pong flag buffers).
  - Rejected: workgroup-memory scatter window (+45% on Apple GPUs: barriers/occupancy cost more
    than the global atomics it saves), block-linear grid layout (+4%), branchy 1–8 block marks.
- Rendering: **3.85 → 1.83 ms/frame** at 1920×1200 (2880×1800: 4.51 → 2.60).
  - The cost was per-particle (almost resolution-independent): all ~12 particle layers of the
    snowpack were drawn, and with `discard` every one was shaded.
  - **Buried-particle culling**: a compute pass counts live particles per grid cell; a cull pass
    keeps a particle only if the cells 0.3 m and 0.5 m towards the eye (snow list) or the sun
    (shadow list) aren't both filled, and writes compact lists + indirect draw args. Images
    match the unculled renderer except subpixel noise at the cut faces.
  - The particle quad sits at the sphere front; no `frag_depth` write (keeps early depth test).
  - Per-pass GPU timestamps are unreliable on Apple's tile-based GPUs for render passes
    (overlap); trust wall-clock totals and ablations.
- The scene pass (sky, soil terrain, walls) now runs after the snow passes and skips shading
  ground that the composite will cover with opaque snow: 1.84 → 1.67 ms at 1920×1200,
  2.62 → 2.28 ms at 2880×1800. (A 64³ noise texture instead of hashed value noise was slower
  on Apple GPUs: scattered 3D-texture reads cost more than the ALU hashes.)
- In Chrome (M5 Pro, 1.5× render scale): 120 fps at ~4.2 ms GPU per frame mid-avalanche
  (was ~12 ms), simulation at 100% of real time.
- Remaining per 60 Hz frame (1920×1200): sim ~3.8 ms (7 substeps) + render ~1.7 ms. The next
  lever is the substep count: an adaptive dt from the measured max speed (flows peak ~5 m/s, the
  budget assumes 12) would save ~15%, but needs care around explosive kicks and re-calibration.

Triggers added: skier (drawn track, 6 m/s, person-sized load) and explosive (crater + radial
kick); queued while settling. Sun azimuth/elevation sliders, rotate/reset view (buttons, Q/E).

### Phase 5 — Real terrain & polish (mostly ✅)
- [x] Adjustable sun direction (azimuth / elevation sliders).
- [x] Explicit view rotation controls (buttons / snap to 90°, Q/E) in addition to right-drag orbit.
- [x] Real terrain: Terrarium elevation tiles (AWS Terrain Tiles, fetched by the browser) around a
      preset or custom location; the picker searches ~600 m around it for the patch whose mean
      slope is closest to 38°, orients its fall line down the box and scales it uniformly into the
      diorama (1:8–1:27; slope angles preserved). Sampled heightmap shared by solver, saw and
      renderer (`heightmap` storage buffer, binding 15); GPU matches the CPU reference on it.
- [x] More triggers: skier (moving load) and explosive.
  - The skier tool draws a *route* first: dashed overlay, skier waiting at its start. On release
    the skier skis it, loading the snowpack and carving a 0.6 m wide, 0.2 m deep track behind
    it. The route ahead stays dashed. Previously the skier icon rode under the finger while
    drawing, so the drawn line read as "already cut" before the skier set off.
- [x] Runout validation against AvaFrame (`tools/avaframe`, `sim-native --runout3`). Default
      snowpack on a 60 m long box (42° slope to a flat at x = 19.6 m). The weak layer under the
      whole slope is removed at t = 0 (an instantaneous release, as in a depth-averaged model):
      a 1.04 m thick slab, about 83 t. AvaFrame com1DFA 2.2.16 then runs on the same bed (ground
      plus the snow that stayed put, with side walls) and release, at 0.5 m mesh:

      | model | runout x (m) | past toe | peak mean v (m/s) | stops (s) |
      |---|---|---|---|---|
      | simulator, before (rate-independent debris, 35°) | 23.0 | 3.4 | 1.9 | ~8 |
      | **simulator, now** (debris 35° → 12°, half at 0.5 /s) | **42.5** | **22.9** | **3.7** | **8.2** |
      | AvaFrame Coulomb μ 0.70 (= 35°) | 26.9 | 7.3 | 1.9 | 21 |
      | AvaFrame Coulomb μ 0.58 (30°) | 28.4 | 8.8 | 2.7 | — |
      | **AvaFrame samosAT small** (calibrated, small avalanches) | **42.4** | **22.8** | **4.8** | **10.8** |
      | AvaFrame Voellmy μ 0.155, ξ 4000 (large-avalanche values) | 58.4 | 38.8 | 6.3 | — |

      - **Finding:** with the same Coulomb friction both models stop in about the same place, but
        the old simulator was far less mobile than calibrated avalanche models. Its centre-of-mass
        travel angle was 41°, about 6° steeper than even the 35° residual friction angle. The
        debris behaved like sliding sand: rate-independent Drucker–Prager, sheared in a band only
        a cell or two thick next to the anchored base. Neither velocity-weakening *ground*
        friction (no effect: the ground nodes carry the anchored base layer) nor a lower static
        residual angle (still sluggish) fixed it.
      - **Fix: rate-weakening debris friction.** Fully damaged snow keeps its residual
        Drucker–Prager slope at rest, so deposits and piles hold. It drops towards a dynamic 12°
        as the shear rate (from the APIC velocity gradient) grows, `m = m_dyn + (m_res − m_dyn) /
        (1 + γ̇ / 0.5 s⁻¹)`, as flowing snow fluidises (the same reason samosAT and Voellmy have
        low effective friction). It is in `debris_m` in mpm3d.wgsl and mirrored in sim-ref.
        Runout now matches samosAT small and the travel angle is 27°.
      - Release calibration is unchanged (`--pst3`): untouched stable, 1 m cut holds, 2 m
        releases. The sweep: 12°/2 s⁻¹ → 33.5 m, 12°/0.5 → 42.5 m, 12°/0.2 → 45.5 m, 8°/0.5 →
        52.5 m. 12° sits between samosAT small (which tends to over-predict for volumes this
        tiny, ~330 m³) and the steeper travel angles typical of small slab avalanches.
      - Peak speeds stay ~25% below AvaFrame's. Part of that is the snowpack on the runout flat,
        which the flow has to push or override: the simulator has it, the depth-averaged run
        doesn't (only as bed).
- Local releases did not emerge: with ±30% weak-layer variability a 20 m wide box still released
  all or nothing across its width (5–10 m wide cuts either held or released everything). Flank
  formation likely needs larger-scale variability, terrain features or slab-fracture tuning.
- [x] Map view to pick the location: a slope-angle map (hillshade + 30–35/35–40/40–45/>45° bands,
      as on avalanche terrain maps) drawn from the same Terrarium tiles (zoom 10–15, shared tile
      cache, no extra service or dependency). Drag/scroll/click; the loader then searches only
      100 m around a map pick (600 m for the approximate presets).
- [x] Snowball trigger (replaced the cornice drop): click to drop a sticky 1 m snowball (~200 kg)
      0.3 m above the snow, already rolling at 1 m/s down the fall line (spin = n × v / r, with
      the matching affine velocity). Own material (`presets::SNOWBALL`, the material slot after
      the layers): dense, cohesive, ductile packing snow; at p0 30 kPa it burst at the toe, 60 kPa
      holds. Sampled 2× finer than the snowpack (≤ 16³ lattice) so it is round. Uses reserved
      inactive particles (3 slots × 4096 at the end of the buffer, reused in turn; excluded from
      the snowpack statistics), revived by `spawn3d.wgsl`. `sim-native --snowball3`: rolls down
      at up to ~8 m/s (spin ~¾ of pure rolling), crosses the toe intact and runs out to the end
      wall; it doesn't trigger the default snowpack.
      Sticky growth and break-up (`ball3d.wgsl`, once per frame while a ball exists): GPU sums
      give each ball's centre, velocity and core spread; snowpack snow it touches (within its
      radius + 1.3 dx, MPM's contact distance) sticks with 8%/frame, is moved onto the ball's
      surface with its rolling motion (otherwise it stays bonded to the snowpack and is left in
      the groove) and becomes weaker "shell" snow. The radius comes from the shell snow actually
      near the ball each frame (counting all picked-up snow ran away to 34 m³); capped at 2× the
      start radius. Tuned down (it was too sticky and lifted snow from below as it sank into its
      groove): only snow ahead of the ball (forward half), 6%/frame, cap 1.6× radius, only while
      intact (core rms ≤ 0.9 r) and faster than 1.5 m/s. Core p0 38 kPa: picks up ~100 particles,
      breaks up where the slope flattens, and stops collecting once broken.
- [x] Statistics panel + status from what happened since the last trigger. The stats pass
      (`stats3d.wgsl`) now also sums kinetic energy, moving mass (> 0.5 m/s) and its kinetic
      energy, released mass (fully damaged slab/bed) and a histogram of moving snow by distance
      downhill of the trigger along its fall line (0.5 m bins; front = furthest bin with ≥ 8
      particles, so strays don't count). Counters are gathered per workgroup first. A generation
      number echoes which trigger origin a readback was measured from (readback lags a few
      frames). Cost ≈ +0.05 ms per frame (stats pass 0.21 → 0.26 ms at 400k particles; it is
      bandwidth-bound: reading fewer particle fields didn't help at a 112-byte stride).
      The UI (`web/src/plots.ts`) plots kinetic energy, moving/released mass, fractured weak-layer
      area, front distance and max/rms speed against simulated time since the trigger, with a
      shared crosshair and CSV export. `sim-native --flow3 [p0] [s]` prints the same series.
      Status: the old one was "Avalanche" while > 15% of the slab moved, else "Cracking" while
      > 1% of the weak layer had *ever* failed, so it stuck on "Cracking X%" after every release.
      Now per trigger: Cracking (failed count growing, or > 50 slab particles moving), Avalanche
      (> 1 t moving at rms ≥ 1.5 m/s; ends when < 5% of the peak moving mass still moves),
      Avalanche stopped, or Weak layer fractured (≥ 0.5 m² failed, slab held: a "whumpf"; the
      slab settling onto the collapsed layer moves ~6 t at < 1 m/s, hence the speed condition).
      Crack reach (distance of new weak-layer failure from the trigger) was tried and dropped:
      measured from the start of a saw stroke it mostly showed the stroke length.
- [x] UI trim: the web UI is 3D only (the 2D cross-section stays in sim-core and the native
      runner, `--2d`); no view-rotation buttons, sun sliders (fixed at -65°, 17°, 80%), gully
      slider (fixed at 2.5, i.e. bowl 0.025 /m) or GPU pass breakdown. Plots trimmed to snow
      mass, weak layer fractured (% of the whole weak layer, since the trigger) and speed; the
      time axis now grows with every sample instead of in whole seconds.
- [x] Slope width slider (6–24 m, the box's z extent). Synthetic slopes just widen; with real
      terrain the patch is re-fetched with the new footprint aspect (box length / width; tiles
      are cached) and the map marker uses the same aspect. Rebuilds keep the camera framing
      (zoom scales with the box). Note the gully curvature is fixed, so its rim height grows with
      width² (0.9 m at 12 m, 2.5 m at 20 m) and shades the runout under a low sun.
- [x] Snowballs: 64 slots of 2176 particles (was 3 × 4096). spawn3d packs a ball's particles
      without a bounding-cube lattice (stratified radius + R2-sequence directions, vol0 = V/N),
      so a 1 m ball at the finest spacing needs ≤ 2145. Passes only run up to the last slot used
      since the reset (`Solver3::active_particles`), so the unused reserve costs memory only
      (~15 MB + snapshot). A per-ball state pass (`ball_state`) keeps pick-up cheap with many
      balls. Holding the pointer with the snowball tool drops one per second; holding no longer
      cuts with tools other than the saw (it used to dig holes).
- [x] Defaults: slope width 15 m (≈ 500k snowpack particles at Medium, was 400k at 12 m), gully
      2.0. Slope map zooms out to the whole world (zoom 2; relief exaggerated and sea tinted below
      zoom 11, slope bands from zoom 11).
- [ ] Mobile/integrated GPU testing.

---

## References

- Gaume, J., Gast, T., Teran, J., van Herwijnen, A., Jiang, C. (2018). *Dynamic anticrack
  propagation in snow.* Nature Communications. — the cohesive Cam-clay MPM snow model.
- Stomakhin, A. et al. (2013). *A material point method for snow simulation.* SIGGRAPH. — visual MPM snow.
- Hu, Y. et al. (2018). *A moving least squares material point method…* SIGGRAPH. — MLS-MPM.
- Taichi `mpm88` / `mpm99` — minimal MLS-MPM reference implementations.
- WebGPU-Ocean (matsuoka-601) — MLS-MPM in the browser on WebGPU; fixed-point atomic P2G,
  screen-space fluid rendering.
- AvaFrame — open-source avalanche simulation framework (depth-averaged); runout comparison.
- RAMMS (SLF) — operational avalanche dynamics software.

### Launch prep (2026-12-09)
- Holding the snowball tool drops a ball every 0.5 s. While the spot is still occupied by a ball
  dropped < 1.2 s ago, the next one goes beside it across the slope (alternating sides) instead of
  merging into it.
- Logo (`docs/logo/avalanche3.png`, cleaned to `docs/logo/logo.png`), favicons in `web/public/`,
  logo in the README, LICENSE file.
- Status box: "Avalanche!" needs 3 t moving at >= 1 m/s and 5 t of slab broken loose since the
  trigger, for 0.5 s; stops after 1.5 s below the flowing threshold (`sim-native --explosive3`).
- Statistics plots run since the last reset (or rebuild); triggers are dashed markers. The
  status box stays per trigger.
- Panels: statistics top-left, "Simulation info" bottom-left, both collapsible; the controls
  collapse to their top row. All start collapsed on narrow screens.
- Shimmer on moving snow: the grain noise and sparkle glints are fixed in world space, so moving
  snow swept through them. Particle speed now goes into the (unused) albedo alpha and fades both
  out on snow moving faster than ~0.2–1.5 m/s.
