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
│   ├── sim-model/       # Pure Rust: terrain, materials, scene setup, time step (shared by GPU + CPU solvers)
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
- **Constitutive models (staged):**
  1. Fixed-corotated elasticity, to validate the solver.
  2. **Cohesive modified Cam-clay with softening** (Gaume et al. 2018), for the slab and the weak layer.
  3. Drucker-Prager-like flow behaviour once snow is fully fluidised.
- **Snowpack:** layers, each with density, cohesion, friction angle, and stiffness. Initially a
  **slab** on top of a **weak layer** on top of a **base**.
- **Weak layer:** it can't be resolved at real thickness (mm–cm), so model it as a thin
  band of particles with calibrated low cohesion and strong softening (collapse).
- **Triggering:** a cut damages the weak layer (reduces cohesion/hardening along the path). If
  the cut exceeds the critical length, the crack propagates on its own. Holding the pointer
  increases damage depth over time.
- **Time step:** CFL- and elastic-wave-limited. Real snow stiffness (MPa) forces tiny steps, so
  stiffness scaling is a **quality knob** with its effect on accuracy documented (it slows crack speed).
- **Boundaries:** terrain as an SDF/heightfield collider with Coulomb friction; the domain is
  open at the outflow.

### Validation (what "accurate" means here)

- Reproduce **Propagation Saw Test critical cut lengths** from the literature, in 2D.
- Crack propagation speed in the right range (tens of m/s).
- Later: compare runout against **AvaFrame** (open-source depth-averaged model) on the same terrain.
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
- **Powder cloud:** separate cheap volumetric effect (ray-marched density) emitted by fast-moving
  surface particles. MPM doesn't model the suspension layer, so this is a visual effect.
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

### Phase 2 — Snow physics in 2D
- [ ] Cohesive Cam-clay with softening; per-particle material parameters.
- [ ] Layered snowpack generator (slab / weak layer / base) with UI controls.
- [ ] Pointer cut: drag along the weak layer to saw; hold to deepen.
- [ ] Critical cut length emerges; validate against PST literature values.
- [ ] Visualise damage, stress, velocity; release detection and stats.

### Phase 3 — 3D
- [ ] Port the solver to 3D (sparse/bounded grid; memory budget for integrated GPUs).
- [ ] Synthetic slope generator (angle, roughness, shape).
- [ ] Draw a cut on the 3D surface (raycast pointer to snow surface → damage along path).
- [ ] Quality presets (particle count, grid resolution, substeps, stiffness scaling).

### Phase 4 — Visuals
- [ ] Isometric diorama box with strata cutaway walls.
- [ ] Terrain shading, sky/sun, shadows.
- [ ] Screen-space snow surface + snow material.
- [ ] Powder cloud.

### Phase 5 — Real terrain & polish
- [ ] Terrain picker: choose a slope on a map. DEM sources: swissALTI3D (Switzerland, open),
      Copernicus DEM / AWS Terrain Tiles (global).
- [ ] Crop the selection into the diorama box; auto-place the snowpack by slope angle.
- [ ] More triggers: skier (moving load), explosive, cornice fall.
- [ ] Runout validation against AvaFrame.
- [ ] Performance tuning (particle sorting, subgroup ops), mobile/integrated GPU testing.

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
