# Avalanche Simulator

Interactive, physically based snow avalanche simulation in the browser:
MLS-MPM on the GPU (WebGPU) with Rust + `wgpu`, and a TypeScript UI. See [PLAN.md](PLAN.md).

## Prerequisites

- Rust (stable) with the wasm target: `rustup target add wasm32-unknown-unknown`
- `wasm-bindgen` CLI matching the crate version: `cargo install wasm-bindgen-cli --version 0.2.130`
- Node.js 20+
- Optional: `wasm-opt` (binaryen), used by release builds when present
- A WebGPU-capable browser (recent Chrome, Edge, Safari)

## Controls

Drag on the snowpack to saw it; hold still to cut deeper. Tick **Weak layer only** to saw just
the pink weak layer, like a Propagation Saw Test. Space = pause/play, R = reset to the settled
snowpack. Sliders for slope, weak-layer strength, slab thickness, resolution and speed; colour by
layer, speed, or damage/compaction. Native app: Space, R, and C (colour mode).

## Run

```sh
# Web (dev server, rebuilds wasm + reloads on .rs/.wgsl changes)
cd web && npm install && npm run dev

# Native window (same sim-core, Metal/Vulkan/DX12)
cargo run -p sim-native

# Tests (includes GPU-vs-CPU solver comparison; skipped if no GPU is available)
cargo test --workspace --release

# Headless solver benchmark
cargo run -p sim-native --release -- --bench

# Headless propagation saw test sweep: weak-layer p0 (kPa) and slope (deg)
cargo run -p sim-native --release -- --pst 12 38

# Stress state of each layer after settling, relative to its yield surface
cargo run -p sim-native --release -- --diag 12

# Production web build -> web/dist
cd web && npm run build
```

## Layout

| Path | What |
|---|---|
| `crates/sim-model` | Terrain, materials, scene setup, time step (pure Rust, shared) |
| `crates/sim-core` | GPU setup, solver (WGSL in `shaders/`), rendering, GPU timing |
| `crates/sim-ref` | CPU reference solver for validating the GPU solver |
| `crates/sim-native` | Native winit runner |
| `crates/sim-wasm` | wasm-bindgen API used by the web UI |
| `web/` | Vite + TypeScript UI |
| `scripts/build-wasm.sh` | Builds sim-wasm and generates JS bindings into `web/src/wasm` |
