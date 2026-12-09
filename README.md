<p align="center"><img src="docs/logo/logo.png" alt="Avalanche Simulator logo" width="128"></p>

<h1 align="center">Avalanche Simulator</h1>

Interactive, physically based slab avalanche simulation in the browser. Cut the snowpack, set off
a charge, send a skier or roll a snowball, and watch a crack run through the weak layer and the
slab break away, slide and pile up. All of this runs on the GPU in real time.

![The simulator mid-release: a slab breaking away on a 42° slope, with live statistics since the last reset](docs/screenshot.jpg)

## How it works

- **Solver:** MLS-MPM (Moving Least Squares Material Point Method) [1] with APIC transfers [2].
  Hundreds of thousands of particles carry the snow; a background grid computes forces and
  contact each substep. It is written as WGSL compute shaders.
- **Snow model:** the elastoplastic snow model of Gaume et al. [3]. It uses Hencky elasticity
  and a cohesive Cam-clay yield surface that hardens under compaction. A damage variable lets
  the weak layer collapse in compression, so cracks can spread as anticracks. Fully damaged snow
  becomes granular debris, modelled as Drucker–Prager with rate-weakening friction.
- **Validation:** the GPU solver is checked against a CPU reference solver. Crack propagation
  is checked with propagation saw tests, and runout with AvaFrame [5].
- **Rendering:** particle sprites are smoothed into a surface, then lit with soft shadows and
  translucency, and cleaned up with temporal anti-aliasing. The look takes cues from [4].
- **Terrain:** a synthetic slope, or real terrain picked on a slope-angle map. Elevation comes
  from AWS Terrain Tiles.

## Tech stack

Rust · [wgpu](https://wgpu.rs) (WebGPU in the browser; Metal / Vulkan / DX12 natively) · WGSL ·
wasm-bindgen · TypeScript + Vite. The UI has no other runtime dependencies.

| Path | What |
|---|---|
| `crates/sim-model` | Terrain, snowpack, materials, scene setup |
| `crates/sim-core` | GPU solver (`shaders/`), rendering, statistics |
| `crates/sim-ref` | CPU reference solver, for testing the GPU solver |
| `crates/sim-wasm` | Browser API (wasm-bindgen) |
| `crates/sim-native` | Native window plus headless tests and benchmarks |
| `web/` | Vite + TypeScript UI |

## Run

Requires Rust with `wasm32-unknown-unknown`, `wasm-bindgen-cli` 0.2.130, Node.js 20+ and a
WebGPU browser (recent Chrome, Edge or Safari).

```sh
cd web && npm install && npm run dev      # dev server
cd web && npm run build                   # production build -> web/dist
cargo run -p sim-native --release         # native window
cargo test --workspace --release          # tests (GPU tests skip without a GPU)
```

Design notes, calibration and validation results are in [PLAN.md](PLAN.md).

## References

1. Hu, Y., Fang, Y., Ge, Z., Qu, Z., Zhu, Y., Pradhana, A., Jiang, C. (2018). A moving least
   squares material point method with displacement discontinuity and two-way rigid body
   coupling. *ACM Transactions on Graphics* 37(4) (SIGGRAPH).
2. Jiang, C., Schroeder, C., Selle, A., Teran, J., Stomakhin, A. (2015). The affine
   particle-in-cell method. *ACM Transactions on Graphics* 34(4) (SIGGRAPH).
3. Gaume, J., Gast, T., Teran, J., van Herwijnen, A., Jiang, C. (2018). Dynamic anticrack
   propagation in snow. *Nature Communications* 9, 3047.
   [doi:10.1038/s41467-018-05181-w](https://doi.org/10.1038/s41467-018-05181-w)
4. Stomakhin, A., Schroeder, C., Chai, L., Teran, J., Selle, A. (2013). A material point method
   for snow simulation. *ACM Transactions on Graphics* 32(4) (SIGGRAPH).
5. AvaFrame: open-source avalanche simulation framework. <https://avaframe.org>

## License

MIT — see [LICENSE](LICENSE).
