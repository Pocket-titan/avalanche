<p align="center"><img src="docs/logo/logo.png" alt="Avalanche Simulator logo" width="128"></p>

<h1 align="center"> avalanche </h1>

`avalanche` is a physically based slab avalanche simulation (written in Rust) that runs in the browser. Cut the snowpack and watch a crack run through the weak layer and the slab break away, slide and pile up.

![The simulator mid-release: a slab breaking away on a 42° slope, with live statistics since the last reset](docs/screenshot.jpg)

## What is it?

Avalanches come in [many shapes and forms](https://www.slf.ch/en/avalanches/avalanche-science-and-prevention/avalanche-types/), the most dangerous of which are _slab avalanches_ (responsible for more than 90% of avalanche deaths). They can occur when a cohesive, bonded slab of snow forms on top of a badly bonded weak layer. Have you ever tried to make a snowball, only to find that the snow is too dry and powdery to stick together? That kind of snow is what can form a weak layer - it contains "facets" (these _sparkle_ in sunlight) that bond poorly. When the buried weak layer fails, either spontaneously or due to a trigger (like a skier) (it can even fail in compression, causing cracks to propagate uphill as _anticracks_ [3]), the slab can break away and slide down the slope - creating an avalanche.

## How it works

- **Solver:** MLS-MPM (Moving Least Squares Material Point Method) [1] with APIC transfers [2]. Hundreds of thousands of particles carry the snow and a background grid (with a default cell size of 25 cm) computes forces and contact each substep. It is written as WGSL compute shaders for performance.
- **Snow model:** the elastoplastic snow model of Gaume et al. [3]. It uses Hencky elasticity and a cohesive Cam-clay yield surface that hardens under compaction. A "damage" variable lets the weak layer collapse in compression, so cracks can spread as anticracks. Fully damaged snow becomes granular debris, which is then modelled as Drucker–Prager with rate-weakening friction.
- **Validation:** the GPU solver _should be_ equavalent to the CPU reference solver. Crack propagation is checked with propagation saw tests, and runout with AvaFrame [4]. However, **this model is not meant to be a full avalanche simulation**: it does not include (among others) snow metamorphism, temperature, water content, wind effects, and the snowpack only varies _by layer_, so vertically. For a more complete avalanche simulation, have a look at 1. [matter](https://github.com/larsblatny/matter/) [5] or 2. [AvaFrame](https://avaframe.org) [4] (both are open-source).

## Run

Visit [https://pocket-titan.github.io/avalanche](https://pocket-titan.github.io/avalanche) to try the simulator.

```sh
cd web && npm install && npm run dev      # dev server
cd web && npm run build                  # production build -> web/dist
cargo run -p sim-native --release         # native window
cargo test --workspace --release          # run the tests
```

## References

1. Hu, Y., Fang, Y., Ge, Z., Qu, Z., Zhu, Y., Pradhana, A., Jiang, C. (2018). A moving least
   squares material point method with displacement discontinuity and two-way rigid body
   coupling. *ACM Transactions on Graphics* 37(4) (SIGGRAPH).
2. Jiang, C., Schroeder, C., Selle, A., Teran, J., Stomakhin, A. (2015). The affine
   particle-in-cell method. *ACM Transactions on Graphics* 34(4) (SIGGRAPH).
3. Gaume, J., Gast, T., Teran, J., van Herwijnen, A., Jiang, C. (2018). Dynamic anticrack
   propagation in snow. *Nature Communications* 9, 3047.
   [doi:10.1038/s41467-018-05181-w](https://doi.org/10.1038/s41467-018-05181-w)
4. AvaFrame: open-source avalanche simulation framework. <https://avaframe.org>
5. Blatny, L., Gaume, J. (2025). Matter (v1): an open-source MPM solver for granular
   matter. *Geoscientific Model Development* 18(22), 9149–9166.
   [doi:10.5194/gmd-18-9149-2025](https://doi.org/10.5194/gmd-18-9149-2025)