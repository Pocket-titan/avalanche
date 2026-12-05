# Runout comparison with AvaFrame

This tool compares the simulator's 3D MPM avalanche with [AvaFrame](https://avaframe.org) com1DFA,
an open-source depth-averaged (SPH) avalanche model, on the same bed surface and release.

```sh
# one-time setup: AvaFrame in a local venv (Python 3.12)
uv venv --python 3.12 tools/avaframe/.venv
uv pip install --python tools/avaframe/.venv/bin/python avaframe

# 1. simulator run: 60 m long box, whole slab released at t = 0, followed for up to 40 s
cargo run --release -p sim-native -- --runout3 60 40 tools/avaframe/out/sim
# 2. AvaFrame on the same bed and release, with several friction laws, and the comparison table
tools/avaframe/.venv/bin/python tools/avaframe/run_comparison.py
```

`--runout3` writes these files:
- `bed.asc`: the ground plus the snow that didn't move
- `release.txt`: the release rectangle and its slope-normal thickness, density and mass
- `front.csv`: the front position and speeds over time
- `profile.csv`: the final deposit along the slope

A "front" is the furthest point with at least 5 cm of released snow, averaged across the width. AvaFrame's
DEM gets side walls so the flow is confined like the simulator's box.

Environment overrides for experiments:
- `DEBRIS_DYN=<deg>` and `DEBRIS_RATE=<1/s>`: rate-weakening debris friction
- `RUNOUT_CLEAR_FLAT=1`: remove the snowpack on the runout flat
- `RUNOUT_PROFILE=1`: speed and damage through the depth at t = 2 s

The results are in PLAN.md, under "Runout validation against AvaFrame".
