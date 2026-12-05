"""Runout comparison: avalanche-simulator (MPM) vs AvaFrame com1DFA (depth-averaged SPH).

1. `sim-native --runout3 60 40 tools/avaframe/out/sim` writes the simulator's run: bed surface
   (bed.asc), release (release.txt), front over time (front.csv), final deposit (profile.csv).
2. This script builds an AvaFrame project on the same bed and release, runs com1DFA with several
   friction laws and compares front position, speed and runout with the simulator.

Run from the repo root:  tools/avaframe/.venv/bin/python tools/avaframe/run_comparison.py
"""

import configparser
import csv
import logging
import math
import pathlib
import shutil
import sys

import numpy as np
import rasterio
import shapefile

from avaframe.com1DFA import com1DFA
from avaframe.in3Utils import cfgUtils

HERE = pathlib.Path(__file__).resolve().parent
SIM = HERE / "out" / "sim"
WORK = HERE / "out" / "avaframe"
MESH = 0.5  # AvaFrame mesh / SPH kernel radius (m); the bed is 0.25 m
WALL = 3.0  # side-wall margin added to the DEM (m), as the simulator's box confines the flow
THRESHOLD = 0.05  # flow/deposit thickness counted as "snow present" (m), same as the simulator

# name, frictModel, overrides
VARIANTS = [
    ("Coulomb mu=0.70 (35 deg, = simulator's residual friction)", "Coulomb", {"mucoulomb": "0.700"}),
    ("Coulomb mu=0.58 (30 deg)", "Coulomb", {"mucoulomb": "0.577"}),
    ("samosAT small (calibrated, small avalanches)", "samosATSmall", {}),
    ("Voellmy mu=0.155 xi=4000 (classic large-avalanche values)", "Voellmy", {}),
]


def read_release():
    out = {}
    for line in (SIM / "release.txt").read_text().splitlines():
        k, v = line.split()
        out[k] = float(v)
    return out


def read_bed():
    lines = (SIM / "bed.asc").read_text().splitlines()
    head = {l.split()[0]: float(l.split()[1]) for l in lines[:6]}
    z = np.array([[float(v) for v in l.split()] for l in lines[6:]])
    return head, z  # z[row, col], row 0 = largest y (simulator z)


def write_project(dirpath: pathlib.Path, rel):
    """DEM with side walls + release rectangle shapefile."""
    head, bed = read_bed()
    cell = head["cellsize"]
    pad = int(round(WALL / cell))
    nrows, ncols = bed.shape
    dem = np.empty((nrows + 2 * pad, ncols))
    dem[pad:pad + nrows] = bed
    # Walls: rise 4 m over 1 m beyond the snow edge, then flat.
    for k in range(pad):
        rise = min(1.0, (k + 1) * cell / 1.0) * 4.0
        dem[pad - 1 - k] = bed[0] + rise
        dem[pad + nrows + k] = bed[-1] + rise
    inputs = dirpath / "Inputs"
    (inputs / "REL").mkdir(parents=True, exist_ok=True)
    with open(inputs / "bed.asc", "w") as f:
        f.write(f"ncols {ncols}\nnrows {dem.shape[0]}\nxllcorner 0\nyllcorner {-pad * cell}\n")
        f.write(f"cellsize {cell}\nnodata_value -9999\n")
        for row in dem:
            f.write(" ".join(f"{v:.3f}" for v in row) + "\n")
    w = shapefile.Writer(str(inputs / "REL" / "slab"), shapeType=shapefile.POLYGON)
    w.field("name", "C")
    w.field("thickness", "C")
    x0, x1, z0, z1 = rel["x0"], rel["x1"], rel["z0"], rel["z1"]
    w.poly([[[x0, z0], [x0, z1], [x1, z1], [x1, z0], [x0, z0]]])
    w.record("slab", f"{rel['thickness']:.3f}")
    w.close()


def run_variant(idx, name, model, overrides, rel):
    d = WORK / f"v{idx}"
    if d.exists():
        shutil.rmtree(d)
    write_project(d, rel)
    for sub in ("Outputs", "Work"):
        (d / sub).mkdir(exist_ok=True)
    cfgMain = cfgUtils.getGeneralConfig()
    cfgMain["MAIN"]["avalancheDir"] = str(d)
    cfg = cfgUtils.getModuleConfig(com1DFA, str(d), toPrint=False)
    g = cfg["GENERAL"]
    g["frictModel"] = model
    for k, v in overrides.items():
        g[k] = v
    g["rho"] = f"{rel['rho']:.1f}"
    g["relThFromFile"] = "True"
    g["meshCellSize"] = str(MESH)
    g["sphKernelRadius"] = str(MESH)
    g["dt"] = "0.01"
    g["tEnd"] = "40"
    g["resType"] = "pft|pfv|FT|FV"
    g["tSteps"] = "0:0.25"
    g["massPerParticleDeterminationMethod"] = "MPPDH"
    g["deltaTh"] = "0.1"
    g["simTypeList"] = "null"
    cfg["EXPORTS"]["useCompression"] = "False"
    com1DFA.com1DFAMain(cfgMain, cfgInfo=cfg)
    return d


def load(path):
    with rasterio.open(path) as r:
        a = r.read(1)
        t = r.transform
    xs = t.c + t.a * (np.arange(a.shape[1]) + 0.5)
    ys = t.f + t.e * (np.arange(a.shape[0]) + 0.5)
    return np.where(np.isfinite(a), a, 0.0), xs, ys


def analyse(d, rel):
    """Front (furthest x with width-averaged thickness >= THRESHOLD), mass-weighted speed."""
    files = sorted((d / "Outputs" / "com1DFA" / "peakFiles").rglob("*"))
    ts = {}
    for f in files:
        stem = f.stem
        for kind in ("_FT", "_FV"):
            if kind in stem and "_t" in stem:
                t = float(stem.split("_t")[-1])
                ts.setdefault(t, {})[kind[1:]] = f
    rows = []
    for t in sorted(ts):
        if "FT" not in ts[t] or "FV" not in ts[t]:
            continue
        ft, xs, ys = load(ts[t]["FT"])
        fv, _, _ = load(ts[t]["FV"])
        inside = (ys >= rel["z0"]) & (ys <= rel["z1"])
        # Mass-equivalent thickness per horizontal area, averaged across the snow width.
        prof = ft[inside].mean(axis=0)
        present = np.nonzero(prof >= THRESHOLD)[0]
        front = xs[present[-1]] + 0.5 * (xs[1] - xs[0]) if len(present) else 0.0
        m = ft.sum()
        mean_v = (ft * fv).sum() / m if m > 0 else 0.0
        rows.append((t, front, mean_v, float(fv.max())))
    return rows


def sim_front():
    with open(SIM / "front.csv") as f:
        return [(float(r["t"]), float(r["front_x"]), float(r["mean_speed"]), float(r["p99_speed"])) for r in csv.DictReader(f)]


def main():
    logging.getLogger().setLevel(logging.WARNING)
    rel = read_release()
    print(f"release: x {rel['x0']:.1f}-{rel['x1']:.1f} m, thickness {rel['thickness']:.2f} m, "
          f"rho {rel['rho']:.0f} kg/m3, mass {rel['mass'] / 1000:.1f} t, toe at x = {rel['x_toe']:.1f} m")
    results = {"simulator (MPM)": sim_front()}
    for i, (name, model, over) in enumerate(VARIANTS):
        print(f"running AvaFrame: {name}", flush=True)
        d = run_variant(i, name, model, over, rel)
        results[name] = analyse(d, rel)
    out = HERE / "out" / "comparison.csv"
    with open(out, "w") as f:
        f.write("model,t,front_x,mean_speed,max_speed\n")
        for name, rows in results.items():
            for t, x, v, vmax in rows:
                f.write(f"\"{name}\",{t:.2f},{x:.2f},{v:.2f},{vmax:.2f}\n")
    print()
    print(f"{'model':62} {'runout x':>9} {'past toe':>9} {'peak mean v':>12} {'peak max v':>11} {'stop t':>7}")
    for name, rows in results.items():
        runout = rows[-1][1]
        vmean = max(r[2] for r in rows)
        vmax = max(r[3] for r in rows)
        # Stop: first time the mean speed drops below 0.1 m/s after its peak.
        peak = max(range(len(rows)), key=lambda k: rows[k][2])
        stop = next((r[0] for r in rows[peak:] if r[2] < 0.1), rows[-1][0])
        print(f"{name:62} {runout:9.1f} {runout - rel['x_toe']:9.1f} {vmean:12.1f} {vmax:11.1f} {stop:7.1f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    sys.exit(main())
