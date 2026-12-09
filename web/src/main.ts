import init, { Simulator } from "./wasm/sim_wasm.js";
import { LayerEditor, fillKindHelp } from "./layers";
import { PRESETS, fetchPatch } from "./terrain";
import { PICK_SEARCH, SLOPE_BANDS, SlopeMap } from "./map";
import { Plots } from "./plots";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

function showError(msg: string) {
  const el = $<HTMLDivElement>("error");
  el.textContent = msg;
  el.hidden = false;
}

/** Rolling average over the last N samples. */
class Rolling {
  private buf: number[] = [];
  constructor(private n = 60) {}
  push(v: number) {
    this.buf.push(v);
    if (this.buf.length > this.n) this.buf.shift();
  }
  get mean() {
    return this.buf.length ? this.buf.reduce((a, b) => a + b, 0) / this.buf.length : NaN;
  }
}

/** Bind a range input to a setter, showing the formatted value. */
function bindRange(id: string, format: (v: number) => string, apply: (v: number) => void, debounceMs = 0) {
  const input = $<HTMLInputElement>(id);
  const out = $(`${id}-value`);
  let timer: number | undefined;
  const update = () => {
    const v = Number(input.value);
    out.textContent = format(v);
    if (debounceMs === 0) return apply(v);
    clearTimeout(timer);
    timer = window.setTimeout(() => apply(v), debounceMs);
  };
  input.addEventListener("input", update);
  out.textContent = format(Number(input.value));
}

const STATUS = [
  { title: "Settling…", detail: "The snowpack is settling under gravity.", cls: "" },
  { title: "Stable", detail: "Drag across the snowpack to cut it. Try the teal weak layer.", cls: "" },
  { title: "Cracking…", detail: "The weak layer is failing.", cls: "cracking" },
  { title: "Avalanche!", detail: "", cls: "avalanche" },
  { title: "Avalanche stopped", detail: "", cls: "stopped" },
  { title: "Weak layer fractured", detail: "", cls: "cracking" },
];

async function main() {
  if (!("gpu" in navigator)) {
    showError("This simulator needs WebGPU. Try a recent Chrome, Edge, or Safari.");
    return;
  }
  await init();

  const canvas = $<HTMLCanvasElement>("sim");
  // Render resolution in canvas pixels per CSS pixel. The smoothed snow surface doesn't need
  // full retina resolution; "Auto" adapts it to the measured GPU time (dynamic resolution).
  const MAX_SCALE = 1.5;
  const MIN_SCALE = 0.6;
  let renderScale = Math.min(window.devicePixelRatio || 1, MAX_SCALE);
  let autoScale = true;
  const dpr = () => renderScale;
  /** Touch-first device (phones, tablets). */
  const coarse = window.matchMedia("(pointer: coarse)").matches;
  const sizeCanvas = () => {
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr()));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr()));
  };
  sizeCanvas();

  let sim: Simulator;
  try {
    sim = await Simulator.create(canvas, 3);
  } catch (e) {
    showError(`Could not initialise the GPU: ${e instanceof Error ? e.message : e}`);
    return;
  }
  $("adapter").textContent = sim.adapterName();
  // Dev builds: the simulator on the console, for debugging.
  if (import.meta.env.DEV) (window as unknown as { sim: Simulator }).sim = sim;
  // ?notimer: run as on GPUs without timestamp queries (most phones).
  if (new URLSearchParams(location.search).has("notimer")) sim.disableGpuTimer();
  // Dev builds: expose the simulator for debugging from the console.
  if (import.meta.env.DEV) (window as unknown as { sim: Simulator }).sim = sim;

  const applyScale = (scale: number) => {
    const clamped = Math.min(Math.max(scale, MIN_SCALE), Math.min(window.devicePixelRatio || 1, MAX_SCALE));
    if (Math.abs(clamped - renderScale) < 0.01) return;
    renderScale = clamped;
    sizeCanvas();
    sim.resize(canvas.width, canvas.height);
    $("render-scale-value").textContent = `${Math.round(100 * renderScale)}%`;
  };
  new ResizeObserver(() => {
    sizeCanvas();
    sim.resize(canvas.width, canvas.height);
  }).observe(canvas);
  $<HTMLSelectElement>("render-quality").addEventListener("change", (e) => {
    const v = (e.target as HTMLSelectElement).value;
    autoScale = v === "auto";
    if (!autoScale) applyScale(Number(v));
  });
  $("render-scale-value").textContent = `${Math.round(100 * renderScale)}%`;

  // Dynamic resolution: keep the GPU frame under ~14 ms (simulation included) by trading pixels.
  let slowTime = 0;
  let fastTime = 0;
  const adaptScale = (gpuMs: number, dtMs: number, active: boolean) => {
    if (!autoScale || Number.isNaN(gpuMs) || !active) return;
    if (gpuMs > 14) {
      slowTime += dtMs;
      fastTime = 0;
    } else if (gpuMs < 9) {
      fastTime += dtMs;
      slowTime = 0;
    } else {
      slowTime = fastTime = 0;
    }
    if (slowTime > 700) {
      applyScale(renderScale - 0.15);
      slowTime = 0;
    } else if (fastTime > 2500) {
      applyScale(renderScale + 0.1);
      fastTime = 0;
    }
  };

  // ---- cutting ----
  const brush = $("brush-outline");
  let brushPx = 0;
  const devicePos = (e: PointerEvent): [number, number] => [e.offsetX * dpr(), e.offsetY * dpr()];
  // Left button cuts; right button (or shift + left) orbits the 3D camera; wheel zooms.
  let orbiting = false;
  let lastPos: [number, number] = [0, 0];
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  // Touch: one finger uses the tool; two fingers orbit (move together) and zoom (pinch).
  const touches = new Map<number, [number, number]>();
  let gesture = false; // a two-finger gesture is running (until all fingers lift)
  const touchCentre = () => {
    const ps = [...touches.values()];
    return [(ps[0][0] + ps[1][0]) / 2, (ps[0][1] + ps[1][1]) / 2, Math.hypot(ps[0][0] - ps[1][0], ps[0][1] - ps[1][1])];
  };
  let lastCentre = [0, 0, 1];
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    if (e.pointerType === "touch") {
      touches.set(e.pointerId, devicePos(e));
      if (touches.size >= 2) {
        if (!gesture) sim.pointerUp(); // end the cut the first finger started
        gesture = true;
        lastCentre = touchCentre();
        return;
      }
    }
    lastPos = devicePos(e);
    orbiting = e.button === 2 || (e.button === 0 && e.shiftKey);
    if (!orbiting && e.button === 0) sim.pointerDown(...lastPos);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch" && touches.has(e.pointerId)) {
      touches.set(e.pointerId, devicePos(e));
      if (gesture) {
        brush.hidden = true;
        if (touches.size >= 2) {
          const c = touchCentre();
          sim.orbit(c[0] - lastCentre[0], c[1] - lastCentre[1]);
          if (c[2] > 0 && lastCentre[2] > 0) sim.zoom(lastCentre[2] / c[2]);
          lastCentre = c;
        }
        return;
      }
    }
    brush.hidden = orbiting || tool !== 0 || e.pointerType === "touch";
    brush.style.left = `${e.clientX}px`;
    brush.style.top = `${e.clientY}px`;
    const p = devicePos(e);
    if (orbiting) sim.orbit(p[0] - lastPos[0], p[1] - lastPos[1]);
    else if (e.buttons & 1) sim.pointerMove(...p);
    lastPos = p;
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      sim.zoom(Math.exp(e.deltaY * 0.001));
    },
    { passive: false },
  );
  const up = (e: PointerEvent) => {
    touches.delete(e.pointerId);
    if (gesture) {
      if (touches.size === 0) gesture = false;
      else if (touches.size >= 2) lastCentre = touchCentre();
      return;
    }
    orbiting = false;
    sim.pointerUp();
  };
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", () => (brush.hidden = true));

  // ---- mobile panels ----
  // On narrow screens the controls are a bottom sheet and the stats a one-line header; both
  // start collapsed so the simulation stays visible. Tap ☰ / the stats title to expand.
  const controlsEl = $("controls");
  const statsEl = $("stats");
  const narrow = window.matchMedia("(max-width: 700px)");
  const setCollapsed = (collapsed: boolean) => {
    controlsEl.classList.toggle("collapsed", collapsed);
    $("panel-toggle").setAttribute("aria-expanded", String(!collapsed));
  };
  $("panel-toggle").addEventListener("click", () => setCollapsed(!controlsEl.classList.contains("collapsed")));
  $("stats-title").addEventListener("click", () => statsEl.classList.toggle("collapsed"));
  const plotsEl = $("plots");
  const plots = new Plots(plotsEl);
  $("plots-title").addEventListener("click", () => plotsEl.classList.toggle("collapsed"));
  const applyNarrow = () => {
    setCollapsed(narrow.matches);
    statsEl.classList.toggle("collapsed", narrow.matches);
    plotsEl.classList.toggle("collapsed", narrow.matches);
  };
  narrow.addEventListener("change", applyNarrow);
  applyNarrow();

  // ---- controls ----
  let paused = false;
  const pauseBtn = $<HTMLButtonElement>("pause");
  const togglePause = () => {
    paused = !paused;
    sim.setPaused(paused);
    pauseBtn.textContent = paused ? "Play" : "Pause";
  };
  pauseBtn.addEventListener("click", togglePause);
  $("reset").addEventListener("click", () => sim.reset());
  window.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (document.querySelector("dialog[open]")) return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePause();
    } else if (e.key === "r") {
      sim.reset();
    } else if (e.key === "q") {
      sim.rotateView(-1);
    } else if (e.key === "e") {
      sim.rotateView(1);
    }
  });

  $<HTMLInputElement>("weak-only").addEventListener("change", (e) =>
    sim.setWeakLayerOnly((e.target as HTMLInputElement).checked),
  );
  bindRange("brush", (v) => `${(v * 100).toFixed(0)} cm`, (v) => sim.setBrushRadius(v));
  $<HTMLInputElement>("brush").max = "2";
  // Scene rebuilds are debounced so dragging a slider doesn't rebuild every tick.
  bindRange("slope", (v) => `${v.toFixed(1)}°`, (v) => sim.setSlopeDeg(v), 150);
  bindRange("weak", (v) => `${v.toFixed(1)} kPa`, (v) => sim.setWeakStrength(v), 150);
  bindRange("speed", (v) => `${v.toFixed(2)}×`, (v) => sim.setTimeScale(v));
  const QUALITY: Record<number, [string, number, boolean][]> = {
    2: [
      ["Medium (dx 0.10 m)", 0.1, true],
      ["High (dx 0.07 m)", 0.07, false],
      ["Ultra (dx 0.05 m)", 0.05, false],
    ],
    3: [
      ["Low (dx 0.35 m)", 0.35, false],
      ["Medium (dx 0.25 m)", 0.25, true],
      ["High (dx 0.20 m)", 0.2, false],
    ],
  };
  const quality = $<HTMLSelectElement>("quality");
  const fillQuality = (dim: number) => {
    quality.replaceChildren(
      ...QUALITY[dim].map(([label, dx, selected], i) => {
        // Phones: Low by default; their GPUs can't run Medium anywhere near real time.
        const pick = coarse && dim === 3 ? i === 0 : selected;
        return new Option(label, String(dx), pick, pick);
      }),
    );
  };
  quality.addEventListener("change", () => sim.setCellSize(Number(quality.value)));
  const snowType = (v: number) =>
    v <= -0.65 ? "dry powder" : v < -0.15 ? "dry" : v <= 0.15 ? "normal" : v < 0.65 ? "moist" : "wet, sticky";
  bindRange("snow-type", snowType, (v) => sim.setSnowType(v), 150);
  bindRange("bowl", (v) => (v === 0 ? "flat" : `${(v * 100).toFixed(1)}`), (v) => sim.setBowl(v), 150);
  // Each mode has its own calibrated defaults (see PLAN.md); load them on switch.
  const DEFAULTS: Record<number, { slope: number }> = {
    2: { slope: 38 },
    3: { slope: 42 },
  };
  const setSlider = (id: string, v: number) => {
    const input = $<HTMLInputElement>(id);
    input.value = String(v);
    input.dispatchEvent(new Event("input"));
  };
  const layers = new LayerEditor(
    sim,
    $("layers"),
    $<HTMLSelectElement>("scenario"),
    $<HTMLButtonElement>("add-layer"),
  );
  // Keep the strength slider in sync with the scenario's suggested value (no rebuild: the
  // simulator already has it).
  layers.onScenario = (kpa) => {
    if (Number.isNaN(kpa)) return;
    const input = $<HTMLInputElement>("weak");
    input.value = String(kpa);
    $("weak-value").textContent = `${kpa.toFixed(1)} kPa`;
  };
  // Help dialog.
  const help = $<HTMLDialogElement>("help-dialog");
  fillKindHelp($("help-kinds"));
  $("help").addEventListener("click", () => help.showModal());
  if (!localStorage.getItem("seen-help")) {
    localStorage.setItem("seen-help", "1");
    help.showModal();
  }

  const dimension = $<HTMLSelectElement>("dimension");
  const applyDimension = () => {
    const dim = Number(dimension.value);
    sim.setDimension(dim);
    setSlider("slope", DEFAULTS[dim].slope);
    layers.loadScenario(0);
    fillQuality(dim);
    if (coarse && dim === 3) sim.setCellSize(Number(quality.value));
    for (const id of ["snow-type-row", "bowl-row", "sun-az-row", "sun-el-row", "sun-intensity-row", "view-buttons", "tools", "terrain-section", "terrain-controls"])
      $(id).hidden = dim !== 3;
    if (dim !== 3) setTool(0);
    $("saw-hint").textContent =
      dim === 3
        ? coarse
          ? "Drag on the slope to cut; hold to cut deeper. Two fingers: orbit, pinch to zoom."
          : "Drag on the slope to cut; hold to cut deeper. Right-drag to orbit, scroll to zoom."
        : "Drag to cut. Hold still to cut wider.";
  };
  dimension.addEventListener("change", applyDimension);
  applyDimension();
  // Real terrain (3D).
  const terrainSource = $<HTMLSelectElement>("terrain-source");
  PRESETS.forEach((p, i) => terrainSource.add(new Option(p.name, String(i))));
  terrainSource.add(new Option("Custom coordinates…", "custom"));
  const terrainStatus = $("terrain-status");
  const setRealTerrainUi = (real: boolean) => {
    for (const id of ["slope", "bowl"]) $<HTMLInputElement>(id).disabled = real;
    $("terrain-area-row").hidden = !real && terrainSource.value === "synthetic";
    $("terrain-load").hidden = terrainSource.value === "synthetic";
    $("terrain-custom").hidden = terrainSource.value !== "custom";
  };
  terrainSource.addEventListener("change", () => {
    searchRadius = undefined;
    if (terrainSource.value === "synthetic") {
      sim.clearRealTerrain();
      terrainStatus.textContent = "";
      setRealTerrainUi(false);
      return;
    }
    setRealTerrainUi(true);
    if (terrainSource.value !== "custom") loadTerrain();
  });
  let searchRadius: number | undefined; // undefined: the loader's default (presets)
  const loadTerrain = async () => {
    const preset = PRESETS[Number(terrainSource.value)];
    const loc =
      terrainSource.value === "custom"
        ? {
            name: "Custom",
            lat: Number($<HTMLInputElement>("terrain-lat").value),
            lon: Number($<HTMLInputElement>("terrain-lon").value),
          }
        : preset;
    if (!Number.isFinite(loc.lat) || !Number.isFinite(loc.lon) || Math.abs(loc.lat) > 85) {
      terrainStatus.textContent = "Enter a latitude and longitude.";
      return;
    }
    const width = Number($<HTMLSelectElement>("terrain-area").value);
    terrainStatus.textContent = "Loading elevation data…";
    try {
      // Same footprint aspect as the box (30 m × 12 m).
      const patch = await fetchPatch(loc, width, 2.5, searchRadius);
      sim.setRealTerrain(patch.heights, patch.nx, patch.nz, patch.spacing);
      const faces = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(patch.aspectDeg / 45) % 8];
      const moved = patch.movedM > 1 ? ` (steepest suitable patch, ${Math.round(patch.movedM)} m from the location)` : "";
      terrainStatus.textContent =
        `Mean slope ${patch.meanSlopeDeg.toFixed(0)}°, facing ${faces}${moved}. ` +
        `Scaled 1:${Math.round(width / 30)} into the box (angles preserved). Elevation: AWS Terrain Tiles.`;
    } catch (e) {
      terrainStatus.textContent = `Could not load elevation data (${e instanceof Error ? e.message : e}).`;
    }
  };
  $("terrain-load").addEventListener("click", loadTerrain);

  // Slope-angle map to pick a location.
  const mapDialog = $<HTMLDialogElement>("map-dialog");
  const mapLoad = $<HTMLButtonElement>("map-load");
  let picked: [number, number] | null = null;
  const slopeMap = new SlopeMap($<HTMLCanvasElement>("map-canvas"), (lat, lon) => {
    picked = [lat, lon];
    mapLoad.disabled = false;
    mapLoad.textContent = `Load ${lat.toFixed(4)}, ${lon.toFixed(4)}`;
  });
  $("map-legend").innerHTML = SLOPE_BANDS.map(
    (b) => `<span><i style="background: rgb(${b.color.join(",")})"></i>${b.label}</span>`,
  ).join("");
  $("terrain-map").addEventListener("click", () => {
    const lat = Number($<HTMLInputElement>("terrain-lat").value);
    const lon = Number($<HTMLInputElement>("terrain-lon").value);
    const preset = PRESETS[Number(terrainSource.value)] ?? PRESETS[0];
    const start =
      terrainSource.value === "custom" && Number.isFinite(lat) && Number.isFinite(lon) && (lat || lon)
        ? { lat, lon }
        : preset;
    picked = null;
    mapLoad.disabled = true;
    mapLoad.textContent = "Load this spot";
    mapDialog.showModal();
    slopeMap.show(start.lat, start.lon, Number($<HTMLSelectElement>("terrain-area").value));
  });
  mapLoad.addEventListener("click", () => {
    if (!picked) return;
    $<HTMLInputElement>("terrain-lat").value = picked[0].toFixed(5);
    $<HTMLInputElement>("terrain-lon").value = picked[1].toFixed(5);
    terrainSource.value = "custom";
    setRealTerrainUi(true);
    mapDialog.close();
    searchRadius = PICK_SEARCH;
    loadTerrain();
  });
  window.addEventListener("resize", () => mapDialog.open && slopeMap.resize());
  $("terrain-area").addEventListener("change", () => terrainSource.value !== "synthetic" && loadTerrain());

  // Trigger tools (skier, explosive and snowball are 3D only).
  let tool = 0;
  const TOOL_HINTS = [
    "",
    "Draw a route on the slope; when you let go, a skier skis it at 6 m/s, carving a track and loading the snowpack.",
    "Click on the snow to set off a charge.",
    "Click on the slope to drop a sticky 1 m snowball (~200 kg); it rolls down.",
  ];
  const toolButtons = [...document.querySelectorAll<HTMLButtonElement>("#tools button")];
  const setTool = (t: number) => {
    tool = t;
    sim.setTool(t);
    for (const b of toolButtons) b.classList.toggle("active", Number(b.dataset.tool) === t);
    $("tool-hint").textContent = TOOL_HINTS[t];
    $("tool-hint").hidden = t === 0;
    $("saw-hint").hidden = t !== 0;
  };
  for (const b of toolButtons) b.addEventListener("click", () => setTool(Number(b.dataset.tool)));
  const skierEl = $("skier");
  const routeEl = document.querySelector<SVGPolylineElement>("#skier-route polyline")!;
  let routeKey = "";

  // View rotation and sun.
  $("rot-left").addEventListener("click", () => sim.rotateView(-1));
  $("rot-right").addEventListener("click", () => sim.rotateView(1));
  $("rot-reset").addEventListener("click", () => sim.resetView());
  const applySun = () =>
    sim.setSun(Number($<HTMLInputElement>("sun-az").value), Number($<HTMLInputElement>("sun-el").value));
  bindRange("sun-az", (v) => `${v.toFixed(0)}°`, applySun);
  bindRange("sun-el", (v) => `${v.toFixed(0)}°`, applySun);
  bindRange("sun-intensity", (v) => `${Math.round(v * 100)}%`, (v) => sim.setSunIntensity(v));
  const colorMode = $<HTMLSelectElement>("color-mode");
  colorMode.addEventListener("change", () => sim.setColorMode(Number(colorMode.value)));

  // ---- loop + stats ----
  const frameMs = new Rolling();
  const cpuMs = new Rolling();
  const ids = [
    "fps", "gpu-ms", "cpu-ms", "particles", "grid", "cut-depth", "sim-speed", "substeps", "sim-time",
    "slab-moving", "weak-failed", "max-speed",
  ];
  const el = Object.fromEntries(ids.map((id) => [id, $(id)]));
  const statusEl = $("status");
  const breakdownEl = $("gpu-breakdown");
  const statusTitle = $("status-title");
  const statusDetail = $("status-detail");
  const settleBar = $("settle-bar");
  const settleFill = $("settle-fill");
  const pct = (f: number) => `${(100 * f).toFixed(f < 0.1 ? 1 : 0)}%`;
  let last = performance.now();
  let lastUi = last;

  const tick = (now: number) => {
    const dt = (now - last) / 1000;
    last = now;
    frameMs.push(dt * 1000);

    const t0 = performance.now();
    sim.frame(dt);
    cpuMs.push(performance.now() - t0);

    const s = sim.stats();
    plotsEl.hidden = s.dim !== 3;
    if (s.dim === 3 && s.status !== 0) {
      plots.push(s.triggerCount, {
        t: s.simTime - s.triggerTime,
        kinetic: s.kinetic,
        moving: s.movingMass,
        released: s.releasedMass,
        area: s.fracturedArea,
        front: s.frontReach,
        vmax: s.maxSpeed,
        vmean: s.movingSpeed,
      });
      plots.draw();
    }
    adaptScale(s.gpuMs, dt * 1000, !s.asleep && !paused);
    const sk = sim.skierScreen();
    skierEl.hidden = sk.length === 0;
    if (sk.length) {
      skierEl.style.left = `${sk[0] / dpr()}px`;
      skierEl.style.top = `${sk[1] / dpr()}px`;
    }
    // Planned route still ahead of the skier (the skis carve the part behind into the snow).
    const route = sim.skierRouteScreen();
    let points = "";
    for (let i = 0; i + 1 < route.length; i += 2)
      points += `${(route[i] / dpr()).toFixed(1)},${(route[i + 1] / dpr()).toFixed(1)} `;
    if (points !== routeKey) {
      routeKey = points;
      routeEl.setAttribute("points", points);
    }
    // Brush outline every frame (it grows while held).
    if (Math.abs(s.brushPx - brushPx) > 0.5) {
      brushPx = s.brushPx;
      const css = (2 * brushPx) / dpr();
      brush.style.width = brush.style.height = `${css}px`;
    }

    if (now - lastUi > 200) {
      lastUi = now;
      el["fps"].textContent = (1000 / frameMs.mean).toFixed(0);
      el["gpu-ms"].textContent = Number.isNaN(s.gpuMs) ? "n/a" : `${s.gpuMs.toFixed(2)} ms`;
      el["cpu-ms"].textContent = `${cpuMs.mean.toFixed(2)} ms`;
      breakdownEl.textContent = sim.gpuBreakdown();
      el["particles"].textContent = s.particles.toLocaleString();
      el["grid"].textContent = s.gridD > 1 ? `${s.gridW}×${s.gridH}×${s.gridD}` : `${s.gridW}×${s.gridH}`;
      el["cut-depth"].textContent =
        s.dim === 2 ? "–" : Number.isFinite(s.brushDepth) ? `${s.brushDepth.toFixed(2)} m` : "weak layer";
      el["substeps"].textContent = `${s.substeps} × ${s.dtMs.toFixed(2)} ms`;
      el["substeps"].classList.toggle("warn", s.throttled);
      el["substeps"].title = s.throttled ? "Substep cap reached: running slower than real time" : "";
      el["sim-time"].textContent = `${s.simTime.toFixed(2)} s`;
      el["sim-speed"].textContent = s.asleep ? "at rest (idle)" : paused ? "paused" : `${Math.round(100 * s.realtime)}% of real time`;
      el["sim-speed"].classList.toggle("warn", !s.asleep && !paused && s.realtime < 0.9);
      el["slab-moving"].textContent = pct(s.slabMoving);
      el["weak-failed"].textContent = pct(s.weakFailed);
      el["max-speed"].textContent = `${s.maxSpeed.toFixed(1)} m/s`;

      const st = STATUS[s.status] ?? STATUS[1];
      statusTitle.textContent = st.title;
      const tonnes = (kg: number) => `${(kg / 1000).toFixed(kg < 10000 ? 1 : 0)} t`;
      const area = `${s.fracturedArea.toFixed(s.fracturedArea < 10 ? 1 : 0)} m²`;
      statusDetail.textContent =
        s.dim !== 3
          ? s.status === 3 || s.status === 4
            ? `${pct(s.slabMoving)} of the slab moving · ${s.maxSpeed.toFixed(1)} m/s`
            : s.status === 2 || s.status === 5
              ? `${pct(s.weakFailed)} of the weak layer failed`
              : st.detail
          : s.status === 2
            ? `${area} of weak layer fractured so far`
            : s.status === 3
              ? `${tonnes(s.movingMass)} of snow moving · up to ${s.maxSpeed.toFixed(1)} m/s`
              : s.status === 4
                ? `${tonnes(s.releasedMass)} released · front ran ${plots.maxFront.toFixed(0)} m downhill`
                : s.status === 5
                  ? `${area} collapsed ("whumpf"), but the slab held`
                  : st.detail;
      statusEl.className = `panel ${st.cls}`;
      settleBar.hidden = s.status !== 0;
      settleFill.style.width = `${(100 * s.settleProgress).toFixed(0)}%`;
    }
    s.free();
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

main();
