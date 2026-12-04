import init, { Simulator } from "./wasm/sim_wasm.js";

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
  { title: "Stable", detail: "Drag across the snowpack to cut it. Try the pink weak layer.", cls: "" },
  { title: "Cracking…", detail: "The weak layer is failing.", cls: "cracking" },
  { title: "Avalanche!", detail: "", cls: "avalanche" },
];

async function main() {
  if (!("gpu" in navigator)) {
    showError("This simulator needs WebGPU. Try a recent Chrome, Edge, or Safari.");
    return;
  }
  await init();

  const canvas = $<HTMLCanvasElement>("sim");
  const dpr = () => Math.min(window.devicePixelRatio || 1, 2);
  const sizeCanvas = () => {
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr()));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr()));
  };
  sizeCanvas();

  let sim: Simulator;
  try {
    sim = await Simulator.create(canvas);
  } catch (e) {
    showError(`Could not initialise the GPU: ${e instanceof Error ? e.message : e}`);
    return;
  }
  $("adapter").textContent = sim.adapterName();

  new ResizeObserver(() => {
    sizeCanvas();
    sim.resize(canvas.width, canvas.height);
  }).observe(canvas);

  // ---- cutting ----
  const brush = $("brush-outline");
  let brushPx = 0;
  const devicePos = (e: PointerEvent): [number, number] => [e.offsetX * dpr(), e.offsetY * dpr()];
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    sim.pointerDown(...devicePos(e));
  });
  canvas.addEventListener("pointermove", (e) => {
    brush.hidden = false;
    brush.style.left = `${e.clientX}px`;
    brush.style.top = `${e.clientY}px`;
    if (e.buttons & 1) sim.pointerMove(...devicePos(e));
  });
  const up = () => sim.pointerUp();
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", () => (brush.hidden = true));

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
    if (e.code === "Space") {
      e.preventDefault();
      togglePause();
    } else if (e.key === "r") {
      sim.reset();
    }
  });

  $<HTMLInputElement>("weak-only").addEventListener("change", (e) =>
    sim.setWeakLayerOnly((e.target as HTMLInputElement).checked),
  );
  bindRange("brush", (v) => `${(v * 100).toFixed(0)} cm`, (v) => sim.setBrushRadius(v));
  // Scene rebuilds are debounced so dragging a slider doesn't rebuild every tick.
  bindRange("slope", (v) => `${v.toFixed(1)}°`, (v) => sim.setSlopeDeg(v), 150);
  bindRange("weak", (v) => `${v.toFixed(1)} kPa`, (v) => sim.setWeakStrength(v), 150);
  bindRange("slab", (v) => `${v.toFixed(2)} m`, (v) => sim.setSlabThickness(v), 150);
  bindRange("speed", (v) => `${v.toFixed(2)}×`, (v) => sim.setTimeScale(v));
  const quality = $<HTMLSelectElement>("quality");
  quality.addEventListener("change", () => sim.setCellSize(Number(quality.value)));
  const colorMode = $<HTMLSelectElement>("color-mode");
  colorMode.addEventListener("change", () => sim.setColorMode(Number(colorMode.value)));

  // ---- loop + stats ----
  const frameMs = new Rolling();
  const cpuMs = new Rolling();
  const ids = [
    "fps", "gpu-ms", "cpu-ms", "particles", "grid", "substeps", "sim-time",
    "slab-moving", "weak-failed", "max-speed",
  ];
  const el = Object.fromEntries(ids.map((id) => [id, $(id)]));
  const statusEl = $("status");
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
      el["particles"].textContent = s.particles.toLocaleString();
      el["grid"].textContent = `${s.gridW}×${s.gridH}`;
      el["substeps"].textContent = `${s.substeps} × ${s.dtMs.toFixed(2)} ms`;
      el["substeps"].classList.toggle("warn", s.throttled);
      el["substeps"].title = s.throttled ? "Substep cap reached: running slower than real time" : "";
      el["sim-time"].textContent = `${s.simTime.toFixed(2)} s`;
      el["slab-moving"].textContent = pct(s.slabMoving);
      el["weak-failed"].textContent = pct(s.weakFailed);
      el["max-speed"].textContent = `${s.maxSpeed.toFixed(1)} m/s`;

      const st = STATUS[s.status] ?? STATUS[1];
      statusTitle.textContent = st.title;
      statusDetail.textContent =
        s.status === 3
          ? `${pct(s.slabMoving)} of the slab released · ${s.maxSpeed.toFixed(1)} m/s`
          : s.status === 2
            ? `${pct(s.weakFailed)} of the weak layer failed`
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
