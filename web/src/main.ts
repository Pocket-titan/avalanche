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

async function main() {
  if (!("gpu" in navigator)) {
    showError("This simulator needs WebGPU. Try a recent Chrome, Edge, or Safari.");
    return;
  }
  await init();

  const canvas = $<HTMLCanvasElement>("sim");
  const sizeCanvas = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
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

  // Scene rebuilds are debounced so dragging a slider doesn't rebuild every tick.
  bindRange("slope", (v) => `${v.toFixed(1)}°`, (v) => sim.setSlopeDeg(v), 120);
  bindRange("friction", (v) => `μ = ${v.toFixed(2)}`, (v) => sim.setFriction(v), 120);
  bindRange("speed", (v) => `${v.toFixed(2)}×`, (v) => sim.setTimeScale(v));
  const quality = $<HTMLSelectElement>("quality");
  quality.addEventListener("change", () => sim.setCellSize(Number(quality.value)));
  $<HTMLInputElement>("color-speed").addEventListener("change", (e) =>
    sim.setColorMode((e.target as HTMLInputElement).checked ? 1 : 0),
  );

  // ---- loop + stats ----
  const frameMs = new Rolling();
  const cpuMs = new Rolling();
  const el = Object.fromEntries(
    ["fps", "gpu-ms", "cpu-ms", "particles", "grid", "substeps", "sim-time"].map((id) => [id, $(id)]),
  );
  let last = performance.now();
  let lastUi = last;

  const tick = (now: number) => {
    const dt = (now - last) / 1000;
    last = now;
    frameMs.push(dt * 1000);

    const t0 = performance.now();
    sim.frame(dt);
    cpuMs.push(performance.now() - t0);

    if (now - lastUi > 250) {
      lastUi = now;
      const s = sim.stats();
      el["fps"].textContent = (1000 / frameMs.mean).toFixed(0);
      el["gpu-ms"].textContent = Number.isNaN(s.gpuMs) ? "n/a" : `${s.gpuMs.toFixed(2)} ms`;
      el["cpu-ms"].textContent = `${cpuMs.mean.toFixed(2)} ms`;
      el["particles"].textContent = s.particles.toLocaleString();
      el["grid"].textContent = `${s.gridW}×${s.gridH}`;
      el["substeps"].textContent = `${s.substeps} × ${s.dtMs.toFixed(2)} ms`;
      el["substeps"].classList.toggle("warn", s.throttled);
      el["substeps"].title = s.throttled ? "Substep cap reached: running slower than real time" : "";
      el["sim-time"].textContent = `${s.simTime.toFixed(2)} s`;
      s.free();
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

main();
