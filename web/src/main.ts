import init, { Simulator } from "./wasm/sim_wasm.js";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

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

  const slope = $<HTMLInputElement>("slope");
  const slopeValue = $("slope-value");
  const applySlope = () => {
    sim.setSlopeDeg(Number(slope.value));
    slopeValue.textContent = `${Number(slope.value).toFixed(1)}°`;
  };
  slope.addEventListener("input", applySlope);
  applySlope();

  const frameMs = new Rolling();
  const workMs = new Rolling();
  const fpsEl = $("fps");
  const frameEl = $("frame-ms");
  const gpuEl = $("gpu-ms");
  let last = performance.now();
  let lastUi = last;

  const tick = (now: number) => {
    const dt = (now - last) / 1000;
    last = now;
    frameMs.push(dt * 1000);

    const t0 = performance.now();
    sim.frame(dt);
    workMs.push(performance.now() - t0);

    if (now - lastUi > 250) {
      lastUi = now;
      fpsEl.textContent = (1000 / frameMs.mean).toFixed(0);
      frameEl.textContent = `${workMs.mean.toFixed(2)} ms CPU`;
      const gpu = sim.gpuMs();
      gpuEl.textContent = Number.isNaN(gpu) ? "n/a" : `${gpu.toFixed(2)} ms`;
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

main();
