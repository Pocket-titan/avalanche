/**
 * Statistics plots: what the snowpack did since the last reset (triggers marked), as small time-series charts
 * (snow mass, fractured weak layer, speed). Plain canvas, no dependencies.
 */

export interface Sample {
  /** Simulated seconds since the reset (or since settling finished). */
  t: number;
  moving: number; // kg
  released: number; // kg
  fractured: number; // fraction of the weak layer (0–1)
  vmax: number; // m/s
  vmean: number; // m/s, rms speed of the moving snow
}

interface Series {
  name: string;
  key: keyof Sample;
  color: number; // index into SERIES_COLORS
}

interface ChartDef {
  title: string;
  unit: string;
  scale: number; // display value = sample value × scale
  series: Series[];
  digits: number;
  /** Smallest y-axis maximum (display units), so noise near zero stays flat. */
  minMax: number;
}

/** Categorical slots 1–2, validated for the dark panel surface (dataviz validator). */
const SERIES_COLORS = ["#338ced", "#e76624"];
const GRID = "rgba(255, 255, 255, 0.08)";
const AXIS_TEXT = "#8c9bb0";
const CROSSHAIR = "rgba(255, 255, 255, 0.35)";
const TRIGGER_LINE = "rgba(255, 255, 255, 0.3)";

const CHARTS: ChartDef[] = [
  {
    title: "Snow mass",
    unit: "t",
    scale: 1e-3,
    digits: 1,
    minMax: 1,
    series: [
      { name: "moving", key: "moving", color: 0 },
      { name: "released", key: "released", color: 1 },
    ],
  },
  {
    title: "Weak layer fractured",
    unit: "%",
    scale: 100,
    digits: 1,
    minMax: 100,
    series: [{ name: "fractured", key: "fractured", color: 0 }],
  },
  {
    title: "Speed",
    unit: "m/s",
    scale: 1,
    digits: 1,
    minMax: 1,
    series: [
      { name: "max", key: "vmax", color: 0 },
      { name: "rms of moving snow", key: "vmean", color: 1 },
    ],
  },
];

/** Plot area insets within each canvas (CSS px): room for the y labels, and below the last
 * chart for the time labels (the charts share one time axis). */
const PAD = { l: 30, r: 4, t: 8, b: 2 };
const X_LABELS = 12;
/** Shortest time axis (s); after that it grows continuously with the data. */
const MIN_SPAN = 5;
/** Keep at most this many samples per event (older ones are thinned out). */
const MAX_SAMPLES = 1200;
/** Sample every this many simulated seconds. */
const SAMPLE_DT = 0.05;

/** A "nice" axis maximum ≥ v (1, 2, 2.5, 5 × 10^k). */
function niceMax(v: number) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

function fmt(v: number, digits: number) {
  if (Math.abs(v) >= 100) return v.toFixed(0);
  return v.toFixed(digits);
}

export class Plots {
  private samples: Sample[] = [];
  private epoch = -1;
  /** Times of the triggers since the reset (s, same axis as the samples). */
  private triggers: number[] = [];
  private hoverT: number | null = null;
  private dirty = true;
  private charts: { def: ChartDef; canvas: HTMLCanvasElement; value: HTMLElement }[] = [];

  constructor(private root: HTMLElement) {
    const body = root.querySelector<HTMLElement>(".plots-body")!;
    for (const def of CHARTS) {
      const fig = document.createElement("figure");
      fig.className = "plot";
      const head = document.createElement("figcaption");
      const title = document.createElement("span");
      title.className = "plot-title";
      title.textContent = `${def.title} (${def.unit})`;
      const value = document.createElement("span");
      value.className = "plot-value";
      head.append(title, value);
      if (def.series.length > 1) {
        const legend = document.createElement("span");
        legend.className = "plot-legend";
        for (const s of def.series) {
          const item = document.createElement("span");
          const sw = document.createElement("i");
          sw.style.background = SERIES_COLORS[s.color];
          item.append(sw, s.name);
          legend.append(item);
        }
        head.append(legend);
      }
      const canvas = document.createElement("canvas");
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `${def.title} over time`);
      fig.append(head, canvas);
      body.append(fig);
      this.charts.push({ def, canvas, value });
      canvas.addEventListener("pointermove", (e) => this.hover(canvas, e.offsetX));
      canvas.addEventListener("pointerleave", () => {
        this.hoverT = null;
        this.dirty = true;
      });
    }
  }

  /** Feed the latest statistics (call every frame; samples by simulated time). */
  push(epoch: number, s: Sample) {
    if (epoch !== this.epoch) {
      this.epoch = epoch;
      this.samples = [];
      this.triggers = [];
      this.dirty = true;
    }
    if (s.t < 0) return;
    const last = this.samples[this.samples.length - 1];
    if (last && s.t - last.t < SAMPLE_DT) return;
    this.samples.push(s);
    if (this.samples.length > MAX_SAMPLES) this.samples = this.samples.filter((_, i) => i % 2 === 0);
    this.dirty = true;
  }

  /** Mark a trigger (cut, explosive, snowball, skier) at time `t` on the plots' axis. */
  markTrigger(t: number) {
    this.triggers.push(t);
    this.dirty = true;
  }

  get visible() {
    return !this.root.classList.contains("collapsed");
  }

  private hover(canvas: HTMLCanvasElement, x: number) {
    const w = canvas.clientWidth - PAD.l - PAD.r;
    this.hoverT = (Math.max(0, Math.min(x - PAD.l, w)) / w) * this.tMax();
    this.dirty = true;
  }

  private tMax() {
    const last = this.samples[this.samples.length - 1];
    // Grows with every sample (every 0.05 s of simulated time), so the axis rescales smoothly
    // instead of jumping a whole second at a time.
    return Math.max(MIN_SPAN, last ? last.t : 0);
  }

  private at(t: number): Sample | undefined {
    let best: Sample | undefined;
    for (const s of this.samples) {
      if (!best || Math.abs(s.t - t) < Math.abs(best.t - t)) best = s;
    }
    return best;
  }

  /** Redraw if anything changed. */
  draw() {
    if (!this.dirty || !this.visible) return;
    this.dirty = false;
    const tMax = this.tMax();
    const shown = this.hoverT !== null ? this.at(this.hoverT) : this.samples[this.samples.length - 1];
    this.charts.forEach(({ def, canvas, value }, i) => {
      // Header: values at the crosshair (or the latest), in text colour; the legend carries identity.
      value.textContent = shown
        ? def.series.map((s) => fmt((shown[s.key] as number) * def.scale, def.digits)).join(" / ") +
          (this.hoverT !== null ? ` @ ${shown.t.toFixed(1)} s` : "")
        : "–";
      this.drawChart(def, canvas, tMax, i === this.charts.length - 1);
    });
  }

  private drawChart(def: ChartDef, canvas: HTMLCanvasElement, tMax: number, timeLabels: boolean) {
    const dpr = window.devicePixelRatio || 1;
    const cw = canvas.clientWidth;
    const ch = canvas.clientHeight;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const g = canvas.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cw, ch);
    const pad = { ...PAD, b: PAD.b + (timeLabels ? X_LABELS : 0) };
    const w = cw - pad.l - pad.r;
    const h = ch - pad.t - pad.b;
    let vMax = 0;
    for (const s of this.samples) for (const ser of def.series) vMax = Math.max(vMax, (s[ser.key] as number) * def.scale);
    const yMax = niceMax(Math.max(vMax, def.minMax));
    const X = (t: number) => pad.l + (t / tMax) * w;
    const Y = (v: number) => pad.t + h - (v / yMax) * h;

    // Recessive grid: baseline, middle and top; y labels at top and middle; time labels at the
    // ends of the last chart's axis.
    g.font = "10px system-ui, sans-serif";
    g.fillStyle = AXIS_TEXT;
    g.strokeStyle = GRID;
    g.lineWidth = 1;
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (const f of [0, 0.5, 1]) {
      const y = Math.round(Y(f * yMax)) + 0.5;
      g.beginPath();
      g.moveTo(pad.l, y);
      g.lineTo(pad.l + w, y);
      g.stroke();
      if (f > 0) g.fillText((f * yMax).toFixed(yMax < 0.2 ? 2 : yMax < 2 ? 1 : 0), pad.l - 4, y);
    }
    if (timeLabels) {
      g.textBaseline = "alphabetic";
      g.textAlign = "left";
      g.fillText("0 s", pad.l, ch - 2);
      g.textAlign = "right";
      g.fillText(`${tMax.toFixed(0)} s`, pad.l + w, ch - 2);
    }

    // Triggers: faint dashed verticals.
    g.save();
    g.strokeStyle = TRIGGER_LINE;
    g.setLineDash([2, 3]);
    for (const t of this.triggers) {
      const x = Math.round(X(Math.min(t, tMax))) + 0.5;
      g.beginPath();
      g.moveTo(x, pad.t);
      g.lineTo(x, pad.t + h);
      g.stroke();
    }
    g.restore();

    // Lines: 2 px, round joins.
    g.lineWidth = 2;
    g.lineJoin = "round";
    g.lineCap = "round";
    for (const ser of def.series) {
      if (this.samples.length < 2) break;
      g.strokeStyle = SERIES_COLORS[ser.color];
      g.beginPath();
      this.samples.forEach((s, i) => {
        const x = X(s.t);
        const y = Y((s[ser.key] as number) * def.scale);
        if (i === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      });
      g.stroke();
    }

    // Crosshair and markers at the hovered time.
    if (this.hoverT !== null) {
      const s = this.at(this.hoverT);
      if (s) {
        const x = Math.round(X(s.t)) + 0.5;
        g.strokeStyle = CROSSHAIR;
        g.lineWidth = 1;
        g.beginPath();
        g.moveTo(x, pad.t);
        g.lineTo(x, pad.t + h);
        g.stroke();
        for (const ser of def.series) {
          g.fillStyle = SERIES_COLORS[ser.color];
          g.strokeStyle = "#141a26"; // surface ring
          g.lineWidth = 2;
          g.beginPath();
          g.arc(X(s.t), Y((s[ser.key] as number) * def.scale), 4, 0, 2 * Math.PI);
          g.fill();
          g.stroke();
        }
      }
    }
  }
}
