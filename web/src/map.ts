// A slope-angle map for picking real terrain: hillshade with the avalanche-relevant slope bands
// coloured (as on avalanche terrain maps), built from the same elevation tiles the terrain loader
// uses. Drag to pan, scroll to zoom, click to pick a location.

import { loadTile, toPixel, TILE } from "./terrain";

const MIN_ZOOM = 2; // the whole world (the tiles go down to 0, but 2 already shows it all)
const MAX_ZOOM = 15; // highest zoom of the Terrarium tiles
/** Slope bands only mean something at high zoom (a pixel is ~76 m at zoom 11 at the equator). */
const BAND_ZOOM = 11;
/** Search radius for a location picked on the map (m): a deliberate pick, so stay close. */
export const PICK_SEARCH = 100;

/** Slope bands (degrees) and their colours, as commonly used on slope-angle maps. */
export const SLOPE_BANDS: { from: number; to: number; color: [number, number, number]; label: string }[] = [
  { from: 30, to: 35, color: [240, 214, 50], label: "30–35°" },
  { from: 35, to: 40, color: [240, 140, 40], label: "35–40°" },
  { from: 40, to: 45, color: [220, 50, 40], label: "40–45°" },
  { from: 45, to: 90, color: [150, 60, 170], label: "> 45°" },
];

function toLatLon(x: number, y: number, z: number): [number, number] {
  const n = TILE * 2 ** z;
  const lon = (x / n) * 360 - 180;
  const lat = (Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n))) * 180) / Math.PI;
  return [lat, lon];
}

/** Shade one elevation tile: hillshade (sun from the north-west) plus slope bands; zoomed out,
 * relief is exaggerated (coarse pixels flatten it), the sea is tinted and the bands are off. */
function shadeTile(h: Float32Array, metresPerPixel: number, zoom: number): ImageData {
  const exaggerate = zoom >= BAND_ZOOM ? 1 : 2 ** ((BAND_ZOOM - zoom) * 0.45);
  const bands = zoom >= BAND_ZOOM;
  const img = new ImageData(TILE, TILE);
  const at = (x: number, y: number) =>
    h[Math.min(TILE - 1, Math.max(0, y)) * TILE + Math.min(TILE - 1, Math.max(0, x))];
  const zen = (45 * Math.PI) / 180;
  const az = (315 * Math.PI) / 180;
  for (let y = 0; y < TILE; y++) {
    for (let x = 0; x < TILE; x++) {
      // One-sided at the tile edges (central differences inside), so tiles join without seams.
      const [xa, xb] = [Math.max(0, x - 1), Math.min(TILE - 1, x + 1)];
      const [ya, yb] = [Math.max(0, y - 1), Math.min(TILE - 1, y + 1)];
      const dzdx = (exaggerate * (at(xb, y) - at(xa, y))) / ((xb - xa) * metresPerPixel);
      const dzdy = (exaggerate * (at(x, yb) - at(x, ya))) / ((yb - ya) * metresPerPixel); // +y = south
      const slope = Math.atan(Math.hypot(dzdx, dzdy));
      // Aspect measured like the light azimuth (clockwise from north).
      const aspect = Math.atan2(-dzdx, dzdy);
      const shade = Math.max(
        0,
        Math.cos(zen) * Math.cos(slope) + Math.sin(zen) * Math.sin(slope) * Math.cos(az - aspect),
      );
      let r = 60 + 190 * shade;
      let g = 64 + 186 * shade;
      let b = 70 + 180 * shade;
      const deg = (slope * 180) / Math.PI;
      const band = bands ? SLOPE_BANDS.find((s) => deg >= s.from && deg < s.to) : undefined;
      if (at(x, y) <= 0 && !bands) {
        // Sea (and land below sea level, rare enough): flat blue-grey, for orientation.
        r = 38;
        g = 52;
        b = 74;
      } else if (band) {
        const a = 0.55;
        r = r * (1 - a) + band.color[0] * a;
        g = g * (1 - a) + band.color[1] * a;
        b = b * (1 - a) + band.color[2] * a;
      }
      const i = 4 * (y * TILE + x);
      img.data[i] = r;
      img.data[i + 1] = g;
      img.data[i + 2] = b;
      img.data[i + 3] = 255;
    }
  }
  return img;
}

export class SlopeMap {
  private ctx: CanvasRenderingContext2D;
  private zoom = 13;
  /** Map centre in global pixel coordinates at the current zoom. */
  private cx = 0;
  private cy = 0;
  private tiles = new Map<string, HTMLCanvasElement | "loading" | "failed">();
  private marker: [number, number] | null = null; // lat, lon
  private markerWidth = 400; // m: the area that will be loaded (along the fall line)
  private markerAspect = 2.5; // its length / width, as the simulation box
  private drag: { x: number; y: number; moved: number } | null = null;

  constructor(
    private canvas: HTMLCanvasElement,
    private onPick: (lat: number, lon: number) => void,
  ) {
    this.ctx = canvas.getContext("2d")!;
    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      this.drag = { x: e.offsetX, y: e.offsetY, moved: 0 };
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!this.drag) return;
      const dx = e.offsetX - this.drag.x;
      const dy = e.offsetY - this.drag.y;
      this.drag = { x: e.offsetX, y: e.offsetY, moved: this.drag.moved + Math.hypot(dx, dy) };
      this.cx -= dx;
      this.cy -= dy;
      this.draw();
    });
    canvas.addEventListener("pointerup", (e) => {
      const click = this.drag && this.drag.moved < 4;
      this.drag = null;
      if (click) {
        const [lat, lon] = this.screenToLatLon(e.offsetX, e.offsetY);
        this.marker = [lat, lon];
        this.draw();
        this.onPick(lat, lon);
      }
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoomAt(e.deltaY < 0 ? 1 : -1, e.offsetX, e.offsetY);
      },
      { passive: false },
    );
  }

  /** Centre the map on a location (and mark it) at the given area size (m) and aspect. */
  show(lat: number, lon: number, areaWidth: number, aspect: number) {
    this.markerWidth = areaWidth;
    this.markerAspect = aspect;
    this.marker = [lat, lon];
    [this.cx, this.cy] = toPixel(lat, lon, this.zoom);
    this.resize();
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  zoomAt(step: number, sx: number, sy: number) {
    const z = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, this.zoom + step));
    if (z === this.zoom) return;
    // Keep the point under the cursor fixed.
    const [lat, lon] = this.screenToLatLon(sx, sy);
    this.zoom = z;
    const [px, py] = toPixel(lat, lon, z);
    this.cx = px - (sx - this.canvas.clientWidth / 2);
    this.cy = py - (sy - this.canvas.clientHeight / 2);
    this.draw();
  }

  private screenToLatLon(sx: number, sy: number): [number, number] {
    return toLatLon(this.cx + sx - this.canvas.clientWidth / 2, this.cy + sy - this.canvas.clientHeight / 2, this.zoom);
  }

  private tile(z: number, x: number, y: number) {
    const key = `${z}/${x}/${y}`;
    const t = this.tiles.get(key);
    if (t) return t;
    this.tiles.set(key, "loading");
    const [lat] = toLatLon((x + 0.5) * TILE, (y + 0.5) * TILE, z);
    const mpp = (156543.03392 * Math.cos((lat * Math.PI) / 180)) / 2 ** z;
    loadTile(z, x, y)
      .then((h) => {
        const c = document.createElement("canvas");
        c.width = c.height = TILE;
        c.getContext("2d")!.putImageData(shadeTile(h, mpp, z), 0, 0);
        this.tiles.set(key, c);
        this.draw();
      })
      .catch(() => this.tiles.set(key, "failed"));
    return "loading";
  }

  draw() {
    const { ctx } = this;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    ctx.fillStyle = "#1a2232";
    ctx.fillRect(0, 0, w, h);
    const n = 2 ** this.zoom;
    const x0 = this.cx - w / 2;
    const y0 = this.cy - h / 2;
    for (let ty = Math.floor(y0 / TILE); ty <= Math.floor((y0 + h) / TILE); ty++) {
      if (ty < 0 || ty >= n) continue;
      for (let tx = Math.floor(x0 / TILE); tx <= Math.floor((x0 + w) / TILE); tx++) {
        const t = this.tile(this.zoom, ((tx % n) + n) % n, ty);
        if (t instanceof HTMLCanvasElement) ctx.drawImage(t, tx * TILE - x0, ty * TILE - y0);
      }
    }
    if (this.marker) {
      // The loader searches PICK_SEARCH m around the pick for a suitable patch, then loads `markerWidth`.
      const [px, py] = toPixel(this.marker[0], this.marker[1], this.zoom);
      const sx = px - x0;
      const sy = py - y0;
      const mpp = (156543.03392 * Math.cos((this.marker[0] * Math.PI) / 180)) / n;
      ctx.strokeStyle = "rgba(255,255,255,0.85)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(sx, sy, PICK_SEARCH / mpp, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
      const half = this.markerWidth / 2 / mpp;
      ctx.strokeRect(sx - half, sy - half / this.markerAspect, 2 * half, (2 * half) / this.markerAspect);
      ctx.fillStyle = "#fff";
      ctx.beginPath();
      ctx.arc(sx, sy, 3.5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}
