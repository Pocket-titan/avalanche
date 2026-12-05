// Real terrain from public elevation tiles (AWS Terrain Tiles, Terrarium encoding).
//
// A square-ish patch around a location is sampled, rotated so its average fall line runs down
// the diorama (+x), and handed to the simulator, which scales it uniformly into the box (slope
// angles are preserved).

const TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium";
export const TILE = 256;

export interface Location {
  name: string;
  lat: number;
  lon: number;
}

/** Example avalanche terrain (approximate coordinates). */
export const PRESETS: Location[] = [
  { name: "Weissfluhjoch, Davos (CH)", lat: 46.8335, lon: 9.8065 },
  { name: "Rogers Pass, Selkirks (CA)", lat: 51.299, lon: -117.517 },
  { name: "Little Cottonwood Canyon, Utah (US)", lat: 40.575, lon: -111.645 },
  { name: "Engelberg, Titlis (CH)", lat: 46.772, lon: 8.437 },
  { name: "Chamonix valley (FR)", lat: 45.905, lon: 6.926 },
];

/** Slope angle (°) avalanche terrain is searched for. */
const TARGET_SLOPE_DEG = 38;
/** How far from the given location to search for suitable terrain by default (m): preset
 *  coordinates are approximate. */
export const SEARCH_RADIUS = 600;

export interface Patch {
  heights: Float32Array;
  nx: number; // samples down the fall line
  nz: number; // samples across
  spacing: number; // metres between samples
  meanSlopeDeg: number;
  aspectDeg: number; // direction the slope faces (0 = north, 90 = east)
  /** How far the patch centre was moved from the requested location to find steep terrain (m). */
  movedM: number;
}

/** Web-Mercator pixel coordinates (at zoom z) of a lat/lon. */
export function toPixel(lat: number, lon: number, z: number): [number, number] {
  const n = TILE * 2 ** z;
  const x = ((lon + 180) / 360) * n;
  const s = Math.sin((lat * Math.PI) / 180);
  const y = (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * n;
  return [x, y];
}

const tileCache = new Map<string, Promise<Float32Array>>();

/** Elevations (m) of one Terrarium tile, cached (shared by the loader and the map). */
export function loadTile(z: number, x: number, y: number): Promise<Float32Array> {
  const key = `${z}/${x}/${y}`;
  let t = tileCache.get(key);
  if (!t) {
    t = fetchTile(z, x, y);
    t.catch(() => tileCache.delete(key)); // allow a retry
    tileCache.set(key, t);
  }
  return t;
}

async function fetchTile(z: number, x: number, y: number): Promise<Float32Array> {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.src = `${TILE_URL}/${z}/${x}/${y}.png`;
  await img.decode();
  const canvas = new OffscreenCanvas(TILE, TILE);
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0);
  const rgba = ctx.getImageData(0, 0, TILE, TILE).data;
  const h = new Float32Array(TILE * TILE);
  for (let i = 0; i < h.length; i++) {
    // Terrarium: height = R·256 + G + B/256 − 32768 (metres)
    h[i] = rgba[4 * i] * 256 + rgba[4 * i + 1] + rgba[4 * i + 2] / 256 - 32768;
  }
  return h;
}

/** Sample a patch `width` × `width / aspect` metres around (lat, lon), rotated so that its
 *  average downhill direction is along the first axis. */
export async function fetchPatch(
  loc: Location,
  width: number,
  aspect: number,
  searchRadius = SEARCH_RADIUS,
): Promise<Patch> {
  const z = width <= 500 ? 15 : 14;
  const metresPerPixel = (156543.03392 * Math.cos((loc.lat * Math.PI) / 180)) / 2 ** z;
  const [cx, cy] = toPixel(loc.lat, loc.lon, z);
  // Load every tile within the search area plus the patch's bounding circle.
  const radiusPx = (searchRadius + 0.75 * width) / metresPerPixel;
  const tiles = new Map<string, Promise<Float32Array>>();
  for (let ty = Math.floor((cy - radiusPx) / TILE); ty <= Math.floor((cy + radiusPx) / TILE); ty++) {
    for (let tx = Math.floor((cx - radiusPx) / TILE); tx <= Math.floor((cx + radiusPx) / TILE); tx++) {
      tiles.set(`${tx},${ty}`, loadTile(z, tx, ty));
    }
  }
  const loaded = new Map<string, Float32Array>();
  await Promise.all([...tiles].map(async ([k, p]) => loaded.set(k, await p)));
  const pixel = (px: number, py: number) => {
    const tx = Math.floor(px / TILE);
    const ty = Math.floor(py / TILE);
    const t = loaded.get(`${tx},${ty}`);
    if (!t) return NaN;
    const ix = Math.min(TILE - 1, Math.max(0, Math.floor(px - tx * TILE)));
    const iy = Math.min(TILE - 1, Math.max(0, Math.floor(py - ty * TILE)));
    return t[iy * TILE + ix];
  };
  // Bilinear elevation at an offset (east, north) in metres from the centre.
  const elevation = (east: number, north: number) => {
    const px = cx + east / metresPerPixel - 0.5;
    const py = cy - north / metresPerPixel - 0.5;
    const x0 = Math.floor(px);
    const y0 = Math.floor(py);
    const fx = px - x0;
    const fy = py - y0;
    const a = pixel(x0, y0) * (1 - fx) + pixel(x0 + 1, y0) * fx;
    const b = pixel(x0, y0 + 1) * (1 - fx) + pixel(x0 + 1, y0 + 1) * fx;
    return a * (1 - fy) + b * fy;
  };

  // Mean gradient (east, north) over the central area of a patch centred at (ce, cn).
  const meanGradient = (ce: number, cn: number, samples: number) => {
    let gx = 0;
    let gy = 0;
    let n = 0;
    const half = width * 0.4;
    const step = (2 * half) / samples;
    for (let e = -half; e <= half; e += step) {
      for (let no = -half; no <= half; no += step) {
        const dx = (elevation(ce + e + step / 2, cn + no) - elevation(ce + e - step / 2, cn + no)) / step;
        const dy = (elevation(ce + e, cn + no + step / 2) - elevation(ce + e, cn + no - step / 2)) / step;
        if (Number.isFinite(dx) && Number.isFinite(dy)) {
          gx += dx;
          gy += dy;
          n++;
        }
      }
    }
    return [gx / Math.max(n, 1), gy / Math.max(n, 1)];
  };
  // Search nearby for the patch whose mean slope is closest to typical avalanche terrain.
  let best = { e: 0, n: 0, err: Infinity };
  const searchStep = searchRadius / 4;
  for (let e = -searchRadius; e <= searchRadius; e += searchStep) {
    for (let no = -searchRadius; no <= searchRadius; no += searchStep) {
      if (Math.hypot(e, no) > searchRadius) continue;
      const [ge, gn] = meanGradient(e, no, 6);
      const slope = (Math.atan(Math.hypot(ge, gn)) * 180) / Math.PI;
      // Prefer the target slope, then staying close to the requested spot.
      const err = Math.abs(slope - TARGET_SLOPE_DEG) + Math.hypot(e, no) / 200;
      if (err < best.err) best = { e, n: no, err };
    }
  }
  const [gx, gy] = meanGradient(best.e, best.n, 20);
  // Unit vector pointing downhill (east, north), and its perpendicular.
  const g = Math.hypot(gx, gy) || 1;
  const down = [-gx / g, -gy / g];
  const across = [-down[1], down[0]];

  const nx = 81;
  const depth = width / aspect;
  const spacing = width / (nx - 1);
  const nz = Math.max(2, Math.round(depth / spacing) + 1);
  const heights = new Float32Array(nx * nz);
  for (let k = 0; k < nz; k++) {
    for (let i = 0; i < nx; i++) {
      const u = i * spacing - width / 2; // downhill
      const v = k * spacing - depth / 2; // across
      const h = elevation(best.e + u * down[0] + v * across[0], best.n + u * down[1] + v * across[1]);
      heights[k * nx + i] = Number.isFinite(h) ? h : 0;
    }
  }
  return {
    heights,
    nx,
    nz,
    spacing,
    meanSlopeDeg: (Math.atan(g) * 180) / Math.PI,
    aspectDeg: ((Math.atan2(down[0], down[1]) * 180) / Math.PI + 360) % 360,
    movedM: Math.hypot(best.e, best.n),
  };
}
