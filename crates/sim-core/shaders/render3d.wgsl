// 3D diorama renderer.
//
// Passes (see render3.rs):
//   shadow     terrain + walls + particles from the sun into a depth map
//   scene      sky, terrain, soil walls (shadowed)
//   particles  sphere imposters → eye depth (R32F) + albedo, depth-tested against terrain
//   blur_h/v   bilateral blur of the eye depth → smooth snow surface
//   composite  normals from the smoothed depth, snow shading (wrap light, blue shadows, sparkle)
//
// The camera (and the sun) are orthographic, given by pre-scaled basis vectors.

struct View3 {
    look_at: vec3<f32>,
    point_size: f32,          // particle sprite diameter (m)
    right_s: vec3<f32>,       // camera right / half-width   (world → NDC x)
    color_mode: u32,          // 0 natural, 1 speed, 2 damage, 3 layers
    up_s: vec3<f32>,          // camera up / half-height     (world → NDC y)
    terrain_step: f32,
    depth_s: vec3<f32>,       // eye / (4·radius)            (world → depth)
    snow_scale: f32,          // snow-surface textures size / screen size (e.g. 0.5)
    right: vec3<f32>,
    half_w: f32,              // visible half-width (m)
    up: vec3<f32>,
    half_h: f32,              // visible half-height (m)
    eye: vec3<f32>,           // unit vector from look_at towards the eye
    radius: f32,              // scene bounding radius (m)
    light: vec3<f32>,         // unit vector towards the sun
    px_per_m: f32,            // snow-texture pixels per metre
    light_right_s: vec3<f32>, // sun camera basis, scaled to [-1, 1]
    blur_world: f32,          // bilateral filter radius (m)
    light_up_s: vec3<f32>,
    depth_sigma: f32,         // bilateral depth tolerance (m)
    light_depth_s: vec3<f32>,
    _pad0: f32,
    light_center: vec3<f32>,
    res_x: f32,               // snow-texture resolution
    terrain: Terrain3,
    domain: vec3<f32>,
    res_y: f32,
    sun: vec3<f32>,           // sunlight colour × intensity (warmer and dimmer when low)
    taa_alpha: f32,           // weight of this frame in the temporal blend (1 = no history)
    prev_look_at: vec3<f32>,  // last frame's camera, unjittered (TAA reprojection)
    frame: u32,
    prev_right_s: vec3<f32>,
    jitter_x: f32,            // sub-pixel camera offset this frame (NDC)
    prev_up_s: vec3<f32>,
    jitter_y: f32,
};

@group(0) @binding(0) var<uniform> view: View3;
@group(0) @binding(1) var<storage, read> particles: array<Particle3>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
// Live particles per grid cell after a header (grid size, bitcast dx); see occupancy3d.wgsl.
@group(0) @binding(3) var<storage, read> occupancy: array<u32>;

fn cell_count(x: vec3<f32>) -> u32 {
    let g = vec3<i32>(i32(occupancy[0]), i32(occupancy[1]), i32(occupancy[2]));
    let c = vec3<i32>(floor(x / bitcast<f32>(occupancy[3])));
    if any(c < vec3<i32>(0)) || any(c >= g) {
        return 0u;
    }
    return occupancy[4 + (c.z * g.y + c.y) * g.x + c.x];
}

/// A particle is buried (can't be seen from direction `dir`) when the cells 0.3 m and 0.5 m
/// towards `dir` are well filled with snow: two or more particle layers cover it. Skipping
/// these avoids shading the ~10 hidden layers of the snowpack.
fn buried(x: vec3<f32>, dir: vec3<f32>) -> bool {
    return cell_count(x + 0.3 * dir) >= 4u && cell_count(x + 0.5 * dir) >= 4u;
}

// ---- visible-particle lists (compute) --------------------------------------------------
// visible[0..4] / [4..8]: DrawIndirectArgs for the snow and shadow particle draws, then the
// snow list and the shadow list (arrayLength(particles) entries each).
@group(0) @binding(4) var<storage, read> visible: array<u32>;
@group(1) @binding(5) var<storage, read_write> visible_out: array<atomic<u32>>;
// Spray: loose snow in flight, splatted into a density grid (fixed-point, SPRAY_FP per particle)
// by `cull`, ray-marched by `volume_fs`. Bounds: [count, min cell xyz, max cell xyz, pad].
@group(1) @binding(6) var<storage, read_write> spray_out: array<atomic<u32>>;
@group(1) @binding(7) var<storage, read_write> spray_bounds_out: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> spray: array<u32>;
@group(0) @binding(6) var<storage, read> spray_bounds: array<u32>;
const SPRAY_FP: f32 = 64.0;
const SPRAY_SPEED: f32 = 2.0;   // m/s: only flying snow
const SPRAY_SPARSE: u32 = 2u;   // particles in its cell and the cell below: isolated, not a flow
const SPRAY_EXT: f32 = 4.0;     // extinction per particle per cell (1/m)

/// Loose snow in flight: broken up, fast and isolated (not part of a dense flow or the
/// snowpack). Drawn as a translucent volume instead of solid sprites.
fn is_spray(p: Particle3) -> bool {
    if p.damage < 1.0 || length(p.v) < SPRAY_SPEED {
        return false;
    }
    let dx = bitcast<f32>(occupancy[3]);
    return cell_count(p.x) <= SPRAY_SPARSE && cell_count(p.x - vec3<f32>(0.0, dx, 0.0)) <= SPRAY_SPARSE;
}

/// Index of the "any spray here" flag of the 4×4×4-cell block holding cell `c` (after the
/// cells in the same buffer), or -1 outside the grid.
fn spray_block(c: vec3<i32>) -> i32 {
    let g = vec3<i32>(i32(occupancy[0]), i32(occupancy[1]), i32(occupancy[2]));
    if any(c < vec3<i32>(0)) || any(c >= g) {
        return -1;
    }
    let nb = (g + 3) / 4;
    let b = c / 4;
    return g.x * g.y * g.z + (b.z * nb.y + b.y) * nb.x + b.x;
}

fn spray_index(c: vec3<i32>) -> i32 {
    let g = vec3<i32>(i32(occupancy[0]), i32(occupancy[1]), i32(occupancy[2]));
    if any(c < vec3<i32>(0)) || any(c >= g) {
        return -1;
    }
    return (c.z * g.y + c.y) * g.x + c.x;
}

/// Add a particle to the spray grid, trilinearly over the 8 cells around it.
fn splat_spray(x: vec3<f32>) {
    let g = x / bitcast<f32>(occupancy[3]) - 0.5;
    let b = vec3<i32>(floor(g));
    let f = g - floor(g);
    for (var k = 0; k < 8; k++) {
        let o = vec3<i32>(k & 1, (k >> 1) & 1, k >> 2);
        let w = select(1.0 - f, f, vec3<bool>(o == vec3<i32>(1)));
        let i = spray_index(b + o);
        if i >= 0 {
            atomicAdd(&spray_out[i], u32(w.x * w.y * w.z * SPRAY_FP + 0.5));
            atomicMax(&spray_out[spray_block(b + o)], 1u);
        }
    }
    atomicAdd(&spray_bounds_out[0], 1u);
    for (var a = 0; a < 3; a++) {
        atomicMin(&spray_bounds_out[1 + a], u32(max(b[a], 0)));
        atomicMax(&spray_bounds_out[4 + a], u32(max(b[a] + 1, 0)));
    }
}
const VISIBLE_HEADER: u32 = 8u;

// Loose debris in flight is a thin, translucent spray in reality: it shouldn't cast hard
// shadows. Intact snow (including the sliding slab) still does.
fn casts_shadow(p: Particle3) -> bool {
    return !(p.damage >= 1.0 && length(p.v) > 1.5) && !buried(p.x, view.light);
}

var<workgroup> wg_count: array<atomic<u32>, 2>;
var<workgroup> wg_base: array<u32, 2>;

@compute @workgroup_size(256)
fn cull(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let n = arrayLength(&particles);
    if lid == 0u {
        atomicStore(&wg_count[0], 0u);
        atomicStore(&wg_count[1], 0u);
    }
    if id.x == 0u {
        atomicStore(&visible_out[0], 6u); // vertices per quad
        atomicStore(&visible_out[4], 6u);
    }
    workgroupBarrier();
    var eye = false;
    var sun = false;
    if id.x < n {
        let p = particles[id.x];
        if p.material != DEAD {
            if is_spray(p) {
                splat_spray(p.x);
            } else {
                eye = !buried(p.x, view.eye);
                sun = casts_shadow(p);
            }
        }
    }
    // Reserve list space once per workgroup rather than per particle.
    var slot_eye = 0u;
    var slot_sun = 0u;
    if eye {
        slot_eye = atomicAdd(&wg_count[0], 1u);
    }
    if sun {
        slot_sun = atomicAdd(&wg_count[1], 1u);
    }
    workgroupBarrier();
    if lid == 0u {
        wg_base[0] = atomicAdd(&visible_out[1], atomicLoad(&wg_count[0]));
        wg_base[1] = atomicAdd(&visible_out[5], atomicLoad(&wg_count[1]));
    }
    workgroupBarrier();
    if eye {
        atomicStore(&visible_out[VISIBLE_HEADER + wg_base[0] + slot_eye], id.x);
    }
    if sun {
        atomicStore(&visible_out[VISIBLE_HEADER + n + wg_base[1] + slot_sun], id.x);
    }
}

@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;

// Screen-space textures (blur and composite passes).
@group(2) @binding(0) var tex_depth_raw: texture_2d<f32>;
@group(2) @binding(1) var tex_depth_smooth: texture_2d<f32>;
@group(2) @binding(2) var tex_albedo: texture_2d<f32>;
@group(2) @binding(3) var tex_blur_in: texture_2d<f32>;

const NO_SNOW: f32 = -1.0e9;
const QUAD = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
);
const SKY = vec3<f32>(0.42, 0.55, 0.80);
// Sky light on snow: the open sky's blue, which is what colours snow shadows.
const SNOW_SKY = vec3<f32>(0.34, 0.45, 0.70);

fn to_clip(p: vec3<f32>) -> vec4<f32> {
    let d = p - view.look_at;
    // Jittered by a sub-pixel offset that changes every frame; TAA averages it out.
    return vec4<f32>(dot(d, view.right_s) + view.jitter_x, dot(d, view.up_s) + view.jitter_y, 0.5 - dot(d, view.depth_s), 1.0);
}

fn to_light_clip(p: vec3<f32>) -> vec4<f32> {
    let d = p - view.light_center;
    return vec4<f32>(dot(d, view.light_right_s), dot(d, view.light_up_s), 0.5 - dot(d, view.light_depth_s), 1.0);
}

/// 1 = lit, 0 = in shadow (3×3 PCF). `n` offsets the lookup to avoid shadow acne.
fn sun_visibility(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let c = to_light_clip(p + n * 0.08);
    let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return 1.0;
    }
    // 12-tap Poisson disc, ~3 texels (≈6 cm) wide: soft edges, and specks smaller than the
    // disc only darken partially instead of casting crisp lines.
    let texel = 3.0 / vec2<f32>(textureDimensions(shadow_map));
    // The disc is rotated per point and per frame: the pattern turns into noise that TAA averages.
    let a = 6.2832 * hash31(floor(p * 160.0) + vec3<f32>(f32(view.frame & 15u) * 7.0));
    let rot = mat2x2<f32>(cos(a), sin(a), -sin(a), cos(a));
    var sum = 0.0;
    for (var i = 0; i < 12; i++) {
        sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + rot * POISSON[i] * texel, c.z - 0.0015);
    }
    return sum / 12.0;
}

/// Single-tap sun visibility (for the spray volume, where many samples per pixel are averaged).
fn sun_visibility_1(p: vec3<f32>) -> f32 {
    let c = to_light_clip(p + view.light * 0.08);
    let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, c.z - 0.0015);
}

/// Snow the sunlight has crossed to reach `p` (m): the distance from the first sun-facing
/// surface in the shadow map to `p`, averaged over 4 taps. ~0 on lit snow; large behind terrain.
fn sun_thickness(p: vec3<f32>) -> f32 {
    let c = to_light_clip(p);
    let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return 0.0;
    }
    let size = vec2<f32>(textureDimensions(shadow_map));
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        let t = vec2<i32>(clamp((uv + POISSON[i * 3] * 2.0 / size) * size, vec2<f32>(0.0), size - 1.0));
        sum += max(c.z - textureLoad(shadow_map, t, 0), 0.0);
    }
    // Light-space depth spans 2·light_r metres over [0, 1].
    return 0.25 * sum / length(view.light_depth_s);
}

/// Light diffusing through snow: how far it gets before being scattered out or absorbed (m).
/// Ice absorbs red most, so light that has travelled through snow comes out blue.
const SNOW_MFP = vec3<f32>(0.05, 0.085, 0.15);

const POISSON = array<vec2<f32>, 12>(
    vec2<f32>(-0.326, -0.406), vec2<f32>(-0.840, -0.074), vec2<f32>(-0.696, 0.457),
    vec2<f32>(-0.203, 0.621), vec2<f32>(0.962, -0.195), vec2<f32>(0.473, -0.480),
    vec2<f32>(0.519, 0.767), vec2<f32>(0.185, -0.893), vec2<f32>(0.507, 0.064),
    vec2<f32>(0.896, 0.412), vec2<f32>(-0.322, -0.933), vec2<f32>(-0.792, -0.598),
);

const EXPOSURE: f32 = 1.2;

// Khronos PBR Neutral tone curve: linear (true colours) up to ~0.76, then highlights roll off
// to white. Unlike the ACES fit used before, it doesn't push bright snow down into grey or shift
// its hue. Output stays linear; the sRGB target encodes it.
fn tonemap(c_in: vec3<f32>) -> vec3<f32> {
    var c = c_in * EXPOSURE;
    let start = 0.76;
    let x = min(c.r, min(c.g, c.b));
    c -= select(0.04, x - 6.25 * x * x, x < 0.08);
    let peak = max(c.r, max(c.g, c.b));
    if peak < start {
        return max(c, vec3<f32>(0.0));
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
    return clamp(mix(c, vec3<f32>(new_peak), g), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn shade_ground(albedo: vec3<f32>, n: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let vis = sun_visibility(p, n);
    let sun = max(dot(n, view.light), 0.0) * vis;
    let sky = 0.5 + 0.5 * n.y;
    return tonemap(albedo * (view.sun * 2.2 * sun + SKY * 0.9 * sky));
}

// ---- fullscreen + sky ---------------------------------------------------------------

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn fullscreen_vs(@builtin(vertex_index) i: u32) -> FsOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: FsOut;
    out.pos = vec4<f32>(p * 2.0 - 1.0, 1.0, 1.0);
    out.uv = p;
    return out;
}

@fragment
fn sky_fs(in: FsOut) -> @location(0) vec4<f32> {
    let horizon = vec3<f32>(0.80, 0.86, 0.92);
    let zenith = vec3<f32>(0.20, 0.38, 0.68);
    return vec4<f32>(mix(horizon, zenith, pow(clamp(in.uv.y, 0.0, 1.0), 0.8)), 1.0);
}

// ---- terrain + walls ------------------------------------------------------------------

struct SurfOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

fn terrain_vertex(vi: u32) -> vec3<f32> {
    let nx = u32(ceil(view.domain.x / view.terrain_step));
    let cell = vi / 6u;
    let q = QUAD[vi % 6u];
    let xz = min((vec2<f32>(f32(cell % nx), f32(cell / nx)) + q) * view.terrain_step, view.domain.xz);
    return vec3<f32>(xz.x, t3_height(view.terrain, xz.x, xz.y), xz.y);
}

@vertex
fn terrain_vs(@builtin(vertex_index) vi: u32) -> SurfOut {
    let p = terrain_vertex(vi);
    var out: SurfOut;
    out.pos = to_clip(p);
    out.world = p;
    out.normal = t3_normal(view.terrain, p.x, p.z);
    return out;
}

// ---- procedural soil ----------------------------------------------------------------

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn value_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash31(i);
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z,
    );
}

/// Fractal noise whose octaves fade out once they are finer than ~2 pixels (`footprint` = world
/// size of a pixel), so the pattern never aliases into bands or moiré.
fn fbm(p: vec3<f32>, footprint: f32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    var norm = 0.0;
    for (var o = 0; o < 6; o++) {
        let fade = clamp(1.5 - footprint * freq * 2.0, 0.0, 1.0);
        sum += amp * fade * (value_noise(p * freq) - 0.5);
        norm += amp;
        amp *= 0.55;
        freq *= 2.1;
    }
    return sum / norm;
}

/// Dark, damp mountain soil: mottled mud tones, fine grit and the odd pale pebble.
/// `depth` = metres below the ground surface (0 at the surface).
fn soil_albedo(p: vec3<f32>, depth: f32, footprint: f32) -> vec3<f32> {
    let mottle = fbm(p * 0.6, footprint * 0.6);            // large patches
    let grit = fbm(p * 9.0 + 17.0, footprint * 9.0);        // fine grain
    let mud = vec3<f32>(0.075, 0.058, 0.045);
    let peat = vec3<f32>(0.045, 0.038, 0.034);
    let clay = vec3<f32>(0.11, 0.085, 0.062);
    var c = mix(mud, clay, smoothstep(-0.15, 0.25, mottle));
    c = mix(c, peat, smoothstep(0.1, 0.4, -mottle) * 0.7);
    c *= 1.0 + 0.55 * grit;
    // Sparse pebbles, only where they are at least a few pixels big.
    let pebble = value_noise(p * 4.0 + 3.7);
    let pebble_vis = clamp(2.0 - footprint * 4.0 * 3.0, 0.0, 1.0);
    c = mix(c, vec3<f32>(0.15, 0.14, 0.13), smoothstep(0.9, 0.93, pebble) * pebble_vis);
    // Damp and dark just below the surface, slightly drier and lighter deeper down.
    c *= mix(0.75, 1.1, smoothstep(0.0, 3.0, depth));
    return c;
}

/// Snow coverage at a screen pixel, exactly as composite_fs computes it.
fn snow_coverage(pos: vec2<f32>) -> f32 {
    let hp = pos * view.snow_scale - 0.5;
    let base = vec2<i32>(floor(hp));
    let f = hp - floor(hp);
    var coverage = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        if is_snow(raw_depth(base + o)) {
            coverage += w;
        }
    }
    return coverage;
}

/// The scene pass runs after the snow passes: ground the composite will paint over with opaque
/// snow (alpha saturates at coverage 0.75) isn't worth shading.
fn under_snow(pos: vec2<f32>) -> bool {
    return snow_coverage(pos) >= 0.76;
}

@fragment
fn terrain_fs(in: SurfOut) -> @location(0) vec4<f32> {
    // Derivatives first: they need uniform control flow (Chrome/Tint enforces this).
    let footprint = length(fwidth(in.world));
    if under_snow(in.pos.xy) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let albedo = soil_albedo(in.world, 0.0, footprint);
    return vec4<f32>(shade_ground(albedo, normalize(in.normal), in.world), 1.0);
}

fn wall_vertex(vi: u32, n: ptr<function, vec3<f32>>) -> vec3<f32> {
    // 4 walls × N segments × 6 vertices. Wall order: z = 0, z = D, x = 0, x = W.
    let segs = u32(ceil(max(view.domain.x, view.domain.z) / view.terrain_step));
    let wall = vi / (segs * 6u);
    let k = (vi / 6u) % segs;
    let q = QUAD[vi % 6u];
    var along = view.domain.x;
    if wall >= 2u {
        along = view.domain.z;
    }
    let s = min((f32(k) + q.x) * view.terrain_step, along);
    var xz: vec2<f32>;
    switch wall {
        case 0u: { xz = vec2<f32>(s, 0.0); *n = vec3<f32>(0.0, 0.0, -1.0); }
        case 1u: { xz = vec2<f32>(s, view.domain.z); *n = vec3<f32>(0.0, 0.0, 1.0); }
        case 2u: { xz = vec2<f32>(0.0, s); *n = vec3<f32>(-1.0, 0.0, 0.0); }
        default: { xz = vec2<f32>(view.domain.x, s); *n = vec3<f32>(1.0, 0.0, 0.0); }
    }
    let top = t3_height(view.terrain, xz.x, xz.y);
    return vec3<f32>(xz.x, q.y * top, xz.y);
}

@vertex
fn wall_vs(@builtin(vertex_index) vi: u32) -> SurfOut {
    var n: vec3<f32>;
    let p = wall_vertex(vi, &n);
    var out: SurfOut;
    out.pos = to_clip(p);
    out.world = p;
    out.normal = n;
    return out;
}

@fragment
fn wall_fs(in: SurfOut) -> @location(0) vec4<f32> {
    // Derivatives first: they need uniform control flow (Chrome/Tint enforces this).
    let footprint = length(fwidth(in.world));
    if under_snow(in.pos.xy) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let depth = t3_height(view.terrain, in.world.x, in.world.z) - in.world.y;
    let albedo = soil_albedo(in.world, depth, footprint);
    return vec4<f32>(shade_ground(albedo, in.normal, in.world), 1.0);
}

// ---- shadow pass (depth only, from the sun) ---------------------------------------------

@vertex
fn shadow_terrain_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return to_light_clip(terrain_vertex(vi));
}

@vertex
fn shadow_wall_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var n: vec3<f32>;
    return to_light_clip(wall_vertex(vi, &n));
}

@vertex
fn shadow_particle_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4<f32> {
    // Instances index the shadow list (live, shadow-casting, not buried from the sun).
    let p = particles[visible[VISIBLE_HEADER + arrayLength(&particles) + ii]];
    let c = QUAD[vi] * 2.0 - 1.0;
    // Slightly smaller than the visible sprite so the surface doesn't self-shadow its bumps.
    let r = 0.35 * view.point_size;
    let lr = normalize(view.light_right_s);
    let lu = normalize(view.light_up_s);
    return to_light_clip(p.x + (lr * c.x + lu * c.y) * r);
}

// ---- particles → eye depth + albedo --------------------------------------------------

struct PtOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) albedo: vec3<f32>,
    @location(2) eye_depth: f32,
    @location(3) @interpolate(flat) radius: f32,
    /// 1 for snow at rest, fading to 0 for moving snow (see `composite_fs`).
    @location(4) @interpolate(flat) still: f32,
};

/// Per-particle size factor in [0.8, 1.2] (hash of the particle index): identical spheres on a
/// near-regular lattice read as a regular bump pattern under a low sun.
fn size_jitter(i: u32) -> f32 {
    var h = i * 0x9e3779b9u;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    return 0.8 + 0.4 * f32(h & 0xffffu) / 65535.0;
}

fn particle_albedo(p: Particle3) -> vec3<f32> {
    switch view.color_mode {
        case 1u: {
            let t = clamp(length(p.v) / 15.0, 0.0, 1.0);
            return mix(vec3<f32>(0.25, 0.45, 0.85), vec3<f32>(1.0, 0.55, 0.15), t);
        }
        case 2u: {
            let base = vec3<f32>(0.9, 0.92, 0.95);
            let compaction = clamp((materials[p.material].alpha0 - p.alpha) / 0.05, 0.0, 1.0);
            let c = mix(base, vec3<f32>(0.15, 0.35, 0.9), compaction);
            return mix(c, vec3<f32>(0.9, 0.12, 0.08), p.damage);
        }
        case 3u: {
            return material_color(materials[p.material]);
        }
        default: {
            // Natural: white snow, with the layer colours only on the box's cut faces, like a
            // cutaway section. The exposed bed after a release stays snow-coloured.
            let wall = min(min(p.x.x, view.domain.x - p.x.x), min(p.x.z, view.domain.z - p.x.z));
            let snow = vec3<f32>(0.96, 0.97, 0.99);
            // Particles stop 2–3 cells short of the walls (0.56–0.75 m at dx 0.25): colour that band.
            // Muted towards snow: the tone curve keeps saturation, and full-strength layer
            // colours read as neon next to white snow.
            let layer = mix(material_color(materials[p.material]), snow, 0.3);
            return mix(layer, snow, smoothstep(0.85, 1.05, wall));
        }
    }
}

@vertex
fn pt_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> PtOut {
    // Instances index the snow list (live particles not buried from the eye).
    let idx = visible[VISIBLE_HEADER + ii];
    let p = particles[idx];
    var out: PtOut;
    let c = QUAD[vi] * 2.0 - 1.0;
    let r = 0.5 * view.point_size * size_jitter(idx);
    out.radius = r;
    // The quad sits at the sphere's front so the hardware depth test needs no per-fragment
    // depth: writing frag_depth would disable hidden-surface removal on tile-based GPUs, and
    // every buried particle layer would be shaded.
    out.pos = to_clip(p.x + (view.right * c.x + view.up * c.y + view.eye) * r);
    out.local = c;
    out.albedo = particle_albedo(p);
    out.still = 1.0 - smoothstep(0.2, 1.5, length(p.v));
    out.eye_depth = dot(p.x - view.look_at, view.eye);
    return out;
}

struct PtFrag {
    @location(0) eye_depth: f32,
    @location(1) albedo: vec4<f32>,
};

@fragment
fn pt_fs(in: PtOut) -> PtFrag {
    let r2 = dot(in.local, in.local);
    if r2 > 1.0 {
        discard;
    }
    // Sphere imposter: the visible point is closer to the eye than the centre.
    let e = in.eye_depth + in.radius * sqrt(1.0 - r2);
    var out: PtFrag;
    out.eye_depth = e;
    // Alpha carries stillness (the albedo target is not blended).
    out.albedo = vec4<f32>(in.albedo, in.still);
    return out;
}

// ---- bilateral blur of the eye depth --------------------------------------------------

fn is_snow(d: f32) -> bool {
    return d > NO_SNOW * 0.5;
}

fn blur(coord: vec2<i32>, dir: vec2<i32>) -> f32 {
    let center = textureLoad(tex_blur_in, coord, 0).r;
    if !is_snow(center) {
        return NO_SNOW;
    }
    let size = vec2<i32>(textureDimensions(tex_blur_in));
    let radius_px = clamp(view.blur_world * view.px_per_m, 1.0, 32.0);
    // At most ~13 taps per direction; the tap spacing grows with the radius. Sparse, regular taps
    // alias against the particle bumps (grid and streak patterns), so the taps are offset by a
    // per-pixel, per-frame fraction of a step: the aliasing turns into noise that TAA averages.
    let step = max(1.0, radius_px / 6.0);
    let n = i32(radius_px / step);
    let sigma_px = radius_px * 0.5;
    let shift = hash31(vec3<f32>(vec2<f32>(coord), f32(view.frame & 15u) + f32(dir.y) * 17.0)) - 0.5;
    // Local depth slope along `dir`: a surface seen at an angle changes depth steadily across the
    // screen; comparing taps with that trend (not the centre's depth) lets the blur smooth such
    // surfaces while still stopping at real steps (crown, block edges).
    // Measured across the filter width (neighbouring texels mostly see the particle bumps); if a
    // step (crack, block edge) lies within that, over half and then a quarter of it.
    var slope = 0.0;
    for (var level = 0; level < 3; level++) {
        let reach = max(1, i32(radius_px) >> u32(level));
        let dp = textureLoad(tex_blur_in, clamp(coord + dir * reach, vec2<i32>(0), size - 1), 0).r;
        let dm = textureLoad(tex_blur_in, clamp(coord - dir * reach, vec2<i32>(0), size - 1), 0).r;
        if is_snow(dp) && is_snow(dm) && abs(dp - dm) < 4.0 * view.depth_sigma * f32(reach) / radius_px {
            slope = (dp - dm) / (2.0 * f32(reach));
            break;
        }
    }
    var sum = 0.0;
    var wsum = 0.0;
    for (var k = -n; k <= n; k++) {
        let off = (f32(k) + select(shift, 0.0, k == 0)) * step;
        let c = clamp(coord + dir * i32(round(off)), vec2<i32>(0), size - 1);
        let d = textureLoad(tex_blur_in, c, 0).r;
        if !is_snow(d) {
            continue;
        }
        let x = off / sigma_px;
        let dz = (d - (center + slope * round(off))) / view.depth_sigma;
        let w = exp(-0.5 * (x * x + dz * dz));
        // Smooth relative to the slope trend so the result stays on the tilted surface.
        sum += w * (d - slope * round(off));
        wsum += w;
    }
    return sum / max(wsum, 1e-6);
}

@fragment
fn blur_h_fs(in: FsOut) -> @location(0) f32 {
    return blur(vec2<i32>(in.pos.xy), vec2<i32>(1, 0));
}

@fragment
fn blur_v_fs(in: FsOut) -> @location(0) f32 {
    return blur(vec2<i32>(in.pos.xy), vec2<i32>(0, 1));
}

// ---- composite: shaded snow surface -----------------------------------------------------

/// World position of the snow surface at snow-texture position `hp` (texel centres at integers).
fn surface_point_f(hp: vec2<f32>, e: f32) -> vec3<f32> {
    let ndc = vec2<f32>((hp.x + 0.5) / view.res_x * 2.0 - 1.0, 1.0 - (hp.y + 0.5) / view.res_y * 2.0);
    return view.look_at + view.right * (ndc.x * view.half_w) + view.up * (ndc.y * view.half_h) + view.eye * e;
}

fn smooth_depth(coord: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(tex_depth_smooth));
    return textureLoad(tex_depth_smooth, clamp(coord, vec2<i32>(0), size - 1), 0).r;
}

fn raw_depth(coord: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(tex_depth_raw));
    return textureLoad(tex_depth_raw, clamp(coord, vec2<i32>(0), size - 1), 0).r;
}

/// Bilinear smoothed depth at a continuous snow-texture position, renormalised over the texels
/// that contain snow. Returns (depth, covered weight).
fn depth_bilinear(hp: vec2<f32>) -> vec2<f32> {
    let base = vec2<i32>(floor(hp));
    let f = hp - floor(hp);
    var sum = 0.0;
    var wsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let d = smooth_depth(base + o);
        if is_snow(d) {
            sum += w * d;
            wsum += w;
        }
    }
    if wsum <= 0.0 {
        return vec2<f32>(NO_SNOW, 0.0);
    }
    return vec2<f32>(sum / wsum, wsum);
}

/// Surface normal from interpolated depths one texel away; on each axis the side with the smaller
/// depth jump is used so silhouettes don't smear.
fn surface_normal_f(hp: vec2<f32>, e: f32) -> vec3<f32> {
    let p = surface_point_f(hp, e);
    let ex1 = depth_bilinear(hp + vec2<f32>(1.0, 0.0)).x;
    let ex0 = depth_bilinear(hp - vec2<f32>(1.0, 0.0)).x;
    let ey1 = depth_bilinear(hp + vec2<f32>(0.0, 1.0)).x;
    let ey0 = depth_bilinear(hp - vec2<f32>(0.0, 1.0)).x;
    let jx1 = select(1e9, abs(ex1 - e), is_snow(ex1));
    let jx0 = select(1e9, abs(ex0 - e), is_snow(ex0));
    let jy1 = select(1e9, abs(ey1 - e), is_snow(ey1));
    let jy0 = select(1e9, abs(ey0 - e), is_snow(ey0));
    var dx = view.right;
    if jx1 < jx0 && jx1 < 1e8 {
        dx = surface_point_f(hp + vec2<f32>(1.0, 0.0), ex1) - p;
    } else if jx0 < 1e8 {
        dx = p - surface_point_f(hp - vec2<f32>(1.0, 0.0), ex0);
    }
    // Screen y grows downwards: build dy pointing "up" so (dx, dy, eye) is right-handed.
    var dy = view.up;
    if jy1 < jy0 && jy1 < 1e8 {
        dy = p - surface_point_f(hp + vec2<f32>(0.0, 1.0), ey1);
    } else if jy0 < 1e8 {
        dy = surface_point_f(hp - vec2<f32>(0.0, 1.0), ey0) - p;
    }
    var n = normalize(cross(dx, dy));
    if dot(n, view.eye) < 0.0 {
        n = -n;
    }
    return n;
}

fn hash3(p: vec3<f32>) -> f32 {
    let q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    let r = q + dot(q, q.yxz + 33.33);
    return fract((r.x + r.y) * r.z);
}

const AO_DIRS = array<vec2<f32>, 12>(
    vec2<f32>(1.0, 0.0), vec2<f32>(0.866, 0.5), vec2<f32>(0.5, 0.866), vec2<f32>(0.0, 1.0),
    vec2<f32>(-0.5, 0.866), vec2<f32>(-0.866, 0.5), vec2<f32>(-1.0, 0.0), vec2<f32>(-0.866, -0.5),
    vec2<f32>(-0.5, -0.866), vec2<f32>(0.0, -1.0), vec2<f32>(0.5, -0.866), vec2<f32>(0.866, -0.5),
);

/// Screen-space ambient occlusion from the smoothed snow depth: neighbours that stick out towards
/// the eye (e.g. a crown wall or block above a crack) occlude. 1 = open, 0 = fully occluded.
fn snow_ao(coord: vec2<i32>, e: f32) -> f32 {
    let radius_world = 0.7;
    let radius_px = clamp(radius_world * view.px_per_m, 3.0, 48.0);
    // Rotate the sample ring per pixel and per frame: banding becomes noise that TAA averages.
    let jitter = hash31(vec3<f32>(f32(coord.x), f32(coord.y), 1.0 + f32(view.frame & 15u))) * 0.5 + 0.5;
    var occ = 0.0;
    for (var i = 0; i < 12; i++) {
        let r = radius_px * (0.35 + 0.65 * fract(jitter + f32(i) * 0.37));
        let c = coord + vec2<i32>(AO_DIRS[i] * r);
        let ei = smooth_depth(c);
        if !is_snow(ei) {
            continue;
        }
        let dz = ei - e;
        // Occluders closer to the eye, ignoring far-away ones (range check).
        occ += smoothstep(0.03, 0.25, dz) * (1.0 - smoothstep(0.8, 1.6, dz));
    }
    return 1.0 - 0.85 * occ / 12.0;
}

@fragment
fn composite_fs(in: FsOut) -> @location(0) vec4<f32> {
    // The snow textures are lower resolution than the screen: sample them continuously.
    let hp = in.pos.xy * view.snow_scale - 0.5;
    // Coverage from the raw (unsmoothed) mask, bilinear: soft, non-blocky silhouettes.
    let base = vec2<i32>(floor(hp));
    let f = hp - floor(hp);
    var coverage = 0.0;
    var nearest = base;
    var best = -1.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1);
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        if is_snow(raw_depth(base + o)) {
            coverage += w;
            if w > best {
                best = w;
                nearest = base + o;
            }
        }
    }
    if coverage < 0.02 {
        discard;
    }
    let de = depth_bilinear(hp);
    let e = select(smooth_depth(nearest), de.x, de.y > 0.0);
    let p = surface_point_f(hp, e);
    // Fine grain: a little world-space noise on the normal and the albedo. It is fixed in space,
    // so moving snow would swim through it and shimmer: only snow at rest gets it.
    let albedo_still = textureLoad(tex_albedo, nearest, 0);
    let still = albedo_still.a;
    let grain = vec3<f32>(value_noise(p * 14.0), value_noise(p * 14.0 + 11.0), value_noise(p * 14.0 + 23.0)) - 0.5;
    let n = normalize(surface_normal_f(hp, e) + grain * (0.12 * still));
    let albedo = albedo_still.rgb * (1.0 - 0.04 * still * value_noise(p * 6.0));
    let ao = snow_ao(nearest, e);

    let vis = sun_visibility(p, n);
    let ndl = dot(n, view.light);
    // Wrap lighting approximates light scattering just under the surface. Blue light diffuses
    // further than red, so it wraps further round into the terminator: soft, blue-edged shading.
    let wrap = vec3<f32>(0.35, 0.45, 0.6);
    let diffuse = max((vec3<f32>(ndl) + wrap) / (1.0 + wrap), vec3<f32>(0.0)) * vis;
    // Sunlight shining through thin snow (block edges, crack lips, chunks): it comes out of the
    // shadowed side blue-tinted, fading with the thickness crossed.
    let through = view.sun * 0.7 * exp(-sun_thickness(p) / SNOW_MFP) * (1.0 - vis);
    // Shadowed snow is lit by the blue sky and glows slightly blue from scattering.
    let sky = SNOW_SKY * (0.55 + 0.45 * n.y);
    // Snow reflects ~90% of light, so shadows are also filled by sunlight bounced off the lit
    // snow around them: bright, blue shadows rather than grey ones.
    let bounce = view.sun * 0.12 * (0.6 + 0.4 * (1.0 - n.y));
    let scatter = vec3<f32>(0.70, 0.82, 1.0) * 0.18 * (1.0 - vis * max(ndl, 0.0));
    // Soft, sky-dominated light; AO darkens the sky term fully and the sun a little, which is
    // what gives cracks, block gaps and the crown their depth.
    var c = albedo * (view.sun * 1.6 * diffuse * mix(0.6, 1.0, ao) + (sky * 0.9 + bounce + scatter) * ao + through);

    // Broad soft highlight + sparse sparkle glints (ice crystals catching the sun).
    let h = normalize(view.light + view.eye);
    let ndh = max(dot(n, h), 0.0);
    c += view.sun * 0.25 * pow(ndh, 40.0) * vis;
    // Glints sit in world-space cells, so on moving snow they would flicker on and off.
    if hash3(floor(p * 30.0)) > 0.997 && ndh > 0.9 && vis > 0.5 {
        c += view.sun * 2.5 * smoothstep(0.9, 1.0, ndh) * still * still;
    }
    return vec4<f32>(tonemap(c), smoothstep(0.0, 0.75, coverage));
}

// ---- spray volume -------------------------------------------------------------------------

/// Spray density (particles per cell) at a world position, trilinear between cell centres.
fn spray_density(x: vec3<f32>) -> f32 {
    let g = x / bitcast<f32>(occupancy[3]) - 0.5;
    let b = vec3<i32>(floor(g));
    let f = g - floor(g);
    var d = 0.0;
    for (var k = 0; k < 8; k++) {
        let o = vec3<i32>(k & 1, (k >> 1) & 1, k >> 2);
        let w = select(1.0 - f, f, vec3<bool>(o == vec3<i32>(1)));
        let i = spray_index(b + o);
        if i >= 0 {
            d += w.x * w.y * w.z * f32(spray[i]);
        }
    }
    return d / SPRAY_FP;
}

/// Ray-march the spray grid in front of the snow surface and terrain: soft, translucent wisps
/// of flying snow, lit by the sun (with the shadow map) and the sky. Premultiplied output.
@fragment
fn volume_fs(in: FsOut) -> @location(0) vec4<f32> {
    if spray_bounds[0] == 0u {
        return vec4<f32>(0.0);
    }
    let dx = bitcast<f32>(occupancy[3]);
    let lo = vec3<f32>(f32(spray_bounds[1]), f32(spray_bounds[2]), f32(spray_bounds[3])) * dx;
    let hi = (vec3<f32>(f32(spray_bounds[4]), f32(spray_bounds[5]), f32(spray_bounds[6])) + 1.0) * dx;
    // Orthographic ray through this pixel: points o + eye·e, e = eye depth (larger = nearer).
    // Rendered at the snow-texture resolution (spray is soft); TAA blends it in at full size.
    let hp = in.pos.xy;
    let ndc = vec2<f32>(hp.x / view.res_x * 2.0 - 1.0, 1.0 - hp.y / view.res_y * 2.0);
    let o = view.look_at + view.right * (ndc.x * view.half_w) + view.up * (ndc.y * view.half_h);
    let inv = 1.0 / select(view.eye, vec3<f32>(1e-6), abs(view.eye) < vec3<f32>(1e-6));
    let t0 = (lo - o) * inv;
    let t1 = (hi - o) * inv;
    let e_far = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let e_near = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if e_near <= e_far {
        return vec4<f32>(0.0);
    }
    // Stop at the snow surface in front of the spray.
    var e_end = e_far;
    let es = smooth_depth(vec2<i32>(hp));
    if is_snow(es) {
        e_end = max(e_end, es);
    }
    if e_near <= e_end {
        return vec4<f32>(0.0);
    }
    // One cell per step (jittered per pixel and frame; TAA smooths the banding).
    let step = dx;
    let n = min(i32(ceil((e_near - e_end) / step)), 64);
    let jitter = hash31(vec3<f32>(in.pos.xy, f32(view.frame & 15u)));
    var trans = 1.0;
    var light = vec3<f32>(0.0);
    var e = e_near - jitter * step;
    for (var i = 0; i < n; i++) {
        if e < e_end {
            break;
        }
        let x = o + view.eye * e;
        // Empty-space skipping: most of the box is air without spray; cross empty 4³ blocks in
        // 3-cell strides.
        let blk = spray_block(vec3<i32>(floor(x / dx)));
        if blk < 0 || spray[blk] == 0u {
            e -= 3.0 * step;
            continue;
        }
        e -= step;
        if x.y < t3_height(view.terrain, x.x, x.z) {
            break;
        }
        let d = spray_density(x);
        if d < 1e-3 {
            continue;
        }
        let a = 1.0 - exp(-d * SPRAY_EXT * step);
        let lit = view.sun * 1.1 * sun_visibility_1(x) + SNOW_SKY * 0.9;
        light += trans * a * 0.95 * lit;
        trans *= 1.0 - a;
        if trans < 0.02 {
            break;
        }
    }
    let alpha = 1.0 - trans;
    if alpha < 1e-3 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(tonemap(light / alpha) * alpha, alpha);
}

// ---- temporal anti-aliasing ----------------------------------------------------------------

@group(3) @binding(0) var taa_current: texture_2d<f32>;
@group(3) @binding(1) var taa_history: texture_2d<f32>;
@group(3) @binding(2) var taa_depth: texture_depth_2d;
@group(3) @binding(3) var taa_eye: texture_2d<f32>;
@group(3) @binding(4) var taa_sampler: sampler;
@group(3) @binding(5) var taa_spray: texture_2d<f32>; // spray volume, premultiplied, snow resolution

struct TaaOut {
    @location(0) screen: vec4<f32>,
    @location(1) history: vec4<f32>,
};

/// Blend this frame into the accumulated history. The history is reprojected through the pixel's
/// depth (snow surface, else terrain) and last frame's camera, then clamped to the colour range of
/// this frame's 3×3 neighbourhood, so moving snow and disocclusions don't leave ghosts.
@fragment
fn taa_fs(in: FsOut) -> TaaOut {
    let size = vec2<i32>(textureDimensions(taa_current));
    let px = vec2<i32>(in.pos.xy);
    // This frame: scene + snow surface, with the (lower-resolution) spray volume over it.
    let spray_c = textureSampleLevel(taa_spray, taa_sampler, in.pos.xy / vec2<f32>(textureDimensions(taa_current)), 0.0);
    let cur = textureLoad(taa_current, px, 0).rgb * (1.0 - spray_c.a) + spray_c.rgb;
    var out: TaaOut;
    out.screen = vec4<f32>(cur, 1.0);
    out.history = out.screen;
    if view.taa_alpha >= 1.0 {
        return out;
    }
    var lo = cur;
    var hi = cur;
    for (var k = 0; k < 9; k++) {
        let q = clamp(px + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), size - 1);
        let sq = textureSampleLevel(taa_spray, taa_sampler, (vec2<f32>(q) + 0.5) / vec2<f32>(size), 0.0);
        let c = textureLoad(taa_current, q, 0).rgb * (1.0 - sq.a) + sq.rgb;
        lo = min(lo, c);
        hi = max(hi, c);
    }
    // World position of this pixel (eye depth along view.eye; orthographic camera).
    let snow_size = vec2<i32>(textureDimensions(taa_eye));
    let es = textureLoad(taa_eye, clamp(vec2<i32>(in.pos.xy * view.snow_scale), vec2<i32>(0), snow_size - 1), 0).r;
    let z = textureLoad(taa_depth, px, 0);
    var uv = in.pos.xy / vec2<f32>(size);
    if is_snow(es) || z < 1.0 {
        let e = select((0.5 - z) * 4.0 * view.radius, es, is_snow(es));
        let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let p = view.look_at + view.right * (ndc.x * view.half_w) + view.up * (ndc.y * view.half_h) + view.eye * e;
        let d = p - view.prev_look_at;
        uv = vec2<f32>(dot(d, view.prev_right_s) * 0.5 + 0.5, 0.5 - dot(d, view.prev_up_s) * 0.5);
    }
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return out;
    }
    let hist = clamp(textureSampleLevel(taa_history, taa_sampler, uv, 0.0).rgb, lo, hi);
    let c = mix(hist, cur, view.taa_alpha);
    out.screen = vec4<f32>(c, 1.0);
    out.history = out.screen;
    return out;
}
