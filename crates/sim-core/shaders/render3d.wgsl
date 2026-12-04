// 3D diorama view: sky, terrain heightfield, soil walls on the box sides, snow particles.
// Orthographic camera given by its (pre-scaled) basis vectors: no matrices needed.

struct View3 {
    look_at: vec3<f32>,
    point_size: f32,         // particle sprite diameter (m)
    right_s: vec3<f32>,      // camera right / half-width   (world → NDC x)
    color_mode: u32,         // 0 layers, 1 speed, 2 damage
    up_s: vec3<f32>,         // camera up / half-height     (world → NDC y)
    terrain_step: f32,       // terrain mesh cell size (m)
    depth_s: vec3<f32>,      // eye direction / (2·radius)  (world → depth)
    _pad0: f32,
    right: vec3<f32>,        // unit vectors
    _pad1: f32,
    up: vec3<f32>,
    _pad2: f32,
    eye: vec3<f32>,          // unit vector from target towards the eye
    _pad3: f32,
    light: vec3<f32>,        // unit vector towards the sun
    _pad4: f32,
    terrain: Terrain3,
    domain: vec3<f32>,
    _pad5: f32,
};

@group(0) @binding(0) var<uniform> view: View3;
@group(0) @binding(1) var<storage, read> particles: array<Particle3>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;

fn to_clip(p: vec3<f32>) -> vec4<f32> {
    let d = p - view.look_at;
    return vec4<f32>(dot(d, view.right_s), dot(d, view.up_s), 0.5 - dot(d, view.depth_s), 1.0);
}

fn shade(albedo: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let sun = max(dot(n, view.light), 0.0);
    let sky = 0.5 + 0.5 * n.y; // hemispheric ambient
    return albedo * (0.75 * sun + vec3<f32>(0.28, 0.32, 0.40) * sky);
}

// ---- sky ----------------------------------------------------------------------

struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) i: u32) -> SkyOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: SkyOut;
    out.pos = vec4<f32>(p * 2.0 - 1.0, 1.0, 1.0); // far plane
    out.uv = p;
    return out;
}

@fragment
fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {
    let c = mix(vec3<f32>(0.80, 0.86, 0.93), vec3<f32>(0.22, 0.40, 0.70), clamp(in.uv.y, 0.0, 1.0));
    return vec4<f32>(c, 1.0);
}

// ---- terrain surface (procedural grid, no vertex buffer) ----------------------

struct SurfOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

const QUAD = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
);

@vertex
fn terrain_vs(@builtin(vertex_index) vi: u32) -> SurfOut {
    let nx = u32(ceil(view.domain.x / view.terrain_step));
    let cell = vi / 6u;
    let q = QUAD[vi % 6u];
    let xz = min((vec2<f32>(f32(cell % nx), f32(cell / nx)) + q) * view.terrain_step, view.domain.xz);
    let p = vec3<f32>(xz.x, t3_height(view.terrain, xz.x, xz.y), xz.y);
    let n = t3_normal(view.terrain, xz.x, xz.y);
    var out: SurfOut;
    out.pos = to_clip(p);
    out.color = shade(vec3<f32>(0.32, 0.29, 0.26), n);
    return out;
}

// ---- box walls: soil cross-section from the floor (y = 0) up to the terrain ----

struct WallOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn wall_vs(@builtin(vertex_index) vi: u32) -> WallOut {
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
    var n: vec3<f32>;
    switch wall {
        case 0u: { xz = vec2<f32>(s, 0.0); n = vec3<f32>(0.0, 0.0, -1.0); }
        case 1u: { xz = vec2<f32>(s, view.domain.z); n = vec3<f32>(0.0, 0.0, 1.0); }
        case 2u: { xz = vec2<f32>(0.0, s); n = vec3<f32>(-1.0, 0.0, 0.0); }
        default: { xz = vec2<f32>(view.domain.x, s); n = vec3<f32>(1.0, 0.0, 0.0); }
    }
    let top = t3_height(view.terrain, xz.x, xz.y);
    let p = vec3<f32>(xz.x, q.y * top, xz.y);
    var out: WallOut;
    out.pos = to_clip(p);
    out.world = p;
    out.normal = n;
    return out;
}

@fragment
fn wall_fs(in: WallOut) -> @location(0) vec4<f32> {
    // Soil strata, faded out as the stripes approach pixel size (prevents moiré).
    let phase = in.world.y * 2.2 + 0.4 * sin(in.world.x * 0.7 + in.world.z * 0.9);
    let aa = clamp(1.0 - fwidth(phase) / 1.5, 0.0, 1.0);
    let strata = 0.5 + 0.5 * aa * sin(phase);
    let base = mix(vec3<f32>(0.27, 0.22, 0.18), vec3<f32>(0.38, 0.32, 0.26), strata);
    return vec4<f32>(shade(base, in.normal), 1.0);
}

@fragment
fn color_fs(in: SurfOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}

// ---- snow particles: camera-facing sphere imposters ---------------------------

struct PtOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) albedo: vec3<f32>,
};

const LAYER_COLORS = array<vec3<f32>, 3>(
    vec3<f32>(0.72, 0.78, 0.88),  // base
    vec3<f32>(0.80, 0.46, 0.74),  // weak layer
    vec3<f32>(0.97, 0.98, 1.00),  // slab
);

fn particle_albedo(p: Particle3) -> vec3<f32> {
    switch view.color_mode {
        case 1u: {
            let t = clamp(length(p.v) / 15.0, 0.0, 1.0);
            return mix(vec3<f32>(0.25, 0.45, 0.85), vec3<f32>(1.0, 0.55, 0.15), t);
        }
        case 2u: {
            let base = vec3<f32>(0.88, 0.9, 0.93);
            let compaction = clamp((materials[p.material].alpha0 - p.alpha) / 0.05, 0.0, 1.0);
            let c = mix(base, vec3<f32>(0.15, 0.35, 0.9), compaction);
            return mix(c, vec3<f32>(0.9, 0.12, 0.08), p.damage);
        }
        default: {
            return LAYER_COLORS[min(p.material, 2u)];
        }
    }
}

@vertex
fn pt_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> PtOut {
    let p = particles[ii];
    var out: PtOut;
    if p.material == DEAD {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let c = QUAD[vi] * 2.0 - 1.0;
    let r = 0.5 * view.point_size;
    out.pos = to_clip(p.x + (view.right * c.x + view.up * c.y) * r);
    out.local = c;
    out.albedo = particle_albedo(p);
    return out;
}

@fragment
fn pt_fs(in: PtOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local, in.local);
    if r2 > 1.0 {
        discard;
    }
    // Sphere normal in camera space → world.
    let n = view.right * in.local.x + view.up * in.local.y + view.eye * sqrt(1.0 - r2);
    return vec4<f32>(shade(in.albedo, n) * 1.15, 1.0);
}
