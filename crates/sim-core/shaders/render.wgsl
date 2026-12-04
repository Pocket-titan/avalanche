// Background (sky + terrain) and particle sprites, sharing one view uniform.

struct View {
    origin: vec2<f32>,      // world position of the bottom-left screen corner
    extent: vec2<f32>,      // world size of the screen
    resolution: vec2<f32>,
    point_size: f32,        // particle sprite diameter (m)
    color_mode: u32,        // 0 = layers, 1 = speed, 2 = softening
    terrain: Terrain,
    domain: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;

fn world_to_clip(p: vec2<f32>) -> vec4<f32> {
    return vec4<f32>((p - view.origin) / view.extent * 2.0 - 1.0, 0.0, 1.0);
}

// ---- background -----------------------------------------------------------

struct BgOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn bg_vs(@builtin(vertex_index) i: u32) -> BgOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: BgOut;
    out.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = p; // (0,0) bottom-left
    return out;
}

@fragment
fn bg_fs(in: BgOut) -> @location(0) vec4<f32> {
    let world = view.origin + in.uv * view.extent;
    let px = view.extent.x / view.resolution.x; // metres per pixel

    var col = mix(vec3<f32>(0.78, 0.86, 0.95), vec3<f32>(0.18, 0.36, 0.68), clamp(in.uv.y, 0.0, 1.0));

    let d = terrain_sdf(view.terrain, world);
    // Derivatives must be taken in uniform control flow (outside the branch).
    let phase = world.y * 2.2 + world.x * 0.15;
    let strata_aa = clamp(1.0 - fwidth(phase) / 1.5, 0.0, 1.0);
    if d < 0.0 {
        let strata = 0.5 + 0.5 * strata_aa * sin(phase);
        col = mix(vec3<f32>(0.20, 0.18, 0.17), vec3<f32>(0.27, 0.24, 0.22), strata);
        // Darker rim along the surface.
        col *= mix(0.7, 1.0, smoothstep(0.0, 0.4, -d));
    }

    // Faint domain outline.
    let e = min(min(world.x, view.domain.x - world.x), min(world.y, view.domain.y - world.y));
    if abs(e) < px {
        col = mix(col, vec3<f32>(1.0), 0.25);
    } else if e < 0.0 {
        col *= 0.8;
    }
    return vec4<f32>(col, 1.0);
}

// ---- particles ------------------------------------------------------------

struct PtOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec3<f32>,
};

const LAYER_COLORS = array<vec3<f32>, 3>(
    vec3<f32>(0.70, 0.76, 0.86),  // base: dense, blue-grey
    vec3<f32>(0.78, 0.45, 0.72),  // weak layer: highlighted
    vec3<f32>(0.96, 0.97, 1.00),  // slab
);

fn particle_color(p: Particle) -> vec3<f32> {
    switch view.color_mode {
        case 1u: {
            let t = clamp(length(p.v) / 15.0, 0.0, 1.0);
            return mix(vec3<f32>(0.25, 0.45, 0.85), vec3<f32>(1.0, 0.55, 0.15), t);
        }
        case 2u: {
            // Red = damaged (fractured → granular), blue = compacted (hardened).
            let base = vec3<f32>(0.85, 0.87, 0.9);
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
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let p = particles[ii];
    var out: PtOut;
    if p.material == DEAD {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); // outside the clip volume
        return out;
    }
    let c = corners[vi];
    out.pos = world_to_clip(p.x + c * (0.5 * view.point_size));
    out.local = c;
    out.color = particle_color(p);
    return out;
}

@fragment
fn pt_fs(in: PtOut) -> @location(0) vec4<f32> {
    if dot(in.local, in.local) > 1.0 {
        discard;
    }
    return vec4<f32>(in.color, 1.0);
}
