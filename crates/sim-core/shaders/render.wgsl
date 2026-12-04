// Background (sky + terrain) and particle sprites, sharing one view uniform.

struct View {
    origin: vec2<f32>,      // world position of the bottom-left screen corner
    extent: vec2<f32>,      // world size of the screen
    resolution: vec2<f32>,
    point_size: f32,        // particle sprite diameter (m)
    color_mode: u32,        // 0 = snow, 1 = speed
    terrain: Terrain,
    domain: vec2<f32>,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;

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
    if d < 0.0 {
        let strata = 0.5 + 0.5 * sin(world.y * 2.2 + world.x * 0.15);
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
    @location(1) speed: f32,
    @location(2) shade: f32,
};

@vertex
fn pt_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> PtOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let p = particles[ii];
    let c = corners[vi];
    var out: PtOut;
    out.pos = world_to_clip(p.x + c * (0.5 * view.point_size));
    out.local = c;
    out.speed = length(p.v);
    // Subtle depth-into-slab shading using distance to terrain.
    out.shade = clamp(terrain_sdf(view.terrain, p.x), 0.0, 1.5) / 1.5;
    return out;
}

@fragment
fn pt_fs(in: PtOut) -> @location(0) vec4<f32> {
    if dot(in.local, in.local) > 1.0 {
        discard;
    }
    var col = mix(vec3<f32>(0.80, 0.85, 0.93), vec3<f32>(0.97, 0.98, 1.0), in.shade);
    if view.color_mode == 1u {
        let t = clamp(in.speed / 15.0, 0.0, 1.0);
        col = mix(vec3<f32>(0.25, 0.45, 0.85), vec3<f32>(1.0, 0.55, 0.15), t);
    }
    return vec4<f32>(col, 1.0);
}
