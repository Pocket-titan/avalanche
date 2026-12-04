// Phase 0 placeholder scene: a 2D side-view slope cross-section with a layered
// snowpack (base / weak layer / slab). Drawn as a single full-screen triangle.
// Phase 1 replaces the snowpack with MPM particles; the sky + terrain stay.

struct Scene {
    resolution: vec2<f32>,
    time: f32,
    slope_deg: f32,
    // Snowpack thicknesses in world metres (exaggerated for visibility).
    base_m: f32,
    weak_m: f32,
    slab_m: f32,
    view_width_m: f32,
};

@group(0) @binding(0) var<uniform> scene: Scene;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    // Full-screen triangle.
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: VsOut;
    out.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(p.x, 1.0 - p.y);
    return out;
}

// Ground height (metres) at horizontal position x (metres from left edge).
fn ground(x: f32) -> f32 {
    let s = tan(radians(scene.slope_deg));
    let w = scene.view_width_m;
    // Slope from the top-left, flattening into a runout zone on the right.
    let runout_start = 0.62 * w;
    let top = s * runout_start;
    let soft = 0.08 * w;
    // Smooth max between the slope line and a flat runout.
    let slope_y = top - s * x;
    let k = soft * s;
    let h = clamp(0.5 + 0.5 * (slope_y) / k, 0.0, 1.0);
    return mix(0.0, slope_y, h) + k * h * (1.0 - h) * 0.5 + 0.03 * w;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let aspect = scene.resolution.x / scene.resolution.y;
    let w = scene.view_width_m;
    let x = in.uv.x * w;
    let y = (1.0 - in.uv.y) * (w / aspect);

    // Sky: deep blue zenith to pale horizon.
    let t = clamp(in.uv.y, 0.0, 1.0);
    var col = mix(vec3<f32>(0.18, 0.36, 0.68), vec3<f32>(0.78, 0.86, 0.95), t);

    let g = ground(x);
    let d = y - g; // height above ground
    // Slope-normal depth is what matters physically; the band thicknesses are
    // vertical here for simplicity in the placeholder.
    let base_top = scene.base_m;
    let weak_top = base_top + scene.weak_m;
    let slab_top = weak_top + scene.slab_m;

    // Only put snow on the slope part (fade out in the runout).
    let on_slope = smoothstep(0.66 * w, 0.55 * w, x);

    if d < 0.0 {
        // Rock / soil with subtle strata.
        let strata = 0.5 + 0.5 * sin(y * 0.9 + x * 0.05);
        col = mix(vec3<f32>(0.20, 0.18, 0.17), vec3<f32>(0.27, 0.24, 0.22), strata);
    } else if d < slab_top * on_slope {
        let rel = d / max(on_slope, 1e-3);
        if rel < base_top {
            col = vec3<f32>(0.80, 0.84, 0.90); // dense old base
        } else if rel < weak_top {
            col = vec3<f32>(0.62, 0.55, 0.72); // weak layer (highlighted)
        } else {
            col = vec3<f32>(0.95, 0.97, 1.00); // cohesive slab
        }
        // Soft shading towards the surface.
        col *= 0.92 + 0.08 * (d / max(slab_top, 1e-3));
    }

    return vec4<f32>(col, 1.0);
}
