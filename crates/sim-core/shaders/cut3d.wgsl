// 3D saw: remove particles whose ground projection lies within `radius` of a segment
// (a, b given on the ground surface) and whose depth below the snow surface is ≤ `depth`.

struct Segment3 {
    a: vec3<f32>,
    radius: f32,
    b: vec3<f32>,
    depth: f32,
    material_mask: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct CutParams3 {
    num_particles: u32,
    num_segments: u32,
    snow_thickness: f32,
    _pad: u32,
    terrain: Terrain3,
};

@group(0) @binding(0) var<uniform> C: CutParams3;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle3>;
@group(0) @binding(2) var<storage, read> segments: array<Segment3>;

fn dist_to_segment(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    return length(p - (a + t * ab));
}

@compute @workgroup_size(64)
fn cut(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= C.num_particles {
        return;
    }
    let mat = particles[i].material;
    if mat == DEAD {
        return;
    }
    let x = particles[i].x;
    let d = t3_sdf(C.terrain, x);
    let ground = x - d * t3_normal(C.terrain, x.x, x.z);
    let depth_below_surface = C.snow_thickness - d;
    for (var s = 0u; s < C.num_segments; s++) {
        let seg = segments[s];
        if (seg.material_mask & (1u << mat)) != 0u && depth_below_surface <= seg.depth
            && dist_to_segment(ground, seg.a, seg.b) <= seg.radius {
            particles[i].material = DEAD;
            return;
        }
    }
}
