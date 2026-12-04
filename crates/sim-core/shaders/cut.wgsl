// Saw cut: remove particles within `radius` of a set of line segments.
// Particles whose material bit is not in `material_mask` are spared
// (e.g. "weak layer only", like a Propagation Saw Test).

struct Segment {
    a: vec2<f32>,
    b: vec2<f32>,
    radius: f32,
    material_mask: u32,
    _pad: vec2<f32>,
};

struct CutParams {
    num_particles: u32,
    num_segments: u32,
    _pad: vec2<u32>,
};

@group(0) @binding(0) var<uniform> C: CutParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> segments: array<Segment>;

fn dist_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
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
    for (var s = 0u; s < C.num_segments; s++) {
        let seg = segments[s];
        if (seg.material_mask & (1u << mat)) != 0u && dist_to_segment(x, seg.a, seg.b) <= seg.radius {
            particles[i].material = DEAD;
            return;
        }
    }
}
