// Triggers that act on particles directly (3D):
//   mode 0 (explosive): remove particles inside `crater`, radial velocity kick out to `radius`.
//   mode 1 (skier load): velocity change `dir * strength` for particles within `radius`
//                        (applied every frame while the skier moves; = load × frame time).

struct ImpulseParams {
    center: vec3<f32>,
    radius: f32,
    dir: vec3<f32>,
    crater: f32,
    num_particles: u32,
    mode: u32,
    strength: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> I: ImpulseParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle3>;

@compute @workgroup_size(64)
fn impulse(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= I.num_particles || particles[i].material == DEAD {
        return;
    }
    let d = particles[i].x - I.center;
    let r = length(d);
    if r >= I.radius {
        return;
    }
    if I.mode == 0u {
        if r < I.crater {
            particles[i].material = DEAD;
            return;
        }
        let falloff = 1.0 - r / I.radius;
        particles[i].v += normalize(d) * I.strength * falloff * falloff;
    } else {
        // Smooth footprint so the load doesn't punch a sharp-edged hole.
        let w = 1.0 - smoothstep(0.5 * I.radius, I.radius, r);
        particles[i].v += I.dir * I.strength * w;
    }
}
