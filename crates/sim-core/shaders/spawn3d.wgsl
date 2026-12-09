// Snowball: revive one reserved slot of particles (Scene3::spawn_start) as a ball of snow. Each
// thread owns one particle of the slot. The ball takes as many particles as fill it at the given
// spacing, placed with a low-discrepancy sequence (stratified in radius, R2 sequence in
// direction) so none of the slot is wasted on a bounding cube; they become fresh, unstrained
// snow moving with the ball's velocity and spin. The rest of the slot is parked as DEAD
// (clearing an earlier ball that used the slot).

struct SpawnParams {
    center: vec3<f32>,
    start: u32,         // first particle of the slot
    omega: vec3<f32>,   // spin (rad/s)
    count: u32,         // particles in the slot
    velocity: vec3<f32>,
    material: u32,
    spacing: f32,       // particle lattice spacing (m)
    radius: f32,        // ball radius (m)
    seed: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> S: SpawnParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle3>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;

fn hash_u(x: u32) -> f32 {
    var h = x * 0x8da6b343u;
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    h *= 0x297a2d39u;
    h ^= h >> 15u;
    return f32(h >> 8u) / 16777216.0;
}

@compute @workgroup_size(64)
fn spawn(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    if j >= S.count {
        return;
    }
    let i = S.start + j;
    let volume = 4.18879 * S.radius * S.radius * S.radius; // 4π/3 r³
    let n = min(S.count, max(u32(round(volume / (S.spacing * S.spacing * S.spacing))), 1u));
    var p = particles[i];
    if j < n {
        // Radius: equal-volume shells (stratified, slightly jittered); direction: R2 sequence.
        let fj = f32(j);
        let shell = (fj + 0.5 + 0.8 * (hash_u(j + S.seed * 7919u) - 0.5)) / f32(n);
        let r = S.radius * pow(clamp(shell, 0.0, 1.0), 1.0 / 3.0);
        let a = fract(0.5 + fj * 0.7548776662);
        let b = fract(0.5 + fj * 0.5698402910);
        let cos_t = 1.0 - 2.0 * a;
        let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        let phi = 6.2831853 * b;
        let u = r * vec3<f32>(sin_t * cos(phi), cos_t, sin_t * sin(phi));
        p.x = S.center + u;
        // Rigid motion: translation plus spin. The matching affine velocity C = [ω]× keeps the
        // first transfer to the grid consistent with the rotation.
        p.v = S.velocity + cross(S.omega, u);
        p.material = S.material;
        p.damage = 0.0;
        p.alpha = materials[S.material].alpha0;
        p.vol0 = volume / f32(n);
        let w = S.omega;
        // Column-major [ω]×: columns are ω × e_x, ω × e_y, ω × e_z.
        p.c = array<f32, 9>(0.0, w.z, -w.y, -w.z, 0.0, w.x, w.y, -w.x, 0.0);
        p.f = array<f32, 9>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    } else {
        p.material = DEAD;
    }
    particles[i] = p;
}
