// Snowball: revive one reserved slot of particles (Scene3::spawn_start) as a ball of snow. Each
// thread owns one particle of the slot: inside the ball it becomes fresh, unstrained snow moving
// with the ball's velocity and spin; outside it is parked as DEAD (clearing an earlier ball that
// used the slot).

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
    let n = u32(ceil(2.0 * S.radius / S.spacing));
    let cell = vec3<u32>(j % n, (j / n) % n, j / (n * n));
    let k = j * 3u + S.seed * 7919u;
    let jitter = (vec3<f32>(hash_u(k), hash_u(k + 1u), hash_u(k + 2u)) - 0.5) * 0.8;
    let u = (vec3<f32>(cell) + 0.5 + jitter) * S.spacing - vec3<f32>(S.radius);
    let inside = cell.z < n && length(u) <= S.radius;
    var p = particles[i];
    if inside {
        p.x = S.center + u;
        // Rigid motion: translation plus spin. The matching affine velocity C = [ω]× keeps the
        // first transfer to the grid consistent with the rotation.
        p.v = S.velocity + cross(S.omega, u);
        p.material = S.material;
        p.damage = 0.0;
        p.alpha = materials[S.material].alpha0;
        p.vol0 = S.spacing * S.spacing * S.spacing;
        let w = S.omega;
        // Column-major [ω]×: columns are ω × e_x, ω × e_y, ω × e_z.
        p.c = array<f32, 9>(0.0, w.z, -w.y, -w.z, 0.0, w.x, w.y, -w.x, 0.0);
        p.f = array<f32, 9>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    } else {
        p.material = DEAD;
    }
    particles[i] = p;
}
