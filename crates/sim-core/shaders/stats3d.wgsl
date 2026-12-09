// Per-frame summary statistics (3D). The first eight words have the same layout as stats.wgsl;
// the flow statistics after them feed the status box and the statistics plots.

struct StatsParams {
    num_particles: u32,
    moving_speed: f32,
    reserve_start: u32, // spawn slots (snowballs) from here on: not part of the snowpack statistics
    ball_mat: u32,      // snowball materials from here on (core, picked-up shell): not snowpack
    origin: vec2<f32>,  // (x, z) of the last trigger: the front distance is measured from it
    fall: vec2<f32>,    // downhill direction (x, z) at the trigger, unit length
    generation: u32,    // which trigger the origin belongs to; echoed into the output
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

struct Stats {
    slab_alive: atomic<u32>,
    slab_moving: atomic<u32>,
    max_speed_bits: atomic<u32>,
    weak_alive: atomic<u32>,
    weak_failed: atomic<u32>,
    removed: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    // Flow statistics of the snowpack (fixed point: WGSL has no float atomics).
    kinetic: atomic<u32>,      // kinetic energy, 0.1 J
    moving_mass: atomic<u32>,  // mass faster than moving_speed, 0.1 kg
    released_mass: atomic<u32>,// fully damaged slab/bed snow (broken loose), 0.1 kg
    generation: u32,           // StatsParams.generation these distances were measured with
    moving_kinetic: atomic<u32>, // kinetic energy of the moving snow alone, 0.1 J
    _pad4: u32,
    _pad5: u32,
    _pad6: u32,
    // Moving snow by distance downhill of the trigger along the fall line (REACH_BIN m per bin;
    // the last bin is open-ended). The CPU takes the furthest well-populated bin as the front,
    // so a few stray particles don't count.
    front_hist: array<atomic<u32>, REACH_BINS>,
};

const REACH_BINS: u32 = 128u; // must match solver3.rs
const REACH_BIN: f32 = 0.5;

fn reach_bin(d: f32) -> u32 {
    return min(u32(max(d, 0.0) / REACH_BIN), REACH_BINS - 1u);
}

@group(0) @binding(0) var<uniform> S: StatsParams;
@group(0) @binding(1) var<storage, read> particles: array<Particle3>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var<storage, read_write> stats: Stats;

const WG: u32 = 64u;
var<workgroup> sums: array<vec4<f32>, WG>; // (kinetic J, moving kg, released kg, moving kinetic J)
// Counters gathered per workgroup first: one global atomic per workgroup instead of per particle.
var<workgroup> wg_slab_alive: atomic<u32>;
var<workgroup> wg_slab_moving: atomic<u32>;
var<workgroup> wg_max_speed: atomic<u32>;
var<workgroup> wg_weak_alive: atomic<u32>;
var<workgroup> wg_weak_failed: atomic<u32>;
var<workgroup> wg_removed: atomic<u32>;

@compute @workgroup_size(64)
fn stats_main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let i = id.x;
    var sum = vec4<f32>(0.0);
    if i < S.num_particles {
        sum = particle_stats(i);
    }
    // Workgroup sum first, so rounding to fixed point happens once per 64 particles.
    sums[li] = sum;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s >>= 1u) {
        if li < s {
            sums[li] += sums[li + s];
        }
        workgroupBarrier();
    }
    if i == 0u {
        stats.generation = S.generation;
    }
    if li == 0u {
        let slab_alive_n = atomicLoad(&wg_slab_alive);
        if slab_alive_n > 0u { atomicAdd(&stats.slab_alive, slab_alive_n); }
        let slab_moving_n = atomicLoad(&wg_slab_moving);
        if slab_moving_n > 0u { atomicAdd(&stats.slab_moving, slab_moving_n); }
        let weak_alive_n = atomicLoad(&wg_weak_alive);
        if weak_alive_n > 0u { atomicAdd(&stats.weak_alive, weak_alive_n); }
        let weak_failed_n = atomicLoad(&wg_weak_failed);
        if weak_failed_n > 0u { atomicAdd(&stats.weak_failed, weak_failed_n); }
        let removed_n = atomicLoad(&wg_removed);
        if removed_n > 0u { atomicAdd(&stats.removed, removed_n); }
        atomicMax(&stats.max_speed_bits, atomicLoad(&wg_max_speed));
        let t = sums[0];
        let kinetic_n = u32(round(t.x * 10.0));
        if kinetic_n > 0u { atomicAdd(&stats.kinetic, kinetic_n); }
        let moving_mass_n = u32(round(t.y * 10.0));
        if moving_mass_n > 0u { atomicAdd(&stats.moving_mass, moving_mass_n); }
        let released_mass_n = u32(round(t.z * 10.0));
        if released_mass_n > 0u { atomicAdd(&stats.released_mass, released_mass_n); }
        let moving_kinetic_n = u32(round(t.w * 10.0));
        if moving_kinetic_n > 0u { atomicAdd(&stats.moving_kinetic, moving_kinetic_n); }
    }
}

/// Count one particle; returns its (kinetic energy, moving mass, released mass, moving kinetic energy).
fn particle_stats(i: u32) -> vec4<f32> {
    let p = particles[i];
    let material = p.material;
    let snowpack = i < S.reserve_start;
    if material == DEAD {
        if snowpack {
            atomicAdd(&wg_removed, 1u);
        }
        return vec4<f32>(0.0);
    }
    let speed = length(p.v);
    atomicMax(&wg_max_speed, bitcast<u32>(speed));
    if !snowpack || material >= S.ball_mat {
        return vec4<f32>(0.0);
    }
    let m = materials[material];
    let mass = m.density * p.vol0;
    let damage = p.damage;
    let rel = p.x.xz - S.origin;
    var released = 0.0;
    if m.role == ROLE_SLAB {
        atomicAdd(&wg_slab_alive, 1u);
        if speed > S.moving_speed {
            atomicAdd(&wg_slab_moving, 1u);
        }
    } else if m.role == ROLE_WEAK {
        atomicAdd(&wg_weak_alive, 1u);
        if damage > 0.5 {
            atomicAdd(&wg_weak_failed, 1u);
        }
    }
    if m.role != ROLE_WEAK && damage >= 1.0 {
        released = mass;
    }
    let down = dot(rel, S.fall);
    if speed > S.moving_speed && down > 0.0 {
        atomicAdd(&stats.front_hist[reach_bin(down)], 1u);
    }
    let ke = 0.5 * mass * speed * speed;
    let moving = speed > S.moving_speed;
    return vec4<f32>(ke, select(0.0, mass, moving), released, select(0.0, ke, moving));
}
