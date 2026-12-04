// Per-frame summary statistics, accumulated with atomics and read back asynchronously.

struct StatsParams {
    num_particles: u32,
    moving_speed: f32,  // m/s threshold for "moving"
    _pad0: u32,
    _pad1: u32,
};

// Matches `GpuStats` in solver.rs.
struct Stats {
    slab_alive: atomic<u32>,
    slab_moving: atomic<u32>,
    max_speed_bits: atomic<u32>,  // f32 bits; valid for atomicMax since speed ≥ 0
    weak_alive: atomic<u32>,
    weak_failed: atomic<u32>,     // weak-layer particles with damage > 0.5
    removed: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> S: StatsParams;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var<storage, read_write> stats: Stats;

@compute @workgroup_size(64)
fn stats_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= S.num_particles {
        return;
    }
    let p = particles[i];
    if p.material == DEAD {
        atomicAdd(&stats.removed, 1u);
        return;
    }
    let speed = length(p.v);
    atomicMax(&stats.max_speed_bits, bitcast<u32>(speed));
    let role = materials[p.material].role;
    if role == ROLE_SLAB {
        atomicAdd(&stats.slab_alive, 1u);
        if speed > S.moving_speed {
            atomicAdd(&stats.slab_moving, 1u);
        }
    } else if role == ROLE_WEAK {
        atomicAdd(&stats.weak_alive, 1u);
        if p.damage > 0.5 {
            atomicAdd(&stats.weak_failed, 1u);
        }
    }
}
