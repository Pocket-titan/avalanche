// Per-frame summary statistics (3D); same output layout as stats.wgsl.

struct StatsParams {
    num_particles: u32,
    moving_speed: f32,
    reserve_start: u32, // cornice slots from here on: not part of the snowpack statistics
    _pad1: u32,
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
};

@group(0) @binding(0) var<uniform> S: StatsParams;
@group(0) @binding(1) var<storage, read> particles: array<Particle3>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var<storage, read_write> stats: Stats;

@compute @workgroup_size(64)
fn stats_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= S.num_particles {
        return;
    }
    let p = particles[i];
    let snowpack = i < S.reserve_start;
    if p.material == DEAD {
        if snowpack {
            atomicAdd(&stats.removed, 1u);
        }
        return;
    }
    let speed = length(p.v);
    atomicMax(&stats.max_speed_bits, bitcast<u32>(speed));
    if !snowpack {
        return;
    }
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
