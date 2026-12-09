// Snowballs picking up snow. Run once per frame while a snowball exists (Solver3::record_balls):
//   ball_sum     per spawn slot: sum of the core particles' positions and velocities
//   ball_spread  per slot: sum of squared distances from the centre (is the core still a ball?)
//   ball_state   one thread per slot: centre, velocity, last radius and whether it still rolls,
//                so the two snowpack passes below read a small plain array per ball instead of
//                doing a dozen atomic loads per particle and ball (there can be many balls)
//   ball_size    per slot: count the shell snow the ball carries now (its size)
//   accrete      snowpack particles the rolling ball touches stick to it: they become "shell"
//                snow (cohesive with the ball, but weaker than its core), so the ball grows,
//                leaves a groove, and can later shed its shell or break apart
// Sums are fixed-point i32 atomics (WGSL has no float atomics), SLOT_WORDS per slot:
//   [Σx, Σy, Σz, Σvx, Σvy, Σvz, n, carried (even frames), carried (odd frames), Σ|x − c|²]
// The carried count alternates between two words: this frame's count is built in one while the
// other still holds last frame's, which sets the radius used to count.

struct BallParams {
    spawn_start: u32,   // first reserved particle; snowpack particles come before it
    slots: u32,
    slot_size: u32,
    core_mat: u32,      // snowball core material id
    shell_mat: u32,     // picked-up snow material id
    frame: u32,         // varies the pick-up hash per frame; its parity picks the carried word
    snow_vol: f32,      // volume of one snowpack particle (m³)
    core_volume: f32,   // volume of a fresh ball (m³)
    pickup: f32,        // probability per frame that a touched particle sticks
    min_speed: f32,     // the ball must be rolling (m/s)
    max_rms: f32,       // core rms radius beyond which the ball counts as broken (m)
    gap: f32,           // contact distance between bodies (m): MPM bodies meet ~a cell apart
    max_radius: f32,    // the ball stops picking up snow at this radius (m)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> B: BallParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle3>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var<storage, read_write> balls: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> state: array<BallState>;

struct BallState {
    c: vec3<f32>,
    r_prev: f32,   // radius from last frame's carried count
    v: vec3<f32>,
    rolling: u32,  // an intact ball that is moving
};

const FP: f32 = 1000.0; // fixed-point scale: mm, mm/s, mm²
const SLOT_WORDS: u32 = 10u; // must match BALL_SLOT_WORDS in solver3.rs

struct Ball {
    c: vec3<f32>,
    v: vec3<f32>,
    rolling: bool, // an intact ball that is moving
};

fn ball(s: u32) -> Ball {
    let b = s * SLOT_WORDS;
    let n = atomicLoad(&balls[b + 6u]);
    let nf = f32(max(n, 1)) * FP;
    var out: Ball;
    out.c = vec3<f32>(f32(atomicLoad(&balls[b])), f32(atomicLoad(&balls[b + 1u])), f32(atomicLoad(&balls[b + 2u]))) / nf;
    out.v = vec3<f32>(f32(atomicLoad(&balls[b + 3u])), f32(atomicLoad(&balls[b + 4u])), f32(atomicLoad(&balls[b + 5u]))) / nf;
    let rms = sqrt(f32(atomicLoad(&balls[b + 9u])) / nf);
    out.rolling = n >= 32 && length(out.v) >= B.min_speed && rms <= B.max_rms;
    return out;
}

/// Radius of a ball carrying `carried` shell particles: core plus picked-up snow as one sphere.
fn radius(carried: i32) -> f32 {
    return pow((B.core_volume + f32(carried) * B.snow_vol) * 0.2387, 1.0 / 3.0); // (3V / 4π)^(1/3)
}

fn carried_now(s: u32) -> u32 {
    return s * SLOT_WORDS + 7u + (B.frame & 1u);
}

fn carried_prev(s: u32) -> u32 {
    return s * SLOT_WORDS + 8u - (B.frame & 1u);
}

@compute @workgroup_size(64)
fn ball_sum(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    if j >= B.slots * B.slot_size {
        return;
    }
    let p = particles[B.spawn_start + j];
    if p.material != B.core_mat {
        return;
    }
    let b = (j / B.slot_size) * SLOT_WORDS;
    let x = vec3<i32>(round(p.x * FP));
    let v = vec3<i32>(round(p.v * FP));
    atomicAdd(&balls[b], x.x);
    atomicAdd(&balls[b + 1u], x.y);
    atomicAdd(&balls[b + 2u], x.z);
    atomicAdd(&balls[b + 3u], v.x);
    atomicAdd(&balls[b + 4u], v.y);
    atomicAdd(&balls[b + 5u], v.z);
    atomicAdd(&balls[b + 6u], 1);
}

@compute @workgroup_size(64)
fn ball_spread(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    if j >= B.slots * B.slot_size {
        return;
    }
    let p = particles[B.spawn_start + j];
    if p.material != B.core_mat {
        return;
    }
    let s = j / B.slot_size;
    let b = s * SLOT_WORDS;
    let n = f32(max(atomicLoad(&balls[b + 6u]), 1)) * FP;
    let c = vec3<f32>(f32(atomicLoad(&balls[b])), f32(atomicLoad(&balls[b + 1u])), f32(atomicLoad(&balls[b + 2u]))) / n;
    let d = p.x - c;
    atomicAdd(&balls[b + 9u], i32(round(min(dot(d, d), 100.0) * FP)));
}

@compute @workgroup_size(64)
fn ball_state(@builtin(global_invocation_id) id: vec3<u32>) {
    let s = id.x;
    if s >= B.slots {
        return;
    }
    let bl = ball(s);
    state[s] = BallState(bl.c, radius(atomicLoad(&balls[carried_prev(s)])), bl.v, u32(bl.rolling));
}

@compute @workgroup_size(64)
fn ball_size(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= B.spawn_start || particles[i].material != B.shell_mat {
        return;
    }
    let x = particles[i].x;
    for (var s = 0u; s < B.slots; s++) {
        let bl = state[s];
        // Shell snow within the ball's last radius counts as carried; snow left behind in the
        // groove falls out of range as the ball rolls on.
        if bl.rolling != 0u && distance(x, bl.c) < bl.r_prev + 0.5 * B.gap {
            atomicAdd(&balls[carried_now(s)], 1);
            return;
        }
    }
}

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
fn accrete(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= B.spawn_start {
        return;
    }
    var p = particles[i];
    // Snowpack layers only (not dead, not already part of a ball), and never the weak layer.
    if p.material >= B.core_mat || materials[p.material].role == ROLE_WEAK {
        return;
    }
    for (var s = 0u; s < B.slots; s++) {
        let bl = state[s];
        if bl.rolling == 0u {
            continue; // resting, or broken apart: no longer a rolling ball
        }
        let d = p.x - bl.c;
        let dist = length(d);
        if dist > B.max_radius + B.gap {
            continue; // far away: skip the atomic load below
        }
        let r = radius(atomicLoad(&balls[carried_now(s)]));
        // Only snow the ball ploughs into (ahead of it), never snow straight underneath: picking
        // that up dug the ball into its own groove and lifted snow from below.
        let ahead = dot(d, normalize(bl.v)) > 0.0;
        if r < B.max_radius && ahead && dist < r + B.gap && hash_u(i * 31u + B.frame * 7919u) < B.pickup {
            // Stick it onto the ball: move it onto the ball's surface (closing MPM's ~1-cell
            // contact gap, so the ball's grid support carries it) and give it the ball's rolling
            // motion. ω = n × v / r with n pointing from the snow into the ball.
            let dir = d / max(dist, 1e-4);
            let u = dir * max(r - 0.5 * pow(B.snow_vol, 1.0 / 3.0), 0.0);
            let w = cross(-dir, bl.v) / r;
            p.x = bl.c + u;
            p.v = bl.v + cross(w, u);
            p.c = array<f32, 9>(0.0, w.z, -w.y, -w.z, 0.0, w.x, w.y, -w.x, 0.0);
            p.f = array<f32, 9>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
            p.material = B.shell_mat;
            p.damage = 0.0;
            p.alpha = materials[B.shell_mat].alpha0;
            particles[i] = p;
            return;
        }
    }
}
