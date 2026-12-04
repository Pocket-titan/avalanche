// 2D MLS-MPM (Hu et al. 2018) with quadratic B-splines.
// One substep = p2g → grid_update → g2p.
//
// WGSL has no float atomics, so P2G scatters into fixed-point i32 atomics.
// Masses are normalised by a reference particle mass via `fp_scale`, so the
// integers stay well inside i32 range. grid_update reads *and zeroes* the
// atomics, so no separate clear pass is needed.

struct SimParams {
    gravity: vec2<f32>,
    dx: f32,
    inv_dx: f32,
    dt: f32,
    fp_scale: f32,
    inv_fp_scale: f32,
    num_particles: u32,
    grid_w: u32,
    grid_h: u32,
    mu: f32,
    lambda: f32,
    friction: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    terrain: Terrain,
};

@group(0) @binding(0) var<uniform> P: SimParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
// 3 per node: momentum x, momentum y, mass.
@group(0) @binding(2) var<storage, read_write> grid_fixed: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> grid_v: array<vec2<f32>>;

fn to_fixed(v: f32) -> i32 {
    return i32(round(v * P.fp_scale));
}

// Rotation part of the polar decomposition of a 2x2 matrix (closed form).
fn polar_r(F: mat2x2<f32>) -> mat2x2<f32> {
    // Column-major: F[col][row].
    let a = F[0][0];
    let c = F[0][1];
    let b = F[1][0];
    let d = F[1][1];
    let theta = atan2(c - b, a + d);
    let co = cos(theta);
    let s = sin(theta);
    return mat2x2<f32>(vec2<f32>(co, s), vec2<f32>(-s, co));
}

// Kirchhoff stress of the fixed-corotated elastic model.
fn kirchhoff(F: mat2x2<f32>) -> mat2x2<f32> {
    let J = determinant(F);
    let R = polar_r(F);
    let vol = P.lambda * (J - 1.0) * J;
    return 2.0 * P.mu * (F - R) * transpose(F) + mat2x2<f32>(vec2<f32>(vol, 0.0), vec2<f32>(0.0, vol));
}

fn weights(fx: vec2<f32>) -> array<vec2<f32>, 3> {
    let a = 1.5 - fx;
    let b = fx - 1.0;
    let c = fx - 0.5;
    return array<vec2<f32>, 3>(0.5 * a * a, 0.75 - b * b, 0.5 * c * c);
}

@compute @workgroup_size(64)
fn p2g(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= P.num_particles {
        return;
    }
    let p = particles[i];
    let xg = p.x * P.inv_dx;
    let base = vec2<i32>(floor(xg - 0.5));
    let fx = xg - vec2<f32>(base);
    var w = weights(fx);

    let stress = (-P.dt * p.vol0 * 4.0 * P.inv_dx * P.inv_dx) * kirchhoff(p.F);
    let affine = stress + p.mass * p.C;
    let mv = p.mass * p.v;

    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let node = base + vec2<i32>(gx, gy);
            if node.x < 0 || node.y < 0 || node.x >= i32(P.grid_w) || node.y >= i32(P.grid_h) {
                continue;
            }
            let weight = w[gx].x * w[gy].y;
            let dpos = (vec2<f32>(f32(gx), f32(gy)) - fx) * P.dx;
            let mom = weight * (mv + affine * dpos);
            let idx = (u32(node.y) * P.grid_w + u32(node.x)) * 3u;
            atomicAdd(&grid_fixed[idx], to_fixed(mom.x));
            atomicAdd(&grid_fixed[idx + 1u], to_fixed(mom.y));
            atomicAdd(&grid_fixed[idx + 2u], to_fixed(weight * p.mass));
        }
    }
}

@compute @workgroup_size(64)
fn grid_update(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = id.x;
    if n >= P.grid_w * P.grid_h {
        return;
    }
    let mx = atomicExchange(&grid_fixed[n * 3u], 0);
    let my = atomicExchange(&grid_fixed[n * 3u + 1u], 0);
    let m = atomicExchange(&grid_fixed[n * 3u + 2u], 0);

    var v = vec2<f32>(0.0);
    if m > 0 {
        // Fixed-point scale cancels in the ratio.
        v = vec2<f32>(f32(mx), f32(my)) / f32(m);
        v += P.dt * P.gravity;

        let ix = n % P.grid_w;
        let iy = n / P.grid_w;
        let pos = vec2<f32>(f32(ix), f32(iy)) * P.dx;

        // Terrain: no penetration + Coulomb friction.
        if terrain_sdf(P.terrain, pos) < 0.0 {
            let nrm = terrain_normal(P.terrain, pos.x);
            let vn = dot(v, nrm);
            if vn < 0.0 {
                let vt = v - vn * nrm;
                let vt_len = length(vt);
                v = vt * max(0.0, 1.0 - P.friction * (-vn) / max(vt_len, 1e-12));
            }
        }

        // Domain walls (slip).
        if ix < 2u && v.x < 0.0 { v.x = 0.0; }
        if ix + 3u > P.grid_w && v.x > 0.0 { v.x = 0.0; }
        if iy < 2u && v.y < 0.0 { v.y = 0.0; }
        if iy + 3u > P.grid_h && v.y > 0.0 { v.y = 0.0; }
    }
    grid_v[n] = v;
}

@compute @workgroup_size(64)
fn g2p(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= P.num_particles {
        return;
    }
    var p = particles[i];
    let xg = p.x * P.inv_dx;
    let base = vec2<i32>(floor(xg - 0.5));
    let fx = xg - vec2<f32>(base);
    var w = weights(fx);

    var new_v = vec2<f32>(0.0);
    var new_c = mat2x2<f32>(vec2<f32>(0.0), vec2<f32>(0.0));
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            let node = base + vec2<i32>(gx, gy);
            if node.x < 0 || node.y < 0 || node.x >= i32(P.grid_w) || node.y >= i32(P.grid_h) {
                continue;
            }
            let weight = w[gx].x * w[gy].y;
            let dpos = (vec2<f32>(f32(gx), f32(gy)) - fx) * P.dx;
            let gv = grid_v[u32(node.y) * P.grid_w + u32(node.x)];
            new_v += weight * gv;
            // outer(gv, dpos): column j = gv * dpos[j]
            new_c += (4.0 * P.inv_dx * P.inv_dx * weight) * mat2x2<f32>(gv * dpos.x, gv * dpos.y);
        }
    }

    p.v = new_v;
    p.C = new_c;
    p.x += P.dt * new_v;
    let lo = vec2<f32>(2.0 * P.dx);
    let hi = vec2<f32>(f32(P.grid_w - 3u), f32(P.grid_h - 3u)) * P.dx;
    p.x = clamp(p.x, lo, hi);
    let identity = mat2x2<f32>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0));
    p.F = (identity + P.dt * new_c) * p.F;
    particles[i] = p;
}
