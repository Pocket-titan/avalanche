// 2D MLS-MPM (Hu et al. 2018) with quadratic B-splines and a snow model:
// Hencky elasticity + cohesive Modified Cam-Clay plasticity (Gaume et al. 2018).
// One substep = p2g → grid_update → g2p. Mirrors sim-ref (f64) line for line.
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
    friction: f32,
    damping: f32,      // grid velocity factor per substep
    plastic: u32,      // 0 during settling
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
@group(0) @binding(4) var<storage, read> materials: array<Material>;
// Sparse grid: one flag per BLOCK×BLOCK node block, set by p2g, cleared by grid_update.
@group(0) @binding(5) var<storage, read_write> block_flags: array<atomic<u32>>;

const BLOCK: u32 = 8u; // 8×8 = 64 nodes = one grid_update workgroup

fn blocks_w() -> u32 {
    return (P.grid_w + BLOCK - 1u) / BLOCK;
}

fn mark_block(node: vec2<i32>) {
    if node.x >= 0 && node.y >= 0 && node.x < i32(P.grid_w) && node.y < i32(P.grid_h) {
        let b = (u32(node.y) / BLOCK) * blocks_w() + u32(node.x) / BLOCK;
        // Read first: most particles find their block already flagged, and avoiding
        // the write avoids heavy contention on the same address.
        if atomicLoad(&block_flags[b]) == 0u {
            atomicStore(&block_flags[b], 1u);
        }
    }
}

const SIG_MIN: f32 = 0.05;
const SIG_MAX: f32 = 20.0;

fn to_fixed(v: f32) -> i32 {
    return i32(round(v * P.fp_scale));
}

fn rot(a: f32) -> mat2x2<f32> {
    let c = cos(a);
    let s = sin(a);
    // Columns: (c, s), (-s, c)  ==  row-major [[c, -s], [s, c]].
    return mat2x2<f32>(vec2<f32>(c, s), vec2<f32>(-s, c));
}

struct Svd {
    U: mat2x2<f32>,
    sig: vec2<f32>,
    Vt: mat2x2<f32>,
};

// Closed-form 2x2 SVD (Blinn): F = U diag(sig) Vt. sig.y < 0 if det(F) < 0.
fn svd2(F: mat2x2<f32>) -> Svd {
    // Column-major: F[col][row]. Row-major entries a b / c d:
    let a = F[0][0];
    let b = F[1][0];
    let c = F[0][1];
    let d = F[1][1];
    let e = 0.5 * (a + d);
    let f = 0.5 * (a - d);
    let g = 0.5 * (c + b);
    let h = 0.5 * (c - b);
    let q = sqrt(e * e + h * h);
    let r = sqrt(f * f + g * g);
    let a1 = atan2(g, f);
    let a2 = atan2(h, e);
    var out: Svd;
    out.U = rot(0.5 * (a2 + a1));
    out.sig = vec2<f32>(q + r, q - r);
    out.Vt = rot(0.5 * (a2 - a1));
    return out;
}

fn hencky(sig: vec2<f32>) -> vec2<f32> {
    return log(clamp(abs(sig), vec2<f32>(SIG_MIN), vec2<f32>(SIG_MAX)));
}

// U diag(d) Uᵀ
fn sym_from_principal(U: mat2x2<f32>, d: vec2<f32>) -> mat2x2<f32> {
    let ud = mat2x2<f32>(U[0] * d.x, U[1] * d.y);
    return ud * transpose(U);
}

fn kirchhoff(F: mat2x2<f32>, m: Material) -> mat2x2<f32> {
    let s = svd2(F);
    let eps = hencky(s.sig);
    let tr = eps.x + eps.y;
    return sym_from_principal(s.U, 2.0 * m.mu * eps + vec2<f32>(m.lambda * tr));
}

fn consolidation(alpha: f32, m: Material) -> f32 {
    return m.kappa * sinh(m.xi * max(-alpha, 0.0));
}

fn yield_fn(p: f32, q: f32, p0: f32, m: Material) -> f32 {
    return (1.0 + 2.0 * m.beta) * q * q + m.friction_m * m.friction_m * (p + m.beta * p0) * (p - p0);
}

// Closest point on (x/A)² + (y/B)² = 1 to an outside point (u, v), u, v ≥ 0.
fn closest_on_ellipse(A: f32, B: f32, u: f32, v: f32) -> vec2<f32> {
    let a2 = A * A;
    let b2 = B * B;
    var t = max(A * u - a2, B * v - b2);
    for (var i = 0; i < 16; i++) {
        let pa = A * u / (t + a2);
        let pb = B * v / (t + b2);
        let g = pa * pa + pb * pb - 1.0;
        let dg = -2.0 * (pa * pa / (t + a2) + pb * pb / (t + b2));
        if abs(g) < 1e-6 || dg == 0.0 {
            break;
        }
        t -= g / dg;
    }
    return vec2<f32>(a2 * u / (t + a2), b2 * v / (t + b2));
}

// Energy-norm closest point on the yield surface (associative flow). Returns (p, q).
fn project(p: f32, q: f32, p0: f32, m: Material) -> vec2<f32> {
    if p0 <= 1e-6 {
        return vec2<f32>(0.0);
    }
    let s1 = sqrt(2.0 * m.kappa);
    let s2 = sqrt(6.0 * m.mu);
    let pc = 0.5 * p0 * (1.0 - m.beta);
    let a = 0.5 * p0 * (1.0 + m.beta);
    let b = m.friction_m * a / sqrt(1.0 + 2.0 * m.beta);
    let y0 = (p - pc) / s1;
    let x = closest_on_ellipse(a / s1, b / s2, abs(y0), q / s2);
    return vec2<f32>(pc + sign(y0) * x.x * s1, x.y * s2);
}

// Plastic return mapping. Updates F (elastic), alpha and damage in place.
fn return_map(p: ptr<function, Particle>, m: Material) {
    let s = svd2((*p).F);
    let eps = hencky(s.sig);
    let tr = eps.x + eps.y;
    let pressure = -m.kappa * tr;
    let dev = eps - vec2<f32>(0.5 * tr);
    let dev_norm = length(dev);
    let q = sqrt(1.5) * 2.0 * m.mu * dev_norm;

    var eps_new: vec2<f32>;
    if (*p).damage >= 1.0 {
        // Granular: cohesionless Drucker–Prager cone, volume-preserving in shear.
        if pressure <= 0.0 {
            eps_new = vec2<f32>(0.0); // no tensile strength: stress-free
        } else if q > m.m_res * pressure {
            eps_new = dev * (m.m_res * pressure / q) + vec2<f32>(0.5 * tr);
        } else {
            return;
        }
    } else {
        let p0 = consolidation((*p).alpha, m) * (1.0 - (*p).damage);
        if yield_fn(pressure, q, p0, m) <= 0.0 {
            return;
        }
        let pq = project(pressure, q, p0, m);
        let tr_new = -pq.x / m.kappa;
        var k = 0.0;
        if dev_norm > 1e-12 {
            k = pq.y / q;
        }
        eps_new = dev * k + vec2<f32>(0.5 * tr_new);
        (*p).damage = min((*p).damage + length(eps - eps_new) / m.soften, 1.0);
    }
    (*p).alpha += tr - (eps_new.x + eps_new.y);

    var sig_new = exp(eps_new);
    if s.sig.y < 0.0 {
        sig_new.y = -sig_new.y;
    }
    (*p).F = mat2x2<f32>(s.U[0] * sig_new.x, s.U[1] * sig_new.y) * s.Vt;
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
    if p.material == DEAD {
        return;
    }
    let m = materials[p.material];
    let mass = p.vol0 * m.density;
    let xg = p.x * P.inv_dx;
    let base = vec2<i32>(floor(xg - 0.5));
    let fx = xg - vec2<f32>(base);
    var w = weights(fx);

    // The 3×3 stencil spans at most 2×2 blocks (blocks are ≥ 3 nodes wide).
    mark_block(base);
    mark_block(base + vec2<i32>(2, 0));
    mark_block(base + vec2<i32>(0, 2));
    mark_block(base + vec2<i32>(2, 2));

    let stress = (-P.dt * p.vol0 * 4.0 * P.inv_dx * P.inv_dx) * kirchhoff(p.F, m);
    let affine = stress + mass * p.C;
    let mv = mass * p.v;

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
            atomicAdd(&grid_fixed[idx + 2u], to_fixed(weight * mass));
        }
    }
}

var<workgroup> block_active: u32;

// One workgroup per node block; inactive blocks (no particles nearby) exit immediately.
@compute @workgroup_size(64)
fn grid_update(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let b = wid.x;
    if lid == 0u {
        block_active = atomicLoad(&block_flags[b]);
    }
    if workgroupUniformLoad(&block_active) == 0u {
        return;
    }
    if lid == 0u {
        atomicStore(&block_flags[b], 0u);
    }
    let bw = blocks_w();
    let ix = (b % bw) * BLOCK + lid % BLOCK;
    let iy = (b / bw) * BLOCK + lid / BLOCK;
    if ix >= P.grid_w || iy >= P.grid_h {
        return;
    }
    let n = iy * P.grid_w + ix;
    let mx = atomicExchange(&grid_fixed[n * 3u], 0);
    let my = atomicExchange(&grid_fixed[n * 3u + 1u], 0);
    let m = atomicExchange(&grid_fixed[n * 3u + 2u], 0);

    var v = vec2<f32>(0.0);
    if m > 0 {
        // Fixed-point scale cancels in the ratio.
        v = vec2<f32>(f32(mx), f32(my)) / f32(m);
        v = (v + P.dt * P.gravity) * P.damping;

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
    if p.material == DEAD {
        return;
    }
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
    if P.plastic != 0u {
        return_map(&p, materials[p.material]);
    }
    particles[i] = p;
}
