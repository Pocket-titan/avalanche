// 3D MLS-MPM with the snow model (Hencky + cohesive Cam-Clay + damage → Drucker–Prager).
// Mirrors sim-ref/src/three.rs. Same structure as the 2D mpm.wgsl:
// p2g (fixed-point atomics, marks active blocks) → grid_update (per 4×4×4 block) → g2p2g
// (gather + constitutive update + the next substep's scatter, fused).

struct SimParams3 {
    grid: vec3<u32>,
    num_particles: u32,
    dx: f32,
    inv_dx: f32,
    dt: f32,
    fp_scale: f32,
    gravity: f32,      // signed y acceleration (ramped during settling)
    friction: f32,
    damping: f32,      // grid velocity factor per substep
    plastic: u32,
    debris_m_dyn: f32, // Drucker–Prager slope of fast-sheared debris
    debris_rate: f32,  // shear rate halfway between residual and dynamic debris friction (1/s)
    debris_cohesion: f32, // cohesion of failed snow (Pa); > 0 only for wet snow
    _pad0: f32,
    terrain: Terrain3,
};

@group(0) @binding(0) var<uniform> P: SimParams3;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle3>;
// 4 per node: momentum x, y, z, mass.
@group(0) @binding(2) var<storage, read_write> grid_fixed: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> grid_v: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> materials: array<Material>;
// Active-block flags, ping-ponged between substeps: scatter marks `block_flags`; the next
// grid_update reads them as `block_flags_prev` (bound swapped) and clears `block_flags` for the
// scatter that follows it.
@group(0) @binding(5) var<storage, read_write> block_flags: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> block_flags_prev: array<atomic<u32>>;

const PARTICLE_WG: u32 = 128u; // must match PARTICLE_WG in solver3.rs
const BLOCK: u32 = 4u; // 4×4×4 = 64 nodes = one grid_update workgroup
const SIG_MIN: f32 = 0.05;
const SIG_MAX: f32 = 20.0;
const JACOBI_SWEEPS: u32 = 4u; // must match sim-ref three::JACOBI_SWEEPS

fn to_fixed(v: f32) -> i32 {
    return i32(round(v * P.fp_scale));
}

fn blocks() -> vec3<u32> {
    return (P.grid + vec3<u32>(BLOCK - 1u)) / BLOCK;
}

fn in_grid(n: vec3<i32>) -> bool {
    return all(n >= vec3<i32>(0)) && all(n < vec3<i32>(P.grid));
}

fn node_index(n: vec3<u32>) -> u32 {
    return (n.z * P.grid.y + n.y) * P.grid.x + n.x;
}

/// Mark the block holding a stencil's base node. The stencil reaches 2 nodes further, into at
/// most the next block along each axis; grid_update accounts for that by also checking the
/// flags of its lower neighbours.
fn mark_block(n: vec3<i32>) {
    let b = vec3<u32>(clamp(n, vec3<i32>(0), vec3<i32>(P.grid) - 1)) / BLOCK;
    let nb = blocks();
    let i = (b.z * nb.y + b.y) * nb.x + b.x;
    if atomicLoad(&block_flags[i]) == 0u {
        atomicStore(&block_flags[i], 1u);
    }
}

// ---- 3x3 SVD via Jacobi eigen-decomposition of FᵀF (mirrors sim-ref svd3) ----

struct Svd3 {
    U: mat3x3<f32>,
    sig: vec3<f32>,   // sig.z < 0 encodes det(F) < 0
    V: mat3x3<f32>,
};

// One Jacobi rotation zeroing a[p][q] of a symmetric 3x3 matrix, with r the third index.
// Closed form (Numerical Recipes convention), all scalars: no dynamically indexed arrays,
// which GPUs tend to spill to memory.
struct Rot {
    c: f32,
    s: f32,
    t: f32,
};

fn jacobi_rot(app: f32, aqq: f32, apq: f32) -> Rot {
    var r: Rot;
    if abs(apq) < 1e-30 {
        r.c = 1.0;
        r.s = 0.0;
        r.t = 0.0;
        return r;
    }
    let theta = (aqq - app) / (2.0 * apq);
    var t = sign(theta) / (abs(theta) + sqrt(theta * theta + 1.0));
    if theta == 0.0 {
        t = 1.0;
    }
    r.c = 1.0 / sqrt(t * t + 1.0);
    r.s = t * r.c;
    r.t = t;
    return r;
}

fn svd3(F: mat3x3<f32>) -> Svd3 {
    let A = transpose(F) * F;
    // Symmetric matrix as scalars, eigenvectors as columns.
    var a00 = A[0][0];
    var a11 = A[1][1];
    var a22 = A[2][2];
    var a01 = A[1][0];
    var a02 = A[2][0];
    var a12 = A[2][1];
    var v0 = vec3<f32>(1.0, 0.0, 0.0);
    var v1 = vec3<f32>(0.0, 1.0, 0.0);
    var v2 = vec3<f32>(0.0, 0.0, 1.0);
    for (var sweep = 0u; sweep < JACOBI_SWEEPS; sweep++) {
        // (p, q, r) = (0, 1, 2)
        {
            let R = jacobi_rot(a00, a11, a01);
            a00 -= R.t * a01;
            a11 += R.t * a01;
            a01 = 0.0;
            let arp = a02;
            let arq = a12;
            a02 = R.c * arp - R.s * arq;
            a12 = R.s * arp + R.c * arq;
            let vp = v0;
            let vq = v1;
            v0 = R.c * vp - R.s * vq;
            v1 = R.s * vp + R.c * vq;
        }
        // (p, q, r) = (0, 2, 1)
        {
            let R = jacobi_rot(a00, a22, a02);
            a00 -= R.t * a02;
            a22 += R.t * a02;
            a02 = 0.0;
            let arp = a01;
            let arq = a12;
            a01 = R.c * arp - R.s * arq;
            a12 = R.s * arp + R.c * arq;
            let vp = v0;
            let vq = v2;
            v0 = R.c * vp - R.s * vq;
            v2 = R.s * vp + R.c * vq;
        }
        // (p, q, r) = (1, 2, 0)
        {
            let R = jacobi_rot(a11, a22, a12);
            a11 -= R.t * a12;
            a22 += R.t * a12;
            a12 = 0.0;
            let arp = a01;
            let arq = a02;
            a01 = R.c * arp - R.s * arq;
            a02 = R.s * arp + R.c * arq;
            let vp = v1;
            let vq = v2;
            v1 = R.c * vp - R.s * vq;
            v2 = R.s * vp + R.c * vq;
        }
    }
    var lam = vec3<f32>(a00, a11, a22);
    var c0 = v0;
    var c1 = v1;
    var c2 = v2;
    // Sort eigenpairs descending.
    if lam.y > lam.x {
        lam = lam.yxz;
        let tmp = c0; c0 = c1; c1 = tmp;
    }
    if lam.z > lam.x {
        lam = lam.zyx;
        let tmp = c0; c0 = c2; c2 = tmp;
    }
    if lam.z > lam.y {
        lam = lam.xzy;
        let tmp = c1; c1 = c2; c2 = tmp;
    }
    if dot(cross(c0, c1), c2) < 0.0 {
        c2 = -c2;
    }
    let s0 = sqrt(max(lam.x, 0.0));
    let s1 = sqrt(max(lam.y, 0.0));
    var u0 = vec3<f32>(1.0, 0.0, 0.0);
    if s0 > 1e-12 {
        u0 = normalize(F * c0);
    }
    let fv1 = F * c1;
    var u1 = fv1 - dot(fv1, u0) * u0;
    if s1 <= 1e-12 || dot(u1, u1) < 1e-24 {
        var axis = vec3<f32>(1.0, 0.0, 0.0);
        if abs(u0.x) >= 0.9 {
            axis = vec3<f32>(0.0, 1.0, 0.0);
        }
        u1 = cross(u0, axis);
    }
    u1 = normalize(u1);
    let u2 = cross(u0, u1);
    var out: Svd3;
    out.U = mat3x3<f32>(u0, u1, u2);
    out.sig = vec3<f32>(s0, dot(u1, fv1), dot(u2, F * c2));
    out.V = mat3x3<f32>(c0, c1, c2);
    return out;
}

fn hencky3(sig: vec3<f32>) -> vec3<f32> {
    return log(clamp(abs(sig), vec3<f32>(SIG_MIN), vec3<f32>(SIG_MAX)));
}

fn scale_cols(U: mat3x3<f32>, d: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(U[0] * d.x, U[1] * d.y, U[2] * d.z);
}

fn consolidation(alpha: f32, m: Material) -> f32 {
    return m.kappa * sinh(m.xi * max(-alpha, 0.0));
}

fn yield_fn(p: f32, q: f32, p0: f32, m: Material) -> f32 {
    return (1.0 + 2.0 * m.beta) * q * q + m.friction_m * m.friction_m * (p + m.beta * p0) * (p - p0);
}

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

/// Rate-weakening debris friction: the residual slope at rest, falling towards `debris_m_dyn` as
/// the shear rate (from the APIC velocity gradient) grows. Mirrors sim-ref three::debris_m.
fn debris_m(m_res: f32, grad_v: mat3x3<f32>) -> f32 {
    let d = 0.5 * (grad_v + transpose(grad_v));
    let rate = sqrt(2.0 * (dot(d[0], d[0]) + dot(d[1], d[1]) + dot(d[2], d[2])));
    let m_dyn = min(P.debris_m_dyn, m_res);
    return m_dyn + (m_res - m_dyn) / (1.0 + rate / P.debris_rate);
}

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

// Plastic return mapping (if `plastic`) and Kirchhoff stress for the next p2g, sharing one SVD.
// Updates F (elastic), alpha, damage and the stored stress in place.
/// Plasticity and damage on F (F passed in and returned through `f`); returns the Kirchhoff
/// stress τ of the corrected elastic state.
fn update_constitutive(p: ptr<function, Particle3>, f: ptr<function, mat3x3<f32>>, m: Material, plastic: bool) -> mat3x3<f32> {
    let s = svd3(*f);
    let eps = hencky3(s.sig);
    let tr = eps.x + eps.y + eps.z;
    var eps_new = eps;
    var changed = false;
    if plastic {
        let pressure = -m.kappa * tr;
        let dev = eps - vec3<f32>(tr / 3.0);
        let dev_norm = length(dev);
        let q = sqrt(1.5) * 2.0 * m.mu * dev_norm;
        if (*p).damage >= 1.0 {
            // Drucker–Prager cone q ≤ m (p + c), its apex at p = −c (c = debris cohesion). A failed
            // weak layer stays cohesionless whatever the snow type, so release is unchanged.
            let c = select(P.debris_cohesion, 0.0, m.role == ROLE_WEAK);
            if pressure <= -c {
                eps_new = vec3<f32>(c / (3.0 * m.kappa));
                changed = true;
            } else {
                let m_res = debris_m(m.m_res, unpack_mat3((*p).c));
                if q > m_res * (pressure + c) {
                    eps_new = dev * (m_res * (pressure + c) / q) + vec3<f32>(tr / 3.0);
                    changed = true;
                }
            }
        } else {
            let p0 = consolidation((*p).alpha, m) * (1.0 - (*p).damage);
            if yield_fn(pressure, q, p0, m) > 0.0 {
                let pq = project(pressure, q, p0, m);
                let tr_new = -pq.x / m.kappa;
                var k = 0.0;
                if dev_norm > 1e-12 {
                    k = pq.y / q;
                }
                eps_new = dev * k + vec3<f32>(tr_new / 3.0);
                (*p).damage = min((*p).damage + length(eps - eps_new) / m.soften, 1.0);
                changed = true;
            }
        }
    }
    if changed {
        (*p).alpha += tr - (eps_new.x + eps_new.y + eps_new.z);
        var sig_new = exp(eps_new);
        if s.sig.z < 0.0 {
            sig_new.z = -sig_new.z;
        }
        *f = scale_cols(s.U, sig_new) * transpose(s.V);
    }
    // τ = U diag(2μ ε + λ tr ε) Uᵀ for the (possibly corrected) elastic state.
    let trn = eps_new.x + eps_new.y + eps_new.z;
    return scale_cols(s.U, 2.0 * m.mu * eps_new + vec3<f32>(m.lambda * trn)) * transpose(s.U);
}

/// Kirchhoff stress of an elastic state F (already on or inside the yield surface).
fn elastic_tau(F: mat3x3<f32>, m: Material) -> mat3x3<f32> {
    let s = svd3(F);
    let eps = hencky3(s.sig);
    let tr = eps.x + eps.y + eps.z;
    return scale_cols(s.U, 2.0 * m.mu * eps + vec3<f32>(m.lambda * tr)) * transpose(s.U);
}

// Quadratic B-spline weights, transposed: row k holds the 3 stencil weights along axis k,
// so loops index a vec3 component instead of a function-local array.
struct Weights {
    x: vec3<f32>,
    y: vec3<f32>,
    z: vec3<f32>,
};

fn weights(fx: vec3<f32>) -> Weights {
    let a = 1.5 - fx;
    let b = fx - 1.0;
    let c = fx - 0.5;
    let w0 = 0.5 * a * a;
    let w1 = 0.75 - b * b;
    let w2 = 0.5 * c * c;
    return Weights(vec3<f32>(w0.x, w1.x, w2.x), vec3<f32>(w0.y, w1.y, w2.y), vec3<f32>(w0.z, w1.z, w2.z));
}

/// Scatter a particle's mass and momentum (including the stress impulse) to the grid.
fn scatter(p: Particle3, tau: mat3x3<f32>) {
    let m = materials[p.material];
    let mass = p.vol0 * m.density;
    let xg = p.x * P.inv_dx;
    let base = vec3<i32>(floor(xg - 0.5));
    let fx = xg - vec3<f32>(base);
    let w = weights(fx);

    mark_block(base);

    let stress = (-P.dt * p.vol0 * 4.0 * P.inv_dx * P.inv_dx) * tau;
    let affine = stress + mass * unpack_mat3(p.c);
    let mv = mass * p.v;

    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            for (var gz = 0; gz < 3; gz++) {
                let node = base + vec3<i32>(gx, gy, gz);
                if !in_grid(node) {
                    continue;
                }
                let weight = w.x[gx] * w.y[gy] * w.z[gz];
                let dpos = (vec3<f32>(f32(gx), f32(gy), f32(gz)) - fx) * P.dx;
                let mom = weight * (mv + affine * dpos);
                let idx = node_index(vec3<u32>(node)) * 4u;
                atomicAdd(&grid_fixed[idx], to_fixed(mom.x));
                atomicAdd(&grid_fixed[idx + 1u], to_fixed(mom.y));
                atomicAdd(&grid_fixed[idx + 2u], to_fixed(mom.z));
                atomicAdd(&grid_fixed[idx + 3u], to_fixed(weight * mass));
            }
        }
    }
}

@compute @workgroup_size(PARTICLE_WG)
fn p2g(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= P.num_particles {
        return;
    }
    let p = particles[i];
    if p.material == DEAD {
        return;
    }
    scatter(p, elastic_tau(unpack_mat3(p.f), materials[p.material]));
}

var<workgroup> block_active: u32;
var<workgroup> neighbour_flags: array<u32, 8>;

// Dispatched as (blocks.x * blocks.y, blocks.z): one workgroup per 4×4×4 node block.
@compute @workgroup_size(64)
fn grid_update(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let nb = blocks();
    let b = vec3<u32>(wid.x % nb.x, wid.x / nb.x, wid.y);
    let bi = (b.z * nb.y + b.y) * nb.x + b.x;
    // Active if any particle's stencil base lies in this block or a lower neighbour: lanes 0–7
    // each check one of the 8 candidate blocks.
    if lid < 8u {
        let o = vec3<u32>(lid & 1u, (lid >> 1u) & 1u, (lid >> 2u) & 1u);
        var f = 0u;
        if all(b >= o) {
            let nbk = b - o;
            f = atomicLoad(&block_flags_prev[(nbk.z * nb.y + nbk.y) * nb.x + nbk.x]);
        }
        neighbour_flags[lid] = f;
    }
    if lid == 0u {
        // Clear this block's flag for the coming scatter (every block, active or not).
        atomicStore(&block_flags[bi], 0u);
    }
    workgroupBarrier();
    if lid == 0u {
        var any_flag = 0u;
        for (var c = 0u; c < 8u; c++) {
            any_flag |= neighbour_flags[c];
        }
        block_active = any_flag;
    }
    if workgroupUniformLoad(&block_active) == 0u {
        return;
    }
    let local = vec3<u32>(lid % BLOCK, (lid / BLOCK) % BLOCK, lid / (BLOCK * BLOCK));
    let ni = b * BLOCK + local;
    if any(ni >= P.grid) {
        return;
    }
    let n = node_index(ni);
    let mx = atomicExchange(&grid_fixed[n * 4u], 0);
    let my = atomicExchange(&grid_fixed[n * 4u + 1u], 0);
    let mz = atomicExchange(&grid_fixed[n * 4u + 2u], 0);
    let m = atomicExchange(&grid_fixed[n * 4u + 3u], 0);

    var v = vec3<f32>(0.0);
    if m > 0 {
        v = vec3<f32>(f32(mx), f32(my), f32(mz)) / f32(m);
        v = (v + vec3<f32>(0.0, P.dt * P.gravity, 0.0)) * P.damping;

        let pos = vec3<f32>(ni) * P.dx;
        if t3_sdf(P.terrain, pos) < 0.0 {
            let nrm = t3_normal(P.terrain, pos.x, pos.z);
            let vn = dot(v, nrm);
            if vn < 0.0 {
                let vt = v - vn * nrm;
                let vt_len = length(vt);
                v = vt * max(0.0, 1.0 - P.friction * (-vn) / max(vt_len, 1e-12));
            }
        }
        // Box walls (slip) on all six faces.
        for (var a = 0u; a < 3u; a++) {
            if ni[a] < 2u && v[a] < 0.0 { v[a] = 0.0; }
            if ni[a] + 3u > P.grid[a] && v[a] > 0.0 { v[a] = 0.0; }
        }
    }
    grid_v[n] = vec4<f32>(v, 0.0);
}

/// Gather grid velocities, advect, update F, plasticity and stress (one MLS-MPM G2P step).
/// Returns the new Kirchhoff stress for the next scatter.
fn gather_update(p: ptr<function, Particle3>) -> mat3x3<f32> {
    let xg = (*p).x * P.inv_dx;
    let base = vec3<i32>(floor(xg - 0.5));
    let fx = xg - vec3<f32>(base);
    let w = weights(fx);

    var new_v = vec3<f32>(0.0);
    var new_c = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            for (var gz = 0; gz < 3; gz++) {
                let node = base + vec3<i32>(gx, gy, gz);
                if !in_grid(node) {
                    continue;
                }
                let weight = w.x[gx] * w.y[gy] * w.z[gz];
                let dpos = (vec3<f32>(f32(gx), f32(gy), f32(gz)) - fx) * P.dx;
                let gv = grid_v[node_index(vec3<u32>(node))].xyz;
                new_v += weight * gv;
                // outer(gv, dpos): column j = gv * dpos[j]
                new_c += (4.0 * P.inv_dx * P.inv_dx * weight) * mat3x3<f32>(gv * dpos.x, gv * dpos.y, gv * dpos.z);
            }
        }
    }

    (*p).v = new_v;
    (*p).c = pack_mat3(new_c);
    (*p).x += P.dt * new_v;
    let lo = vec3<f32>(2.0 * P.dx);
    let hi = vec3<f32>(P.grid - vec3<u32>(3u)) * P.dx;
    (*p).x = clamp((*p).x, lo, hi);
    let identity = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    var f = (identity + P.dt * new_c) * unpack_mat3((*p).f);
    let tau = update_constitutive(p, &f, materials[(*p).material], P.plastic != 0u);
    (*p).f = pack_mat3(f);
    return tau;
}

/// Fused G2P + next substep's P2G: each particle is read and written once per substep.
@compute @workgroup_size(PARTICLE_WG)
fn g2p2g(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= P.num_particles {
        return;
    }
    var p = particles[i];
    if p.material == DEAD {
        return;
    }
    let tau = gather_update(&p);
    particles[i] = p;
    scatter(p, tau);
}

