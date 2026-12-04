// 3D MLS-MPM with the snow model (Hencky + cohesive Cam-Clay + damage → Drucker–Prager).
// Mirrors sim-ref/src/three.rs. Same structure as the 2D mpm.wgsl:
// p2g (fixed-point atomics, marks active blocks) → grid_update (per 4×4×4 block) → g2p.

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
    terrain: Terrain3,
};

@group(0) @binding(0) var<uniform> P: SimParams3;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle3>;
// 4 per node: momentum x, y, z, mass.
@group(0) @binding(2) var<storage, read_write> grid_fixed: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> grid_v: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> materials: array<Material>;
@group(0) @binding(5) var<storage, read_write> block_flags: array<atomic<u32>>;

const BLOCK: u32 = 4u; // 4×4×4 = 64 nodes = one grid_update workgroup
const SIG_MIN: f32 = 0.05;
const SIG_MAX: f32 = 20.0;
const JACOBI_SWEEPS: u32 = 6u;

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

fn mark_block(n: vec3<i32>) {
    if in_grid(n) {
        let b = vec3<u32>(n) / BLOCK;
        let nb = blocks();
        let i = (b.z * nb.y + b.y) * nb.x + b.x;
        if atomicLoad(&block_flags[i]) == 0u {
            atomicStore(&block_flags[i], 1u);
        }
    }
}

// ---- 3x3 SVD via Jacobi eigen-decomposition of FᵀF (mirrors sim-ref svd3) ----

struct Svd3 {
    U: mat3x3<f32>,
    sig: vec3<f32>,   // sig.z < 0 encodes det(F) < 0
    V: mat3x3<f32>,
};

fn svd3(F: mat3x3<f32>) -> Svd3 {
    let A = transpose(F) * F;
    // Row-major working copies (a[i][j] = A[j][i], symmetric anyway).
    var a: array<array<f32, 3>, 3>;
    var v: array<array<f32, 3>, 3>;
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            a[i][j] = A[j][i];
            v[i][j] = select(0.0, 1.0, i == j);
        }
    }
    var ps = array<u32, 3>(0u, 0u, 1u);
    var qs = array<u32, 3>(1u, 2u, 2u);
    for (var sweep = 0u; sweep < JACOBI_SWEEPS; sweep++) {
        for (var k = 0u; k < 3u; k++) {
            let p = ps[k];
            let q = qs[k];
            let apq = a[p][q];
            if abs(apq) < 1e-30 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
            var t = sign(theta) / (abs(theta) + sqrt(theta * theta + 1.0));
            if theta == 0.0 {
                t = 1.0;
            }
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            // A ← A J
            for (var r = 0u; r < 3u; r++) {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[r][q] = s * arp + c * arq;
            }
            // A ← Jᵀ A
            for (var r = 0u; r < 3u; r++) {
                let apr = a[p][r];
                let aqr = a[q][r];
                a[p][r] = c * apr - s * aqr;
                a[q][r] = s * apr + c * aqr;
            }
            // V ← V J
            for (var r = 0u; r < 3u; r++) {
                let vrp = v[r][p];
                let vrq = v[r][q];
                v[r][p] = c * vrp - s * vrq;
                v[r][q] = s * vrp + c * vrq;
            }
        }
    }
    // Eigenpairs, sorted descending.
    var lam = vec3<f32>(a[0][0], a[1][1], a[2][2]);
    var c0 = vec3<f32>(v[0][0], v[1][0], v[2][0]);
    var c1 = vec3<f32>(v[0][1], v[1][1], v[2][1]);
    var c2 = vec3<f32>(v[0][2], v[1][2], v[2][2]);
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

fn kirchhoff3(F: mat3x3<f32>, m: Material) -> mat3x3<f32> {
    let s = svd3(F);
    let eps = hencky3(s.sig);
    let tr = eps.x + eps.y + eps.z;
    return scale_cols(s.U, 2.0 * m.mu * eps + vec3<f32>(m.lambda * tr)) * transpose(s.U);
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

fn return_map3(p: ptr<function, Particle3>, m: Material) {
    let s = svd3((*p).F);
    let eps = hencky3(s.sig);
    let tr = eps.x + eps.y + eps.z;
    let pressure = -m.kappa * tr;
    let dev = eps - vec3<f32>(tr / 3.0);
    let dev_norm = length(dev);
    let q = sqrt(1.5) * 2.0 * m.mu * dev_norm;

    var eps_new: vec3<f32>;
    if (*p).damage >= 1.0 {
        if pressure <= 0.0 {
            eps_new = vec3<f32>(0.0);
        } else if q > m.m_res * pressure {
            eps_new = dev * (m.m_res * pressure / q) + vec3<f32>(tr / 3.0);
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
        eps_new = dev * k + vec3<f32>(tr_new / 3.0);
        (*p).damage = min((*p).damage + length(eps - eps_new) / m.soften, 1.0);
    }
    (*p).alpha += tr - (eps_new.x + eps_new.y + eps_new.z);

    var sig_new = exp(eps_new);
    if s.sig.z < 0.0 {
        sig_new.z = -sig_new.z;
    }
    (*p).F = scale_cols(s.U, sig_new) * transpose(s.V);
}

fn weights(fx: vec3<f32>) -> array<vec3<f32>, 3> {
    let a = 1.5 - fx;
    let b = fx - 1.0;
    let c = fx - 0.5;
    return array<vec3<f32>, 3>(0.5 * a * a, 0.75 - b * b, 0.5 * c * c);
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
    let base = vec3<i32>(floor(xg - 0.5));
    let fx = xg - vec3<f32>(base);
    var w = weights(fx);

    // The 3×3×3 stencil spans at most 2×2×2 blocks.
    for (var c = 0; c < 8; c++) {
        mark_block(base + 2 * vec3<i32>(c & 1, (c >> 1) & 1, (c >> 2) & 1));
    }

    let stress = (-P.dt * p.vol0 * 4.0 * P.inv_dx * P.inv_dx) * kirchhoff3(p.F, m);
    let affine = stress + mass * p.C;
    let mv = mass * p.v;

    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            for (var gz = 0; gz < 3; gz++) {
                let node = base + vec3<i32>(gx, gy, gz);
                if !in_grid(node) {
                    continue;
                }
                let weight = w[gx].x * w[gy].y * w[gz].z;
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

var<workgroup> block_active: u32;

// Dispatched as (blocks.x * blocks.y, blocks.z): one workgroup per 4×4×4 node block.
@compute @workgroup_size(64)
fn grid_update(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let nb = blocks();
    let b = vec3<u32>(wid.x % nb.x, wid.x / nb.x, wid.y);
    let bi = (b.z * nb.y + b.y) * nb.x + b.x;
    if lid == 0u {
        block_active = atomicLoad(&block_flags[bi]);
    }
    if workgroupUniformLoad(&block_active) == 0u {
        return;
    }
    if lid == 0u {
        atomicStore(&block_flags[bi], 0u);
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
    let base = vec3<i32>(floor(xg - 0.5));
    let fx = xg - vec3<f32>(base);
    var w = weights(fx);

    var new_v = vec3<f32>(0.0);
    var new_c = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            for (var gz = 0; gz < 3; gz++) {
                let node = base + vec3<i32>(gx, gy, gz);
                if !in_grid(node) {
                    continue;
                }
                let weight = w[gx].x * w[gy].y * w[gz].z;
                let dpos = (vec3<f32>(f32(gx), f32(gy), f32(gz)) - fx) * P.dx;
                let gv = grid_v[node_index(vec3<u32>(node))].xyz;
                new_v += weight * gv;
                // outer(gv, dpos): column j = gv * dpos[j]
                new_c += (4.0 * P.inv_dx * P.inv_dx * weight) * mat3x3<f32>(gv * dpos.x, gv * dpos.y, gv * dpos.z);
            }
        }
    }

    p.v = new_v;
    p.C = new_c;
    p.x += P.dt * new_v;
    let lo = vec3<f32>(2.0 * P.dx);
    let hi = vec3<f32>(P.grid - vec3<u32>(3u)) * P.dx;
    p.x = clamp(p.x, lo, hi);
    let identity = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    p.F = (identity + P.dt * new_c) * p.F;
    if P.plastic != 0u {
        return_map3(&p, materials[p.material]);
    }
    particles[i] = p;
}
