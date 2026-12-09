//! 3D CPU reference solver (f64), mirroring `sim-core/shaders/mpm3d.wgsl`.

use crate::StepControls;
use crate::constitutive::{MatConst, p0, project, yield_fn};
use sim_model::three::{Scene3, Terrain3};
use sim_model::{GRAVITY, material_id};

pub type V3 = [f64; 3];
/// Row-major 3x3.
pub type M3 = [[f64; 3]; 3];

pub const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn mul3(a: M3, b: M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

pub fn transpose3(a: M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[j][i];
        }
    }
    r
}

fn mulv3(a: M3, v: V3) -> V3 {
    [0, 1, 2].map(|i| a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2])
}

fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(a: V3) -> V3 {
    let l = dot3(a, a).sqrt().max(1e-30);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn col(m: M3, j: usize) -> V3 {
    [m[0][j], m[1][j], m[2][j]]
}

fn from_cols(c: [V3; 3]) -> M3 {
    [[c[0][0], c[1][0], c[2][0]], [c[0][1], c[1][1], c[2][1]], [c[0][2], c[1][2], c[2][2]]]
}

pub const JACOBI_SWEEPS: usize = 4;

/// One closed-form Jacobi rotation (c, s, t) zeroing a_pq (Numerical Recipes convention).
fn jacobi_rot(app: f64, aqq: f64, apq: f64) -> (f64, f64, f64) {
    if apq.abs() < 1e-30 {
        return (1.0, 0.0, 0.0);
    }
    let theta = (aqq - app) / (2.0 * apq);
    let t = if theta == 0.0 { 1.0 } else { theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt()) };
    let c = 1.0 / (t * t + 1.0).sqrt();
    (c, t * c, t)
}

/// Eigen-decomposition of a symmetric 3x3 matrix by cyclic Jacobi (fixed sweeps).
/// Returns (eigenvalues, eigenvectors as columns). Mirrors `svd3` in mpm3d.wgsl.
pub fn sym_eigen3(a: M3) -> (V3, M3) {
    let (mut a00, mut a11, mut a22) = (a[0][0], a[1][1], a[2][2]);
    let (mut a01, mut a02, mut a12) = (a[0][1], a[0][2], a[1][2]);
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; // columns
    let rot = |v: &mut [V3; 3], p: usize, q: usize, c: f64, s: f64| {
        let (vp, vq) = (v[p], v[q]);
        v[p] = [0, 1, 2].map(|k| c * vp[k] - s * vq[k]);
        v[q] = [0, 1, 2].map(|k| s * vp[k] + c * vq[k]);
    };
    for _ in 0..JACOBI_SWEEPS {
        let (c, s, t) = jacobi_rot(a00, a11, a01);
        a00 -= t * a01;
        a11 += t * a01;
        a01 = 0.0;
        (a02, a12) = (c * a02 - s * a12, s * a02 + c * a12);
        rot(&mut v, 0, 1, c, s);

        let (c, s, t) = jacobi_rot(a00, a22, a02);
        a00 -= t * a02;
        a22 += t * a02;
        a02 = 0.0;
        (a01, a12) = (c * a01 - s * a12, s * a01 + c * a12);
        rot(&mut v, 0, 2, c, s);

        let (c, s, t) = jacobi_rot(a11, a22, a12);
        a11 -= t * a12;
        a22 += t * a12;
        a12 = 0.0;
        (a01, a02) = (c * a01 - s * a02, s * a01 + c * a02);
        rot(&mut v, 1, 2, c, s);
    }
    ([a00, a11, a22], from_cols(v))
}

/// SVD F = U diag(sig) Vᵀ with U, V rotations; sig[2] < 0 encodes det(F) < 0.
pub fn svd3(f: M3) -> (M3, V3, M3) {
    let (lam, v) = sym_eigen3(mul3(transpose3(f), f));
    // Sort eigenpairs descending.
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| lam[b].total_cmp(&lam[a]));
    let mut vc = [col(v, idx[0]), col(v, idx[1]), col(v, idx[2])];
    if dot3(cross3(vc[0], vc[1]), vc[2]) < 0.0 {
        vc[2] = [-vc[2][0], -vc[2][1], -vc[2][2]];
    }
    let s0 = lam[idx[0]].max(0.0).sqrt();
    let s1 = lam[idx[1]].max(0.0).sqrt();
    // U from F·v, orthonormalised; u2 completes a right-handed frame.
    let u0 = if s0 > 1e-12 { normalize3(mulv3(f, vc[0])) } else { [1.0, 0.0, 0.0] };
    let fv1 = mulv3(f, vc[1]);
    let mut u1 = [fv1[0] - dot3(fv1, u0) * u0[0], fv1[1] - dot3(fv1, u0) * u0[1], fv1[2] - dot3(fv1, u0) * u0[2]];
    if s1 <= 1e-12 || dot3(u1, u1) < 1e-24 {
        // Any unit vector orthogonal to u0.
        let a = if u0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        u1 = cross3(u0, a);
    }
    let u1 = normalize3(u1);
    let u2 = cross3(u0, u1);
    // Singular values as projections onto the U frame; the last one is signed (inversion).
    let s1 = dot3(u1, fv1);
    let s2 = dot3(u2, mulv3(f, vc[2]));
    (from_cols([u0, u1, u2]), [s0, s1, s2], from_cols(vc))
}

const SIG_MIN: f64 = 0.05;
const SIG_MAX: f64 = 20.0;

fn hencky3(sig: V3) -> V3 {
    sig.map(|s| s.abs().clamp(SIG_MIN, SIG_MAX).ln())
}

/// U diag(d) Uᵀ
fn sym_from_principal3(u: M3, d: V3) -> M3 {
    let ud = [
        [u[0][0] * d[0], u[0][1] * d[1], u[0][2] * d[2]],
        [u[1][0] * d[0], u[1][1] * d[1], u[1][2] * d[2]],
        [u[2][0] * d[0], u[2][1] * d[1], u[2][2] * d[2]],
    ];
    mul3(ud, transpose3(u))
}

pub fn kirchhoff3(f: M3, mat: &MatConst) -> M3 {
    let (u, sig, _) = svd3(f);
    let eps = hencky3(sig);
    let tr = eps[0] + eps[1] + eps[2];
    sym_from_principal3(u, eps.map(|e| 2.0 * mat.mu * e + mat.lambda * tr))
}

/// Rate-weakening debris friction (see `debris_m` in mpm3d.wgsl): the residual Drucker–Prager
/// slope at rest, falling towards `m_dyn` as the shear rate of the velocity gradient grows.
pub fn debris_m(m_res: f64, grad_v: M3, m_dyn: f64, rate_scale: f64) -> f64 {
    let mut dd = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            let d = 0.5 * (grad_v[a][b] + grad_v[b][a]);
            dd += d * d;
        }
    }
    let rate = (2.0 * dd).sqrt();
    let m_dyn = m_dyn.min(m_res);
    m_dyn + (m_res - m_dyn) / (1.0 + rate / rate_scale)
}

/// 3D return mapping: cohesive Cam-Clay with damage, then Drucker–Prager `q ≤ m_res (p + c)`
/// when granular, with slope `m_res` (the residual slope, or `debris_m` of it) and debris
/// cohesion `c` (Pa).
pub fn return_map3(f: M3, alpha: &mut f64, damage: &mut f64, mat: &MatConst, m_res: f64, c: f64) -> M3 {
    let (u, sig, v) = svd3(f);
    let eps = hencky3(sig);
    let tr = eps[0] + eps[1] + eps[2];
    let p = -mat.kappa * tr;
    let dev = eps.map(|e| e - tr / 3.0);
    let dev_norm = dot3(dev, dev).sqrt();
    let q = 1.5f64.sqrt() * 2.0 * mat.mu * dev_norm;

    let eps_new = if *damage >= 1.0 {
        if p <= -c {
            [c / (3.0 * mat.kappa); 3]
        } else if q > m_res * (p + c) {
            let k = m_res * (p + c) / q;
            dev.map(|d| d * k + tr / 3.0)
        } else {
            return f;
        }
    } else {
        let pz = p0(*alpha, mat) * (1.0 - *damage);
        if yield_fn(p, q, pz, mat) <= 0.0 {
            return f;
        }
        let (p_new, q_new) = project(p, q, pz, mat);
        let tr_new = -p_new / mat.kappa;
        let k = if dev_norm > 1e-12 { q_new / q } else { 0.0 };
        let e = dev.map(|d| d * k + tr_new / 3.0);
        let dp = ((eps[0] - e[0]).powi(2) + (eps[1] - e[1]).powi(2) + (eps[2] - e[2]).powi(2)).sqrt();
        *damage = (*damage + dp / mat.soften).min(1.0);
        e
    };
    *alpha += tr - (eps_new[0] + eps_new[1] + eps_new[2]);

    let mut s = eps_new.map(f64::exp);
    if sig[2] < 0.0 {
        s[2] = -s[2];
    }
    mul3(sym_scale_cols(u, s), transpose3(v))
}

fn sym_scale_cols(u: M3, s: V3) -> M3 {
    [
        [u[0][0] * s[0], u[0][1] * s[1], u[0][2] * s[2]],
        [u[1][0] * s[0], u[1][1] * s[1], u[1][2] * s[2]],
        [u[2][0] * s[0], u[2][1] * s[1], u[2][2] * s[2]],
    ]
}

#[derive(Debug, Clone, Copy)]
pub struct Particle3 {
    pub x: V3,
    pub v: V3,
    pub c: M3,
    pub f: M3,
    pub vol0: f64,
    pub material: u32,
    pub alpha: f64,
    pub damage: f64,
}

fn terrain_sdf_normal3(t: &Terrain3, p: V3) -> (f64, V3) {
    // f32 terrain functions are exact enough for the reference; promote the results.
    let pf = [p[0] as f32, p[1] as f32, p[2] as f32];
    let n = t.normal(pf[0], pf[2]);
    (t.sdf(pf) as f64, [n[0] as f64, n[1] as f64, n[2] as f64])
}

fn weights(fx: f64) -> [f64; 3] {
    [0.5 * (1.5 - fx).powi(2), 0.75 - (fx - 1.0).powi(2), 0.5 * (fx - 0.5).powi(2)]
}

pub struct RefSolver3 {
    pub particles: Vec<Particle3>,
    grid: [usize; 3],
    dx: f64,
    pub dt: f64,
    mats: Vec<MatConst>,
    friction: f64,
    debris_m_dyn: f64,
    debris_rate: f64,
    /// Debris cohesion per material (Pa): zero for weak layers.
    debris_cohesion: Vec<f64>,
    terrain: Terrain3,
    grid_m: Vec<f64>,
    grid_mv: Vec<V3>,
}

impl RefSolver3 {
    pub fn new(scene: &Scene3) -> Self {
        let particles = scene
            .particles
            .iter()
            .map(|p| Particle3 {
                x: p.x.map(|c| c as f64),
                v: [0.0; 3],
                c: [[0.0; 3]; 3],
                f: I3,
                vol0: p.vol0 as f64,
                material: p.material,
                alpha: p.alpha as f64,
                damage: 0.0,
            })
            .collect();
        let grid = scene.grid.map(|g| g as usize);
        let n = grid[0] * grid[1] * grid[2];
        Self {
            particles,
            grid,
            dx: scene.config.dx as f64,
            dt: scene.dt as f64,
            mats: scene.config.materials().iter().map(MatConst::from3).collect(),
            friction: scene.config.ground_friction as f64,
            debris_m_dyn: 3f64.sqrt() * (scene.config.debris_dyn_deg() as f64).to_radians().sin(),
            debris_rate: scene.config.debris_weakening_rate as f64,
            debris_cohesion: scene
                .config
                .layers
                .roles()
                .iter()
                .map(|r| if *r == sim_model::Role::Weak { 0.0 } else { scene.config.debris_cohesion() as f64 })
                .collect(),
            terrain: scene.terrain.clone(),
            grid_m: vec![0.0; n],
            grid_mv: vec![[0.0; 3]; n],
        }
    }

    fn stencil(grid: [usize; 3], dx: f64, x: V3, mut visit: impl FnMut(usize, f64, V3)) {
        let inv_dx = 1.0 / dx;
        let xg = x.map(|c| c * inv_dx);
        let base = xg.map(|c| (c - 0.5).floor() as i64);
        let fx = [xg[0] - base[0] as f64, xg[1] - base[1] as f64, xg[2] - base[2] as f64];
        let w = fx.map(weights);
        for gx in 0..3i64 {
            for gy in 0..3i64 {
                for gz in 0..3i64 {
                    let n = [base[0] + gx, base[1] + gy, base[2] + gz];
                    if (0..3).any(|a| n[a] < 0 || n[a] >= grid[a] as i64) {
                        continue;
                    }
                    let dpos = [(gx as f64 - fx[0]) * dx, (gy as f64 - fx[1]) * dx, (gz as f64 - fx[2]) * dx];
                    let idx = (n[2] as usize * grid[1] + n[1] as usize) * grid[0] + n[0] as usize;
                    visit(idx, w[0][gx as usize] * w[1][gy as usize] * w[2][gz as usize], dpos);
                }
            }
        }
    }

    pub fn step_with(&mut self, ctl: StepControls) {
        let (dx, dt, grid) = (self.dx, self.dt, self.grid);
        let inv_dx2 = 1.0 / (dx * dx);
        self.grid_m.fill(0.0);
        self.grid_mv.fill([0.0; 3]);

        for p in &self.particles {
            if p.material == material_id::DEAD {
                continue;
            }
            let mat = self.mats[p.material as usize];
            let mass = p.vol0 * mat.density;
            let tau = kirchhoff3(p.f, &mat);
            let mut affine = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    affine[i][j] = -dt * p.vol0 * 4.0 * inv_dx2 * tau[i][j] + mass * p.c[i][j];
                }
            }
            let (gm, gmv) = (&mut self.grid_m, &mut self.grid_mv);
            Self::stencil(grid, dx, p.x, |n, w, dpos| {
                let a = mulv3(affine, dpos);
                for k in 0..3 {
                    gmv[n][k] += w * (mass * p.v[k] + a[k]);
                }
                gm[n] += w * mass;
            });
        }

        for n in 0..self.grid_m.len() {
            let m = self.grid_m[n];
            if m <= 0.0 {
                self.grid_mv[n] = [0.0; 3];
                continue;
            }
            let g = dt * GRAVITY as f64 * ctl.gravity_scale;
            let mv = self.grid_mv[n];
            let mut v = [mv[0] / m * ctl.damping, (mv[1] / m - g) * ctl.damping, mv[2] / m * ctl.damping];
            let ix = n % grid[0];
            let iy = (n / grid[0]) % grid[1];
            let iz = n / (grid[0] * grid[1]);
            let pos = [ix as f64 * dx, iy as f64 * dx, iz as f64 * dx];
            let (phi, nrm) = terrain_sdf_normal3(&self.terrain, pos);
            if phi < 0.0 {
                let vn = dot3(v, nrm);
                if vn < 0.0 {
                    let vt = [v[0] - vn * nrm[0], v[1] - vn * nrm[1], v[2] - vn * nrm[2]];
                    let len = dot3(vt, vt).sqrt();
                    let k = (1.0 - self.friction * (-vn) / len.max(1e-12)).max(0.0);
                    v = vt.map(|c| c * k);
                }
            }
            for (a, i) in [ix, iy, iz].into_iter().enumerate() {
                if i < 2 && v[a] < 0.0 {
                    v[a] = 0.0;
                }
                if i + 3 > grid[a] && v[a] > 0.0 {
                    v[a] = 0.0;
                }
            }
            self.grid_mv[n] = v;
        }

        let lo = 2.0 * dx;
        let hi = [0, 1, 2].map(|a| (grid[a] - 3) as f64 * dx);
        for i in 0..self.particles.len() {
            let p = self.particles[i];
            if p.material == material_id::DEAD {
                continue;
            }
            let mut v = [0.0; 3];
            let mut c = [[0.0; 3]; 3];
            let gv = &self.grid_mv;
            Self::stencil(grid, dx, p.x, |n, w, dpos| {
                for a in 0..3 {
                    v[a] += w * gv[n][a];
                    for b in 0..3 {
                        c[a][b] += 4.0 * inv_dx2 * w * gv[n][a] * dpos[b];
                    }
                }
            });
            let q = &mut self.particles[i];
            q.v = v;
            q.c = c;
            for a in 0..3 {
                q.x[a] = (q.x[a] + dt * v[a]).clamp(lo, hi[a]);
            }
            let mut fp = I3;
            for a in 0..3 {
                for b in 0..3 {
                    fp[a][b] += dt * c[a][b];
                }
            }
            q.f = mul3(fp, q.f);
            if ctl.plastic {
                let mat = &self.mats[q.material as usize];
                let m_res = debris_m(mat.m_res, c, self.debris_m_dyn, self.debris_rate);
                q.f = return_map3(
                    q.f,
                    &mut q.alpha,
                    &mut q.damage,
                    mat,
                    m_res,
                    self.debris_cohesion[q.material as usize],
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: M3, b: M3, tol: f64) -> bool {
        (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() < tol))
    }

    #[test]
    fn svd3_reconstructs_and_is_proper() {
        let cases: [M3; 5] = [
            [[1.2, 0.3, 0.0], [-0.1, 0.8, 0.2], [0.05, 0.0, 1.1]],
            I3,
            [[0.9, 0.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 1.3]],
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.2, 0.1], [0.3, -0.5, 0.0], [0.0, 0.1, 0.8]], // det < 0
        ];
        for f in cases {
            let (u, s, v) = svd3(f);
            let r = mul3(sym_scale_cols(u, s), transpose3(v));
            assert!(close(r, f, 1e-9), "{f:?} -> {r:?} (sig {s:?})");
            assert!(close(mul3(u, transpose3(u)), I3, 1e-9) && close(mul3(v, transpose3(v)), I3, 1e-9));
        }
    }

    #[test]
    fn return_map3_ends_on_yield_surface() {
        let mat = MatConst::from3(&sim_model::presets::WEAK);
        let alpha0 = sim_model::presets::WEAK.alpha0_3() as f64;
        for f in [
            [[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.07, 0.0, 0.0], [0.0, 1.07, 0.0], [0.0, 0.0, 1.07]],
        ] {
            let (mut a, mut d) = (alpha0, 0.0);
            let fe = return_map3(f, &mut a, &mut d, &mat, mat.m_res, 0.0);
            let (_, sig, _) = svd3(fe);
            let eps = hencky3(sig);
            let tr = eps[0] + eps[1] + eps[2];
            let dev = eps.map(|e| e - tr / 3.0);
            let (p, q) = (-mat.kappa * tr, 1.5f64.sqrt() * 2.0 * mat.mu * dot3(dev, dev).sqrt());
            let pz = p0(alpha0, &mat) * (1.0 - 0.0);
            // Damage changes after projection; check against the strength used for it.
            assert!(yield_fn(p, q, pz, &mat).abs() < 1e-6 * pz * pz, "F={f:?}");
        }
    }
}
