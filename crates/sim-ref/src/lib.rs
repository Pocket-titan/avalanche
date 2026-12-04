//! CPU reference implementation of the 2D MLS-MPM solver in `sim-core/shaders/mpm.wgsl`.
//!
//! Same algorithm, f64 arithmetic, no fixed-point grid. Kept straightforward so that
//! it's easy to check against the paper and to diff against the WGSL.

use sim_model::{GRAVITY, Scene, Terrain};

type V2 = [f64; 2];
/// Row-major 2x2: [[m00, m01], [m10, m11]].
type M2 = [[f64; 2]; 2];

const I2: M2 = [[1.0, 0.0], [0.0, 1.0]];

fn add(a: M2, b: M2) -> M2 {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1]],
    ]
}
fn sub(a: M2, b: M2) -> M2 {
    [
        [a[0][0] - b[0][0], a[0][1] - b[0][1]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1]],
    ]
}
fn scale(a: M2, s: f64) -> M2 {
    [[a[0][0] * s, a[0][1] * s], [a[1][0] * s, a[1][1] * s]]
}
fn mul(a: M2, b: M2) -> M2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}
fn mulv(a: M2, v: V2) -> V2 {
    [
        a[0][0] * v[0] + a[0][1] * v[1],
        a[1][0] * v[0] + a[1][1] * v[1],
    ]
}
fn transpose(a: M2) -> M2 {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}
fn det(a: M2) -> f64 {
    a[0][0] * a[1][1] - a[0][1] * a[1][0]
}
fn outer(a: V2, b: V2) -> M2 {
    [[a[0] * b[0], a[0] * b[1]], [a[1] * b[0], a[1] * b[1]]]
}

/// Rotation of the 2x2 polar decomposition.
fn polar_r(f: M2) -> M2 {
    let theta = (f[1][0] - f[0][1]).atan2(f[0][0] + f[1][1]);
    let (s, c) = theta.sin_cos();
    [[c, -s], [s, c]]
}

fn weights(fx: f64) -> [f64; 3] {
    [
        0.5 * (1.5 - fx).powi(2),
        0.75 - (fx - 1.0).powi(2),
        0.5 * (fx - 0.5).powi(2),
    ]
}

#[derive(Debug, Clone, Copy)]
pub struct Particle {
    pub x: V2,
    pub v: V2,
    pub c: M2,
    pub f: M2,
    pub mass: f64,
    pub vol0: f64,
}

/// f64 versions of the terrain functions.
fn terrain_sdf_normal(t: &Terrain, p: V2) -> (f64, V2) {
    let (tan, x_toe, y_flat, blend) = (
        t.slope_tan as f64,
        t.x_toe as f64,
        t.y_flat as f64,
        t.blend as f64,
    );
    let a = y_flat + tan * (x_toe - p[0]);
    let h = (0.5 + 0.5 * (a - y_flat) / blend).clamp(0.0, 1.0);
    let height = y_flat + (a - y_flat) * h + blend * h * (1.0 - h);
    let s = -tan * h;
    let inv = 1.0 / (1.0 + s * s).sqrt();
    ((p[1] - height) * inv, [-s * inv, inv])
}

#[derive(Clone, Copy)]
struct Grid {
    w: usize,
    h: usize,
    dx: f64,
}

impl Grid {
    /// Visit the 3x3 stencil of a particle: (node index, weight, dpos in metres).
    fn stencil(&self, x: V2, mut visit: impl FnMut(usize, f64, V2)) {
        let inv_dx = 1.0 / self.dx;
        let xg = [x[0] * inv_dx, x[1] * inv_dx];
        let base = [(xg[0] - 0.5).floor() as i64, (xg[1] - 0.5).floor() as i64];
        let fx = [xg[0] - base[0] as f64, xg[1] - base[1] as f64];
        let (wx, wy) = (weights(fx[0]), weights(fx[1]));
        for gx in 0..3 {
            for gy in 0..3 {
                let (nx, ny) = (base[0] + gx, base[1] + gy);
                if nx < 0 || ny < 0 || nx >= self.w as i64 || ny >= self.h as i64 {
                    continue;
                }
                let dpos = [(gx as f64 - fx[0]) * self.dx, (gy as f64 - fx[1]) * self.dx];
                visit(
                    ny as usize * self.w + nx as usize,
                    wx[gx as usize] * wy[gy as usize],
                    dpos,
                );
            }
        }
    }
}

pub struct RefSolver {
    pub particles: Vec<Particle>,
    grid_w: usize,
    grid_h: usize,
    dx: f64,
    dt: f64,
    mu: f64,
    lambda: f64,
    friction: f64,
    terrain: Terrain,
    grid_m: Vec<f64>,
    grid_mv: Vec<V2>,
}

impl RefSolver {
    pub fn new(scene: &Scene) -> Self {
        let particles = scene
            .particles
            .iter()
            .map(|p| Particle {
                x: [p.x[0] as f64, p.x[1] as f64],
                v: [p.v[0] as f64, p.v[1] as f64],
                c: [[0.0; 2]; 2],
                f: I2,
                mass: p.mass as f64,
                vol0: p.vol0 as f64,
            })
            .collect();
        let (w, h) = (scene.grid[0] as usize, scene.grid[1] as usize);
        Self {
            particles,
            grid_w: w,
            grid_h: h,
            dx: scene.config.dx as f64,
            dt: scene.dt as f64,
            mu: scene.mu as f64,
            lambda: scene.lambda as f64,
            friction: scene.config.friction as f64,
            terrain: scene.terrain,
            grid_m: vec![0.0; w * h],
            grid_mv: vec![[0.0; 2]; w * h],
        }
    }

    fn grid(&self) -> Grid {
        Grid {
            w: self.grid_w,
            h: self.grid_h,
            dx: self.dx,
        }
    }

    pub fn step(&mut self) {
        let (dx, dt) = (self.dx, self.dt);
        let grid = self.grid();
        let inv_dx2 = 1.0 / (dx * dx);
        self.grid_m.fill(0.0);
        self.grid_mv.fill([0.0; 2]);

        // P2G
        for p in self.particles.clone() {
            let j = det(p.f);
            let r = polar_r(p.f);
            let vol = self.lambda * (j - 1.0) * j;
            let tau = add(
                scale(mul(sub(p.f, r), transpose(p.f)), 2.0 * self.mu),
                scale(I2, vol),
            );
            let affine = add(scale(tau, -dt * p.vol0 * 4.0 * inv_dx2), scale(p.c, p.mass));
            grid.stencil(p.x, |n, w, dpos| {
                let a = mulv(affine, dpos);
                self.grid_mv[n][0] += w * (p.mass * p.v[0] + a[0]);
                self.grid_mv[n][1] += w * (p.mass * p.v[1] + a[1]);
                self.grid_m[n] += w * p.mass;
            });
        }

        // Grid update
        for n in 0..self.grid_w * self.grid_h {
            let m = self.grid_m[n];
            if m <= 0.0 {
                self.grid_mv[n] = [0.0; 2];
                continue;
            }
            let mut v = [
                self.grid_mv[n][0] / m,
                self.grid_mv[n][1] / m - dt * GRAVITY as f64,
            ];
            let (ix, iy) = (n % self.grid_w, n / self.grid_w);
            let pos = [ix as f64 * dx, iy as f64 * dx];
            let (phi, nrm) = terrain_sdf_normal(&self.terrain, pos);
            if phi < 0.0 {
                let vn = v[0] * nrm[0] + v[1] * nrm[1];
                if vn < 0.0 {
                    let vt = [v[0] - vn * nrm[0], v[1] - vn * nrm[1]];
                    let len = (vt[0] * vt[0] + vt[1] * vt[1]).sqrt();
                    let k = (1.0 - self.friction * (-vn) / len.max(1e-12)).max(0.0);
                    v = [vt[0] * k, vt[1] * k];
                }
            }
            if ix < 2 && v[0] < 0.0 {
                v[0] = 0.0;
            }
            if ix + 3 > self.grid_w && v[0] > 0.0 {
                v[0] = 0.0;
            }
            if iy < 2 && v[1] < 0.0 {
                v[1] = 0.0;
            }
            if iy + 3 > self.grid_h && v[1] > 0.0 {
                v[1] = 0.0;
            }
            self.grid_mv[n] = v; // now holds velocity
        }

        // G2P
        let lo = 2.0 * dx;
        let hi = [(self.grid_w - 3) as f64 * dx, (self.grid_h - 3) as f64 * dx];
        for i in 0..self.particles.len() {
            let p = self.particles[i];
            let mut v = [0.0; 2];
            let mut c = [[0.0; 2]; 2];
            grid.stencil(p.x, |n, w, dpos| {
                let gv = self.grid_mv[n];
                v[0] += w * gv[0];
                v[1] += w * gv[1];
                c = add(c, scale(outer(gv, dpos), 4.0 * inv_dx2 * w));
            });
            let q = &mut self.particles[i];
            q.v = v;
            q.c = c;
            q.x = [
                (q.x[0] + dt * v[0]).clamp(lo, hi[0]),
                (q.x[1] + dt * v[1]).clamp(lo, hi[1]),
            ];
            q.f = mul(add(I2, scale(c, dt)), q.f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_model::SceneConfig;

    #[test]
    fn polar_r_recovers_rotation() {
        let (s, c) = 0.3f64.sin_cos();
        let rot = [[c, -s], [s, c]];
        let stretch = [[1.2, 0.1], [0.1, 0.9]];
        let r = polar_r(mul(rot, stretch));
        for i in 0..2 {
            for j in 0..2 {
                assert!((r[i][j] - rot[i][j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn mass_and_momentum_transfer_is_consistent() {
        // With zero stress and zero C, P2G must conserve mass and momentum exactly.
        let scene = Scene::build(SceneConfig {
            dx: 0.5,
            ..Default::default()
        });
        let mut s = RefSolver::new(&scene);
        for p in &mut s.particles {
            p.v = [1.0, -2.0];
        }
        let total_mass: f64 = s.particles.iter().map(|p| p.mass).sum();
        s.grid_m.fill(0.0);
        let mut grid_m = vec![0.0; s.grid_m.len()];
        let mut grid_mx = vec![0.0; s.grid_m.len()];
        for p in &s.particles {
            s.grid().stencil(p.x, |n, w, _| {
                grid_m[n] += w * p.mass;
                grid_mx[n] += w * p.mass * p.v[0];
            });
        }
        let gm: f64 = grid_m.iter().sum();
        let gmx: f64 = grid_mx.iter().sum();
        assert!((gm - total_mass).abs() < 1e-9 * total_mass);
        assert!((gmx - total_mass).abs() < 1e-9 * total_mass);
    }

    #[test]
    fn slab_slides_downhill() {
        // tan(38°) ≈ 0.78 > friction 0.2: the slab must accelerate down-slope.
        let scene = Scene::build(SceneConfig {
            dx: 0.5,
            ..Default::default()
        });
        let mut s = RefSolver::new(&scene);
        for _ in 0..200 {
            s.step();
        }
        let n = s.particles.len() as f64;
        let vx = s.particles.iter().map(|p| p.v[0]).sum::<f64>() / n;
        let vy = s.particles.iter().map(|p| p.v[1]).sum::<f64>() / n;
        assert!(vx > 0.0 && vy < 0.0, "mean v = ({vx}, {vy})");
        // Downhill speed should be in the ballpark of g(sinθ - μcosθ)t.
        let t = 200.0 * s.dt;
        let th = 38f64.to_radians();
        let expected = 9.81 * (th.sin() - 0.2 * th.cos()) * t;
        let speed = (vx * vx + vy * vy).sqrt();
        assert!(
            speed > 0.5 * expected && speed < 1.5 * expected,
            "speed {speed} vs {expected}"
        );
    }
}
