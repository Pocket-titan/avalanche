//! CPU reference implementation of the 2D MLS-MPM solver in `sim-core/shaders/mpm.wgsl`.
//!
//! Same algorithm, f64 arithmetic, no fixed-point grid. Kept straightforward so that
//! it's easy to check against the papers and to diff against the WGSL.

pub mod constitutive;
pub mod three;

use constitutive::MatConst;
use sim_model::{GRAVITY, Scene, Terrain, material_id};

pub type V2 = [f64; 2];
/// Row-major 2x2: [[m00, m01], [m10, m11]].
pub type M2 = [[f64; 2]; 2];

const I2: M2 = [[1.0, 0.0], [0.0, 1.0]];

fn add(a: M2, b: M2) -> M2 {
    [[a[0][0] + b[0][0], a[0][1] + b[0][1]], [a[1][0] + b[1][0], a[1][1] + b[1][1]]]
}
fn scale(a: M2, s: f64) -> M2 {
    [[a[0][0] * s, a[0][1] * s], [a[1][0] * s, a[1][1] * s]]
}
pub fn mul(a: M2, b: M2) -> M2 {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}
fn mulv(a: M2, v: V2) -> V2 {
    [a[0][0] * v[0] + a[0][1] * v[1], a[1][0] * v[0] + a[1][1] * v[1]]
}
fn outer(a: V2, b: V2) -> M2 {
    [[a[0] * b[0], a[0] * b[1]], [a[1] * b[0], a[1] * b[1]]]
}

fn weights(fx: f64) -> [f64; 3] {
    [0.5 * (1.5 - fx).powi(2), 0.75 - (fx - 1.0).powi(2), 0.5 * (fx - 0.5).powi(2)]
}

#[derive(Debug, Clone, Copy)]
pub struct Particle {
    pub x: V2,
    pub v: V2,
    pub c: M2,
    pub f: M2,
    pub vol0: f64,
    pub material: u32,
    pub alpha: f64,
    pub damage: f64,
}

/// Per-step controls (mirrors the dynamic part of the GPU `SimParams`).
#[derive(Debug, Clone, Copy)]
pub struct StepControls {
    /// Fraction of full gravity (ramped during settling).
    pub gravity_scale: f64,
    /// Grid velocity multiplier per substep (1 = no damping).
    pub damping: f64,
    pub plastic: bool,
}

impl StepControls {
    pub fn from_controls(c: sim_model::Controls, dt: f64) -> Self {
        Self {
            gravity_scale: c.gravity_scale as f64,
            damping: (-(c.damping_rate as f64) * dt).exp(),
            plastic: c.plastic,
        }
    }
}

impl Default for StepControls {
    fn default() -> Self {
        Self { gravity_scale: 1.0, damping: 1.0, plastic: true }
    }
}

/// f64 versions of the terrain functions.
fn terrain_sdf_normal(t: &Terrain, p: V2) -> (f64, V2) {
    let (tan, x_toe, y_flat, blend) = (t.slope_tan as f64, t.x_toe as f64, t.y_flat as f64, t.blend as f64);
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
                visit(ny as usize * self.w + nx as usize, wx[gx as usize] * wy[gy as usize], dpos);
            }
        }
    }
}

pub struct RefSolver {
    pub particles: Vec<Particle>,
    grid_w: usize,
    grid_h: usize,
    dx: f64,
    pub dt: f64,
    mats: Vec<MatConst>,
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
                vol0: p.vol0 as f64,
                material: p.material,
                alpha: p.alpha as f64,
                damage: 0.0,
            })
            .collect();
        let (w, h) = (scene.grid[0] as usize, scene.grid[1] as usize);
        Self {
            particles,
            grid_w: w,
            grid_h: h,
            dx: scene.config.dx as f64,
            dt: scene.dt as f64,
            mats: scene.config.layers.iter().map(|l| MatConst::from(&l.material)).collect(),
            friction: scene.config.ground_friction as f64,
            terrain: scene.terrain,
            grid_m: vec![0.0; w * h],
            grid_mv: vec![[0.0; 2]; w * h],
        }
    }

    /// Remove particles (mark DEAD) within `radius` of segment a–b whose material bit is in `mask`.
    pub fn cut(&mut self, a: [f32; 2], b: [f32; 2], radius: f32, mask: u32) {
        let (a, b) = ([a[0] as f64, a[1] as f64], [b[0] as f64, b[1] as f64]);
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len2 = (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-12);
        for p in &mut self.particles {
            if p.material == material_id::DEAD || mask & (1 << p.material) == 0 {
                continue;
            }
            let t = (((p.x[0] - a[0]) * ab[0] + (p.x[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0);
            let d = ((p.x[0] - a[0] - t * ab[0]).powi(2) + (p.x[1] - a[1] - t * ab[1]).powi(2)).sqrt();
            if d <= radius as f64 {
                p.material = material_id::DEAD;
            }
        }
    }

    fn grid(&self) -> Grid {
        Grid { w: self.grid_w, h: self.grid_h, dx: self.dx }
    }

    pub fn step(&mut self) {
        self.step_with(StepControls::default());
    }

    pub fn step_with(&mut self, ctl: StepControls) {
        let (dx, dt) = (self.dx, self.dt);
        let grid = self.grid();
        let inv_dx2 = 1.0 / (dx * dx);
        self.grid_m.fill(0.0);
        self.grid_mv.fill([0.0; 2]);

        // P2G
        for p in self.particles.clone() {
            if p.material == material_id::DEAD {
                continue;
            }
            let mat = self.mats[p.material as usize];
            let mass = p.vol0 * mat.density;
            let tau = constitutive::kirchhoff(p.f, &mat);
            let affine = add(scale(tau, -dt * p.vol0 * 4.0 * inv_dx2), scale(p.c, mass));
            grid.stencil(p.x, |n, w, dpos| {
                let a = mulv(affine, dpos);
                self.grid_mv[n][0] += w * (mass * p.v[0] + a[0]);
                self.grid_mv[n][1] += w * (mass * p.v[1] + a[1]);
                self.grid_m[n] += w * mass;
            });
        }

        // Grid update
        for n in 0..self.grid_w * self.grid_h {
            let m = self.grid_m[n];
            if m <= 0.0 {
                self.grid_mv[n] = [0.0; 2];
                continue;
            }
            let g = dt * GRAVITY as f64 * ctl.gravity_scale;
            let mut v = [self.grid_mv[n][0] / m * ctl.damping, (self.grid_mv[n][1] / m - g) * ctl.damping];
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
            if p.material == material_id::DEAD {
                continue;
            }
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
            q.x = [(q.x[0] + dt * v[0]).clamp(lo, hi[0]), (q.x[1] + dt * v[1]).clamp(lo, hi[1])];
            q.f = mul(add(I2, scale(c, dt)), q.f);
            if ctl.plastic {
                let mat = &self.mats[q.material as usize];
                q.f = constitutive::return_map(q.f, &mut q.alpha, &mut q.damage, mat);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_model::SceneConfig;

    fn scene(dx: f32) -> Scene {
        Scene::build(SceneConfig { dx, ..Default::default() })
    }

    #[test]
    fn mass_and_momentum_transfer_is_consistent() {
        // With zero stress and zero C, P2G must conserve mass and momentum exactly.
        let s = RefSolver::new(&scene(0.5));
        let mass = |p: &Particle| p.vol0 * s.mats[p.material as usize].density;
        let total_mass: f64 = s.particles.iter().map(mass).sum();
        let mut grid_m = vec![0.0; s.grid_m.len()];
        let mut grid_mx = vec![0.0; s.grid_m.len()];
        for p in &s.particles {
            s.grid().stencil(p.x, |n, w, _| {
                grid_m[n] += w * mass(p);
                grid_mx[n] += w * mass(p) * 1.5;
            });
        }
        let gm: f64 = grid_m.iter().sum();
        let gmx: f64 = grid_mx.iter().sum();
        assert!((gm - total_mass).abs() < 1e-9 * total_mass);
        assert!((gmx - 1.5 * total_mass).abs() < 1e-9 * total_mass);
    }

    #[test]
    fn settling_reaches_rest() {
        // Gravity ramp + damping, elastic only: the snowpack must come to rest.
        let sc = scene(0.25);
        let mut s = RefSolver::new(&sc);
        let steps = (sc.config.settle_time as f64 / s.dt) as usize;
        for k in 0..steps {
            let c = sc.config.controls_at(k as f32 * sc.dt);
            s.step_with(StepControls::from_controls(c, s.dt));
        }
        let mut speeds: Vec<f64> = s.particles.iter().map(|p| (p.v[0].powi(2) + p.v[1].powi(2)).sqrt()).collect();
        speeds.sort_by(f64::total_cmp);
        let p99 = speeds[speeds.len() * 99 / 100];
        let vmax = *speeds.last().unwrap();
        // The free edge at the top-left wall rings a little longer than the bulk.
        assert!(p99 < 0.05 && vmax < 0.2, "after settling: p99 {p99}, max {vmax}");
    }

    #[test]
    fn dead_particles_are_ignored() {
        let mut s = RefSolver::new(&scene(0.5));
        let before = s.particles[0];
        s.particles[0].material = material_id::DEAD;
        s.step();
        assert_eq!(s.particles[0].x, before.x);
    }
}
