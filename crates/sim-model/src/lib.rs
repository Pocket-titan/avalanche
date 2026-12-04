//! Scene description shared by the GPU solver and the CPU reference solver.
//!
//! Units: metres, seconds, kilograms, pascals. 2D, y up.
//! The terrain functions here are mirrored exactly in `sim-core/shaders/common.wgsl`;
//! keep the two in sync.

/// Standard gravity (m/s²).
pub const GRAVITY: f32 = 9.81;

/// A 2D slope that smoothly flattens into a runout zone.
///
/// The ground is the smooth maximum of an inclined line and a flat floor:
/// `h(x) = smax(y_flat + slope_tan * (x_toe - x), y_flat, blend)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Terrain {
    pub slope_tan: f32,
    /// x where the inclined line meets the floor (before blending).
    pub x_toe: f32,
    pub y_flat: f32,
    /// Smoothing width of the slope→runout transition (m).
    pub blend: f32,
}

impl Terrain {
    fn line(&self, x: f32) -> f32 {
        self.y_flat + self.slope_tan * (self.x_toe - x)
    }

    /// Blend weight of the inclined line (1 on the slope, 0 on the floor).
    fn weight(&self, x: f32) -> f32 {
        (0.5 + 0.5 * (self.line(x) - self.y_flat) / self.blend).clamp(0.0, 1.0)
    }

    pub fn height(&self, x: f32) -> f32 {
        let (a, b, h) = (self.line(x), self.y_flat, self.weight(x));
        b + (a - b) * h + self.blend * h * (1.0 - h)
    }

    /// dh/dx. For this polynomial smooth max, it is exactly `h * a'`.
    pub fn slope(&self, x: f32) -> f32 {
        -self.slope_tan * self.weight(x)
    }

    /// Approximate signed distance to the ground (positive above).
    pub fn sdf(&self, p: [f32; 2]) -> f32 {
        let s = self.slope(p[0]);
        (p[1] - self.height(p[0])) / (1.0 + s * s).sqrt()
    }

    /// Outward ground normal at x.
    pub fn normal(&self, x: f32) -> [f32; 2] {
        let s = self.slope(x);
        let inv = 1.0 / (1.0 + s * s).sqrt();
        [-s * inv, inv]
    }
}

/// Isotropic elastic material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    /// Young's modulus (Pa).
    pub youngs: f32,
    pub poisson: f32,
    /// Density (kg/m³).
    pub density: f32,
}

impl Material {
    /// Lamé parameters (mu, lambda).
    pub fn lame(&self) -> (f32, f32) {
        let (e, nu) = (self.youngs, self.poisson);
        (
            e / (2.0 * (1.0 + nu)),
            e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
        )
    }

    /// P-wave speed (m/s): the fastest signal the explicit solver must resolve.
    pub fn wave_speed(&self) -> f32 {
        let (mu, lambda) = self.lame();
        ((lambda + 2.0 * mu) / self.density).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneConfig {
    pub slope_deg: f32,
    /// Simulation domain size (m).
    pub domain: [f32; 2],
    /// Grid cell size (m). The main quality knob.
    pub dx: f32,
    /// Particles per cell along each axis.
    pub ppc_axis: u32,
    /// Slab thickness measured normal to the slope (m).
    pub slab_thickness: f32,
    /// Coulomb friction coefficient between snow and ground.
    pub friction: f32,
    pub slab: Material,
    /// CFL number for the time step.
    pub cfl: f32,
    /// Expected peak flow speed (m/s), added to the wave speed for the CFL limit.
    pub max_flow_speed: f32,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self {
            slope_deg: 38.0,
            domain: [64.0, 40.0],
            dx: 0.1,
            ppc_axis: 2,
            slab_thickness: 1.0,
            friction: 0.2,
            // Softer than real slab snow (~1–10 MPa) to keep the step count interactive.
            slab: Material {
                youngs: 2.0e5,
                poisson: 0.3,
                density: 250.0,
            },
            cfl: 0.3,
            max_flow_speed: 20.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ParticleInit {
    pub x: [f32; 2],
    pub v: [f32; 2],
    pub mass: f32,
    pub vol0: f32,
    pub material: u32,
}

#[derive(Debug, Clone)]
pub struct Scene {
    pub config: SceneConfig,
    pub terrain: Terrain,
    pub particles: Vec<ParticleInit>,
    /// Grid size in nodes.
    pub grid: [u32; 2],
    /// Stable time step (s).
    pub dt: f32,
    pub mu: f32,
    pub lambda: f32,
    /// Mass of one full particle; used to normalise fixed-point grid sums.
    pub mass_ref: f32,
}

pub mod material_id {
    pub const SLAB: u32 = 0;
}

impl Scene {
    pub fn build(config: SceneConfig) -> Self {
        let [w, h] = config.domain;
        let dx = config.dx;
        let grid = [(w / dx).ceil() as u32, (h / dx).ceil() as u32];

        // Place the slope so its top sits a few metres below the domain ceiling.
        let slope_tan = config.slope_deg.to_radians().tan();
        let y_flat = 3.0;
        let margin_top = 6.0;
        let x_toe = (0.65 * w).min((h - y_flat - margin_top) / slope_tan.max(1e-3));
        let terrain = Terrain {
            slope_tan,
            x_toe,
            y_flat,
            blend: 6.0,
        };

        // Slab: a slope-parallel band of particles on the inclined part.
        let spacing = dx / config.ppc_axis as f32;
        let vol0 = spacing * spacing;
        let mass = vol0 * config.slab.density;
        let x_start = (0.12 * w).max(3.0 * dx);
        let x_end = x_toe - terrain.blend;
        let y_min = terrain.height(x_end);
        let y_max = terrain.height(x_start) + config.slab_thickness * 2.0;

        let mut particles = Vec::new();
        let (nx, ny) = (
            ((x_end - x_start) / spacing) as u32,
            ((y_max - y_min) / spacing) as u32,
        );
        for j in 0..ny {
            for i in 0..nx {
                let x = [
                    x_start + (i as f32 + 0.5) * spacing,
                    y_min + (j as f32 + 0.5) * spacing,
                ];
                let d = terrain.sdf(x);
                if d > 0.0 && d <= config.slab_thickness {
                    particles.push(ParticleInit {
                        x,
                        v: [0.0; 2],
                        mass,
                        vol0,
                        material: material_id::SLAB,
                    });
                }
            }
        }

        let (mu, lambda) = config.slab.lame();
        let dt = config.cfl * dx / (config.slab.wave_speed() + config.max_flow_speed);
        Self {
            config,
            terrain,
            particles,
            grid,
            dt,
            mu,
            lambda,
            mass_ref: mass,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_is_continuous_and_slope_matches_derivative() {
        let t = Terrain {
            slope_tan: 0.78,
            x_toe: 40.0,
            y_flat: 3.0,
            blend: 6.0,
        };
        let eps = 1e-3;
        for i in 0..640 {
            let x = i as f32 * 0.1;
            let fd = (t.height(x + eps) - t.height(x - eps)) / (2.0 * eps);
            assert!(
                (fd - t.slope(x)).abs() < 2e-2,
                "x={x}: fd={fd} analytic={}",
                t.slope(x)
            );
        }
        assert!((t.height(0.0) - (3.0 + 0.78 * 40.0)).abs() < 1e-4);
        assert!((t.height(60.0) - 3.0).abs() < 1e-4);
    }

    #[test]
    fn default_scene_is_sane() {
        let s = Scene::build(SceneConfig::default());
        assert!(s.particles.len() > 5_000, "{} particles", s.particles.len());
        for p in &s.particles {
            let d = s.terrain.sdf(p.x);
            assert!(d > 0.0 && d <= 1.0);
            assert!(p.x[0] > 0.0 && p.x[0] < 64.0 && p.x[1] > 0.0 && p.x[1] < 40.0);
        }
        // Wave speed ~33 m/s → dt ~0.57 ms at dx = 0.1.
        assert!(s.dt > 3e-4 && s.dt < 1e-3, "dt = {}", s.dt);
    }
}
