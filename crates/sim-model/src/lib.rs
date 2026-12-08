//! Scene description shared by the GPU solver and the CPU reference solver.
//!
//! Units: metres, seconds, kilograms, pascals. 2D (plane strain), y up.
//! The terrain functions here are mirrored exactly in `sim-core/shaders/common.wgsl`;
//! keep the two in sync.

/// Standard gravity (m/s²).
pub const GRAVITY: f32 = 9.81;

pub mod snowpack;
pub mod three;

pub use snowpack::{LayerKind, MAX_LAYERS, Role, Scenario, Snowpack};

/// Fraction of the particle spacing by which initial positions are jittered. A perfect
/// lattice shows up as moiré/contour bands where the smooth slope cuts through it.
pub const JITTER: f32 = 0.8;

/// Deterministic pseudo-random offset in [-0.5, 0.5) for lattice cell (i, j, k) and axis.
pub fn jitter(i: u32, j: u32, k: u32, axis: u32) -> f32 {
    let mut h = i.wrapping_mul(0x8da6_b343)
        ^ j.wrapping_mul(0xd816_3841)
        ^ k.wrapping_mul(0xcb1a_b31f)
        ^ axis.wrapping_mul(0x165_667b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h as f32 / u32::MAX as f32) - 0.5
}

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

/// Snow material: Hencky elasticity + cohesive Modified Cam-Clay plasticity
/// (after Gaume et al. 2018, "Dynamic anticrack propagation in snow").
///
/// Yield surface in (p, q): `(1 + 2β) q² + M² (p + β p0)(p − p0) ≤ 0`,
/// with p = mean pressure (compression positive) and q = sqrt(3/2)·|dev τ|.
/// Hardening: `p0 = K sinh(ξ · max(−α, 0))`, α = log(J_plastic).
/// Compaction (α ↓) hardens, dilation (α ↑) softens.
///
/// Damage: plastic strain accumulates damage D ∈ [0, 1] (`D += |Δε_p| / softening_strain`),
/// scaling the Cam-Clay strength by (1 − D). Fully damaged snow is cohesionless granular
/// debris obeying a Drucker–Prager cone `q ≤ M_res · p` with the residual friction angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowMaterial {
    /// Young's modulus (Pa).
    pub youngs: f32,
    pub poisson: f32,
    /// Density (kg/m³).
    pub density: f32,
    /// Slope of the critical state line (internal friction).
    pub friction_m: f32,
    /// Cohesion ratio: tensile strength = β·p0.
    pub cohesion_beta: f32,
    /// Hardening factor ξ.
    pub hardening_xi: f32,
    /// Initial consolidation pressure p0 (Pa): the material's strength scale.
    pub p0: f32,
    /// Plastic strain to go from intact to fully damaged (brittleness).
    pub softening_strain: f32,
    /// Friction angle of the fully damaged, granular material (degrees).
    pub residual_friction_deg: f32,
}

impl SnowMaterial {
    /// Lamé parameters (mu, lambda).
    pub fn lame(&self) -> (f32, f32) {
        let (e, nu) = (self.youngs, self.poisson);
        (e / (2.0 * (1.0 + nu)), e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)))
    }

    /// 2D (plane strain) bulk modulus κ = λ + μ, also used as the hardening modulus K.
    /// (Unsuffixed methods are 2D; `*3` variants are 3D.)
    pub fn bulk(&self) -> f32 {
        let (mu, lambda) = self.lame();
        lambda + mu
    }

    /// P-wave speed (m/s): the fastest signal the explicit solver must resolve.
    pub fn wave_speed(&self) -> f32 {
        let (mu, lambda) = self.lame();
        ((lambda + 2.0 * mu) / self.density).sqrt()
    }

    /// Drucker–Prager slope in (p, q) for the residual friction angle (plane strain).
    pub fn residual_m(&self) -> f32 {
        3f32.sqrt() * self.residual_friction_deg.to_radians().sin()
    }

    /// Initial α = log(J_p) that gives the configured p0 (2D).
    pub fn alpha0(&self) -> f32 {
        -(self.p0 / self.bulk()).asinh() / self.hardening_xi
    }

    /// 3D bulk modulus κ = λ + 2μ/3, also the 3D hardening modulus.
    pub fn bulk3(&self) -> f32 {
        let (mu, lambda) = self.lame();
        lambda + 2.0 * mu / 3.0
    }

    /// 3D Drucker–Prager slope. Matched to Mohr–Coulomb in plane strain / shear (√3·sin φ),
    /// like 2D: a slab sliding on its bed is in shear, and the triaxial-compression match
    /// (6 sin φ / (3 − sin φ)) would make debris behave ~5° more frictional than configured.
    pub fn residual_m3(&self) -> f32 {
        3f32.sqrt() * self.residual_friction_deg.to_radians().sin()
    }

    /// Initial α for the configured p0 (3D).
    pub fn alpha0_3(&self) -> f32 {
        -(self.p0 / self.bulk3()).asinh() / self.hardening_xi
    }

    /// This material as simulated on a grid of cell size `dx`, when its `softening_strain` was
    /// calibrated at `ref_dx`. Softening localises in a band a few cells wide, so the fracture
    /// energy (strength × softening strain × band width) would grow with the cell size: coarse
    /// grids would make tougher snow. Scaling the softening strain by `ref_dx / dx` keeps the
    /// fracture energy, and so the critical cut length, the same at every resolution (mesh
    /// regularisation, as in Gaume et al. 2018 where the softening factor is ∝ dx).
    pub fn regularized(&self, dx: f32, ref_dx: f32) -> SnowMaterial {
        SnowMaterial { softening_strain: self.softening_strain * ref_dx / dx, ..*self }
    }
}

/// Cell size (m) at which the 2D `softening_strain` values are calibrated (`--pst`).
pub const SOFTENING_REF_DX: f32 = 0.1;

/// Particle material ids are layer indices (bottom to top, < `MAX_LAYERS`).
pub mod material_id {
    /// Removed particle (cut away). Skipped by the solver and renderer.
    pub const DEAD: u32 = u32::MAX;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layer {
    /// Thickness measured normal to the slope (m).
    pub thickness: f32,
    pub material: SnowMaterial,
}

impl Layer {
    /// Placeholder for unused slots in a `Snowpack`.
    pub const EMPTY: Layer = Layer { thickness: 0.0, material: presets::BASE };
}

/// Default layer materials. Stiffness is ~10–50× softer than real snow so the explicit
/// time step stays interactive (see PLAN.md); strengths are in a realistic range.
pub mod presets {
    use super::SnowMaterial;

    /// Old, dense, well-bonded base snow.
    pub const BASE: SnowMaterial = SnowMaterial {
        youngs: 3.0e5,
        poisson: 0.3,
        density: 350.0,
        friction_m: 1.2,
        cohesion_beta: 0.5,
        hardening_xi: 1.0,
        p0: 40.0e3,
        softening_strain: 0.2,
        residual_friction_deg: 35.0,
    };
    /// Persistent weak layer (e.g. surface hoar / depth hoar): light, soft, fragile.
    pub const WEAK: SnowMaterial = SnowMaterial {
        youngs: 1.0e5,
        poisson: 0.25,
        density: 150.0,
        friction_m: 1.0,
        cohesion_beta: 0.2,
        hardening_xi: 1.0,
        p0: 12.0e3,
        softening_strain: 0.02,
        residual_friction_deg: 30.0,
    };
    /// Cohesive slab.
    pub const SLAB: SnowMaterial = SnowMaterial {
        youngs: 2.0e5,
        poisson: 0.3,
        density: 250.0,
        friction_m: 1.2,
        cohesion_beta: 0.4,
        hardening_xi: 1.0,
        p0: 25.0e3,
        softening_strain: 0.05,
        residual_friction_deg: 35.0,
    };
    /// Packed, sticky snow for a rolled snowball: denser and more cohesive than a slab, and
    /// ductile (it deforms a lot before breaking up), so it holds together as it rolls and
    /// picks up snow, but breaks apart when it slams into the flatter runout (`--snowball3`:
    /// 30 kPa burst at the toe as a bare 1 m ball, 60 kPa never broke, 45 kPa grows to ~1.4 m
    /// and then breaks up on the runout).
    pub const SNOWBALL: SnowMaterial = SnowMaterial {
        youngs: 2.0e5,
        poisson: 0.3,
        density: 400.0,
        friction_m: 1.2,
        cohesion_beta: 0.6,
        hardening_xi: 3.0,
        p0: 45.0e3,
        softening_strain: 0.8,
        residual_friction_deg: 35.0,
    };
    /// Snow a rolling snowball has picked up: sticks to the ball but is less packed than its
    /// core, so a thick shell sheds chunks and breaks off on impact.
    pub const SNOWBALL_SHELL: SnowMaterial = SnowMaterial {
        youngs: 1.5e5,
        poisson: 0.3,
        density: 350.0,
        friction_m: 1.1,
        cohesion_beta: 0.5,
        hardening_xi: 2.0,
        p0: 25.0e3,
        softening_strain: 0.2,
        residual_friction_deg: 35.0,
    };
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
    /// Snowpack, bottom to top (particle material id = layer index).
    pub layers: Snowpack,
    /// Coulomb friction coefficient between snow and ground.
    pub ground_friction: f32,
    /// CFL number for the time step.
    pub cfl: f32,
    /// Expected peak flow speed (m/s), added to the wave speed for the CFL limit.
    pub max_flow_speed: f32,
    /// Duration of the initial settling phase (s): gravity ramps up with damping and
    /// plasticity off, so the snowpack reaches equilibrium without breaking.
    pub settle_time: f32,
    /// Velocity damping rate during settling (1/s).
    pub settle_damping: f32,
}

/// Solver controls that vary over time (settling schedule).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Fraction of full gravity.
    pub gravity_scale: f32,
    /// Velocity damping rate (1/s); the per-substep factor is `exp(-rate * dt)`.
    pub damping_rate: f32,
    pub plastic: bool,
}

impl Default for SceneConfig {
    fn default() -> Self {
        Self {
            slope_deg: 38.0,
            domain: [64.0, 40.0],
            dx: 0.1,
            ppc_axis: 2,
            // A real weak layer is mm–cm thick; MPM needs ≥ ~3 cells (0.3 m at dx 0.1) to let it
            // carry localized shear and to separate the slab from the bed when it is sawn.
            layers: Scenario::Classic.snowpack(0.3, 12.0e3),
            // Base snow is frozen to the ground: high enough to prevent glide up to ~60°.
            ground_friction: 2.0,
            cfl: 0.45,
            max_flow_speed: 12.0,
            settle_time: 2.0,
            settle_damping: 6.0,
        }
    }
}

impl SceneConfig {
    /// Layer materials as simulated at this cell size (see `SnowMaterial::regularized`).
    pub fn materials(&self) -> Vec<SnowMaterial> {
        self.layers.iter().map(|l| l.material.regularized(self.dx, SOFTENING_REF_DX)).collect()
    }

    /// Settling schedule: gravity ramps up over the first half of `settle_time` with
    /// damping and no plasticity; afterwards the full model runs undamped.
    pub fn controls_at(&self, t: f32) -> Controls {
        if t >= self.settle_time {
            return Controls { gravity_scale: 1.0, damping_rate: 0.0, plastic: true };
        }
        let ramp = (t / (0.5 * self.settle_time)).min(1.0);
        // Smoothstep avoids a jerk at the start and end of the ramp.
        Controls { gravity_scale: ramp * ramp * (3.0 - 2.0 * ramp), damping_rate: self.settle_damping, plastic: false }
    }

    pub fn total_thickness(&self) -> f32 {
        self.layers.iter().map(|l| l.thickness).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ParticleInit {
    pub x: [f32; 2],
    pub v: [f32; 2],
    pub vol0: f32,
    pub material: u32,
    /// Initial α = log(J_plastic).
    pub alpha: f32,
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
    /// Mass of one slab particle; used to normalise fixed-point grid sums.
    pub mass_ref: f32,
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
        let terrain = Terrain { slope_tan, x_toe, y_flat, blend: 6.0 };

        // Layered snowpack over the whole terrain, sampled on a regular lattice and
        // classified by slope-normal depth.
        let spacing = dx / config.ppc_axis as f32;
        let vol0 = spacing * spacing;
        let total = config.total_thickness();
        let x_lo = 2.0 * dx + 0.5 * spacing;
        let x_hi = w - 3.0 * dx;
        let y_lo = terrain.height(x_hi);
        let y_hi = (terrain.height(x_lo) + total * 2.0).min(h - 3.0 * dx);

        let mut particles = Vec::new();
        let nx = ((x_hi - x_lo) / spacing) as u32;
        let ny = ((y_hi - y_lo) / spacing) as u32;
        for j in 0..ny {
            for i in 0..nx {
                let x = [
                    (x_lo + (i as f32 + JITTER * jitter(i, j, 0, 0)) * spacing).clamp(x_lo, x_hi),
                    y_lo + (j as f32 + 0.5 + JITTER * jitter(i, j, 0, 1)) * spacing,
                ];
                let d = terrain.sdf(x);
                if d <= 0.0 || d > total {
                    continue;
                }
                let mut top = 0.0;
                for (id, layer) in config.layers.iter().enumerate() {
                    top += layer.thickness;
                    if d <= top {
                        particles.push(ParticleInit {
                            x,
                            v: [0.0; 2],
                            vol0,
                            material: id as u32,
                            alpha: layer.material.alpha0(),
                        });
                        break;
                    }
                }
            }
        }

        let max_wave = config.layers.iter().map(|l| l.material.wave_speed()).fold(0.0, f32::max);
        let dt = config.cfl * dx / (max_wave + config.max_flow_speed);
        // Fixed-point normalisation: the heaviest particle keeps grid sums well inside i32.
        let mass_ref = vol0 * config.layers.iter().map(|l| l.material.density).fold(0.0, f32::max);
        Self { config, terrain, particles, grid, dt, mass_ref }
    }

    pub fn material(&self, id: u32) -> &SnowMaterial {
        &self.config.layers[id as usize].material
    }

    /// Particle mass for a material id.
    pub fn mass(&self, p: &ParticleInit) -> f32 {
        p.vol0 * self.material(p.material).density
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_is_continuous_and_slope_matches_derivative() {
        let t = Terrain { slope_tan: 0.78, x_toe: 40.0, y_flat: 3.0, blend: 6.0 };
        let eps = 1e-3;
        for i in 0..640 {
            let x = i as f32 * 0.1;
            let fd = (t.height(x + eps) - t.height(x - eps)) / (2.0 * eps);
            assert!((fd - t.slope(x)).abs() < 2e-2, "x={x}: fd={fd} analytic={}", t.slope(x));
        }
        assert!((t.height(0.0) - (3.0 + 0.78 * 40.0)).abs() < 1e-4);
        assert!((t.height(60.0) - 3.0).abs() < 1e-4);
    }

    #[test]
    fn default_scene_has_three_layers_in_order() {
        let s = Scene::build(SceneConfig::default());
        let mut counts = [0usize; 3];
        for p in &s.particles {
            let d = s.terrain.sdf(p.x);
            let expected = if d <= 0.3 {
                0
            } else if d <= 0.6 {
                1
            } else {
                2
            };
            assert_eq!(p.material, expected, "depth {d}");
            counts[p.material as usize] += 1;
        }
        assert!(counts.iter().all(|&c| c > 1000), "{counts:?}");
        assert!(s.dt > 2e-4 && s.dt < 1e-3, "dt = {}", s.dt);
    }

    #[test]
    fn alpha0_reproduces_p0() {
        for m in [presets::BASE, presets::WEAK, presets::SLAB] {
            let p0 = m.bulk() * (m.hardening_xi * -m.alpha0()).sinh();
            assert!((p0 - m.p0).abs() / m.p0 < 1e-4);
        }
    }
}
