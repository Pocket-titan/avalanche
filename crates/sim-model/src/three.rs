//! 3D scene: heightfield terrain and layered snowpack.
//!
//! Axes: x = down the fall line, y = up, z = across the slope.
//! The terrain functions are mirrored exactly in `sim-core/shaders/common3d.wgsl`.

use std::sync::Arc;

use crate::{Controls, JITTER, Role, Scenario, SceneConfig, SnowMaterial, Snowpack, jitter};

/// Cell size (m) at which the 3D `softening_strain` values are calibrated (`--pst3`).
pub const SOFTENING_REF_DX3: f32 = 0.25;

/// A sampled terrain in domain coordinates: heights (m) on a regular grid over x ∈ [0, W],
/// z ∈ [0, D], sampled bilinearly. Used for real terrain from elevation data.
#[derive(Debug, Clone, PartialEq)]
pub struct Heightmap {
    pub nx: u32,
    pub nz: u32,
    /// Grid spacing (m, domain units).
    pub cell: f32,
    /// Row-major heights, index `k * nx + i` at (x = i·cell, z = k·cell).
    pub heights: Vec<f32>,
}

impl Heightmap {
    fn at(&self, i: i64, k: i64) -> f32 {
        let i = i.clamp(0, self.nx as i64 - 1) as usize;
        let k = k.clamp(0, self.nz as i64 - 1) as usize;
        self.heights[k * self.nx as usize + i]
    }

    /// Cell indices and fractions of (x, z).
    fn locate(&self, x: f32, z: f32) -> (i64, i64, f32, f32) {
        let (u, v) = (x / self.cell, z / self.cell);
        let (i, k) = (u.floor(), v.floor());
        (i as i64, k as i64, u - i, v - k)
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        let (i, k, fx, fz) = self.locate(x, z);
        let (h00, h10, h01, h11) = (self.at(i, k), self.at(i + 1, k), self.at(i, k + 1), self.at(i + 1, k + 1));
        let a = h00 + (h10 - h00) * fx;
        let b = h01 + (h11 - h01) * fx;
        a + (b - a) * fz
    }

    /// Gradient of the bilinear interpolant.
    pub fn gradient(&self, x: f32, z: f32) -> [f32; 2] {
        let (i, k, fx, fz) = self.locate(x, z);
        let (h00, h10, h01, h11) = (self.at(i, k), self.at(i + 1, k), self.at(i, k + 1), self.at(i + 1, k + 1));
        let dx = ((h10 - h00) * (1.0 - fz) + (h11 - h01) * fz) / self.cell;
        let dz = ((h01 - h00) * (1.0 - fx) + (h11 - h10) * fx) / self.cell;
        [dx, dz]
    }

    pub fn min_max(&self) -> (f32, f32) {
        self.heights.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &h| (lo.min(h), hi.max(h)))
    }
}

/// Real-world elevation samples to be fitted into the diorama.
#[derive(Debug, Clone, PartialEq)]
pub struct ElevationPatch {
    /// Samples on a regular grid, row-major (`k * nx + i`), x/z in metres on the ground.
    pub nx: u32,
    pub nz: u32,
    /// Ground distance between samples (m).
    pub spacing: f32,
    pub heights: Vec<f32>,
}

impl ElevationPatch {
    /// Scale the patch uniformly (keeping slope angles) so its width spans the domain, resample
    /// it onto a heightmap and put its lowest point `base` metres above the floor. Returns the
    /// heightmap and the domain height needed to fit the relief plus `headroom`.
    pub fn fit(&self, domain_w: f32, domain_d: f32, base: f32, headroom: f32) -> (Heightmap, f32) {
        let real_w = (self.nx - 1) as f32 * self.spacing;
        let scale = domain_w / real_w;
        let src = Heightmap { nx: self.nx, nz: self.nz, cell: self.spacing * scale, heights: self.heights.clone() };
        let cell = src.cell.clamp(0.25, 0.5);
        let (nx, nz) = ((domain_w / cell).ceil() as u32 + 1, (domain_d / cell).ceil() as u32 + 1);
        let lo = src.min_max().0;
        let heights = (0..nz)
            .flat_map(|k| (0..nx).map(move |i| (i, k)))
            .map(|(i, k)| (src.height(i as f32 * cell, k as f32 * cell) - lo) * scale + base)
            .collect();
        let hm = Heightmap { nx, nz, cell, heights };
        let top = hm.min_max().1;
        (hm, top + headroom)
    }
}

/// Heightfield: the 2D slope profile along x, plus a cross-slope bowl and gentle roughness.
///
/// `h(x, z) = profile(x) + bowl·(z − z_mid)² + rough·sin(kx·x)·sin(kz·z)`
/// with `profile = smax(y_flat + slope_tan·(x_toe − x), y_flat, blend)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Terrain3 {
    pub slope_tan: f32,
    pub x_toe: f32,
    pub y_flat: f32,
    pub blend: f32,
    /// Cross-slope curvature (1/m): > 0 makes a gully/bowl that channels the flow.
    pub bowl: f32,
    pub z_mid: f32,
    /// Roughness amplitude (m).
    pub rough: f32,
    pub rough_kx: f32,
    pub rough_kz: f32,
    /// Real terrain: when set, it replaces the analytic slope entirely.
    pub heightmap: Option<Arc<Heightmap>>,
}

impl Terrain3 {
    fn line(&self, x: f32) -> f32 {
        self.y_flat + self.slope_tan * (self.x_toe - x)
    }

    fn weight(&self, x: f32) -> f32 {
        (0.5 + 0.5 * (self.line(x) - self.y_flat) / self.blend).clamp(0.0, 1.0)
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        if let Some(hm) = &self.heightmap {
            return hm.height(x, z);
        }
        let (a, b, h) = (self.line(x), self.y_flat, self.weight(x));
        let profile = b + (a - b) * h + self.blend * h * (1.0 - h);
        let dz = z - self.z_mid;
        profile + self.bowl * dz * dz + self.rough * (self.rough_kx * x).sin() * (self.rough_kz * z).sin()
    }

    /// (∂h/∂x, ∂h/∂z).
    pub fn gradient(&self, x: f32, z: f32) -> [f32; 2] {
        if let Some(hm) = &self.heightmap {
            return hm.gradient(x, z);
        }
        let (sx, cx) = (self.rough_kx * x).sin_cos();
        let (sz, cz) = (self.rough_kz * z).sin_cos();
        [
            -self.slope_tan * self.weight(x) + self.rough * self.rough_kx * cx * sz,
            2.0 * self.bowl * (z - self.z_mid) + self.rough * self.rough_kz * sx * cz,
        ]
    }

    /// Approximate signed distance (positive above ground).
    pub fn sdf(&self, p: [f32; 3]) -> f32 {
        let g = self.gradient(p[0], p[2]);
        (p[1] - self.height(p[0], p[2])) / (1.0 + g[0] * g[0] + g[1] * g[1]).sqrt()
    }

    /// Outward unit normal.
    pub fn normal(&self, x: f32, z: f32) -> [f32; 3] {
        let g = self.gradient(x, z);
        let inv = 1.0 / (1.0 + g[0] * g[0] + g[1] * g[1]).sqrt();
        [-g[0] * inv, inv, -g[1] * inv]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scene3Config {
    pub slope_deg: f32,
    /// Domain size (m): x (fall line), y (up), z (across).
    pub domain: [f32; 3],
    pub dx: f32,
    pub ppc_axis: u32,
    /// Bottom to top: base, weak layer, slab.
    pub layers: Snowpack,
    pub ground_friction: f32,
    /// Friction angle of fast-sheared debris (°). Failed snow keeps each layer's residual friction
    /// angle at rest (deposits and piles hold) but becomes more fluid as it shears faster, as
    /// flowing snow does; without this the avalanche moves like sliding sand and stops far short
    /// of calibrated avalanche models (see PLAN.md, AvaFrame comparison).
    pub debris_friction_dyn_deg: f32,
    /// Shear rate at which the debris friction is halfway between residual and dynamic (1/s).
    pub debris_weakening_rate: f32,
    /// Snow character, from −1 (cold, dry powder) through 0 (default) to +1 (wet, sticky), after
    /// the "powdery ↔ chunky" control of Stomakhin et al. 2013. It changes how released snow
    /// breaks up and flows, not what releases: the weak layer is left alone. Dry snow shatters
    /// into fine, fluid debris; wet snow deforms further before breaking, so it comes apart in
    /// clumps, and its debris is cohesive and more frictional, so it flows slower and piles up
    /// in lumps. See `materials`, `debris_dyn_deg` and `debris_cohesion`.
    pub snow_type: f32,
    pub bowl: f32,
    pub roughness: f32,
    /// Spatial variability of weak-layer strength (fraction, e.g. 0.3 = up to +30%). Real weak layers
    /// vary across a slope; cracks arrest in stronger patches, giving local releases with
    /// irregular crowns and flanks instead of full-width ones.
    pub weak_variability: f32,
    /// Correlation length of that variability (m).
    pub variability_scale: f32,
    /// Real terrain (already fitted to the domain). `slope_deg`, `bowl` and `roughness` are
    /// ignored when set.
    pub heightmap: Option<Arc<Heightmap>>,
    pub cfl: f32,
    pub max_flow_speed: f32,
    pub settle_time: f32,
    pub settle_damping: f32,
    /// Reserved (inactive) particle slots for snowballs, SPAWN_SLOT particles each.
    pub spawn_slots: u32,
    /// Material of spawned snowballs (`Scene3::snowball_material` is its id).
    pub snowball: SnowMaterial,
    /// Material of snow a rolling snowball picks up (`Scene3::shell_material`).
    pub snowball_shell: SnowMaterial,
}

/// Particles per spawn slot: a ball is sampled at ≥ its diameter / 16, so it needs at most
/// (4π/3)·8³ ≈ 2145 particles (spawn3d.wgsl packs them without a bounding-cube lattice).
pub const SPAWN_SLOT: u32 = 2176;

impl Default for Scene3Config {
    /// Calibrated with `sim-native --pst3`: stable when untouched, releases from a
    /// ~2 m full-width weak-layer cut (1 m does not). See PLAN.md.
    fn default() -> Self {
        Self {
            slope_deg: 42.0,
            domain: [30.0, 24.0, 15.0],
            dx: 0.25,
            ppc_axis: 2,
            // The weak zone must span ≥ 3 cells (as in 2D) or MPM's grid coupling glues the
            // slab to the base across it: 0.75 m at dx 0.25.
            layers: Scenario::Classic.snowpack(0.75, 15.0e3),
            ground_friction: 2.0,
            debris_friction_dyn_deg: 12.0,
            debris_weakening_rate: 0.5,
            snow_type: 0.0,
            bowl: 0.02,
            roughness: 0.15,
            weak_variability: 0.3,
            variability_scale: 3.0,
            heightmap: None,
            cfl: 0.45,
            max_flow_speed: 12.0,
            settle_time: 2.0,
            settle_damping: 6.0,
            // Plenty of snowballs at once; unused slots cost memory but no compute (the solver only
            // runs over slots used since the last reset).
            spawn_slots: 64,
            snowball: crate::presets::SNOWBALL,
            snowball_shell: crate::presets::SNOWBALL_SHELL,
        }
    }
}

impl Scene3Config {
    /// Layer materials as simulated: regularised for the cell size (`SnowMaterial::regularized`),
    /// and with the snow type applied. Wet snow takes up to 2× more plastic strain to break
    /// (clumps), dry snow 2× less (shatters). More than 2× glues a sliding slab to its bed: its
    /// base never fails. Weak layers keep their calibrated softening.
    pub fn materials(&self) -> Vec<SnowMaterial> {
        let ductility = 2f32.powf(self.snow_type.clamp(-1.0, 1.0));
        self.layers
            .iter()
            .zip(self.layers.roles())
            .map(|(l, role)| {
                let mut m = l.material.regularized(self.dx, SOFTENING_REF_DX3);
                if role != Role::Weak {
                    m.softening_strain *= ductility;
                }
                m
            })
            .collect()
    }

    /// Friction angle of fast-sheared debris (°) for the snow type: ~8.5° for dry powder,
    /// `debris_friction_dyn_deg` by default, ~17° for wet snow.
    pub fn debris_dyn_deg(&self) -> f32 {
        let t = self.snow_type.clamp(-1.0, 1.0);
        self.debris_friction_dyn_deg + if t < 0.0 { 3.5 * t } else { 5.0 * t }
    }

    /// Cohesion of failed snow (Pa): zero for dry and default snow, rising to 150 Pa for wet
    /// snow, so wet debris sticks together in lumps and holds steeper deposits. Keep it small: on
    /// a 42° slope, debris at rest has only ~300 Pa of driving stress to spare.
    pub fn debris_cohesion(&self) -> f32 {
        150.0 * self.snow_type.clamp(0.0, 1.0)
    }

    pub fn total_thickness(&self) -> f32 {
        self.layers.iter().map(|l| l.thickness).sum()
    }

    /// Same settling schedule as 2D.
    pub fn controls_at(&self, t: f32) -> Controls {
        SceneConfig { settle_time: self.settle_time, settle_damping: self.settle_damping, ..Default::default() }
            .controls_at(t)
    }
}

/// Smooth, deterministic random field in [-1, 1] over the slope (value noise, 2 octaves).
pub fn strength_field(x: f32, z: f32, scale: f32) -> f32 {
    fn noise(x: f32, z: f32) -> f32 {
        let (ix, iz) = (x.floor(), z.floor());
        let (fx, fz) = (x - ix, z - iz);
        let (ux, uz) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
        let h = |a: f32, b: f32| crate::jitter(a as i32 as u32, b as i32 as u32, 7, 3) * 2.0;
        let (a, b, c, d) = (h(ix, iz), h(ix + 1.0, iz), h(ix, iz + 1.0), h(ix + 1.0, iz + 1.0));
        a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz
    }
    let (u, v) = (x / scale + 100.0, z / scale + 100.0);
    (0.7 * noise(u, v) + 0.3 * noise(2.1 * u + 17.0, 2.1 * v + 5.0)).clamp(-1.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ParticleInit3 {
    pub x: [f32; 3],
    pub vol0: f32,
    pub material: u32,
    pub alpha: f32,
}

#[derive(Debug, Clone)]
pub struct Scene3 {
    pub config: Scene3Config,
    pub terrain: Terrain3,
    pub particles: Vec<ParticleInit3>,
    pub grid: [u32; 3],
    pub dt: f32,
    pub mass_ref: f32,
}

impl Scene3 {
    pub fn build(config: Scene3Config) -> Self {
        let [w, h, d] = config.domain;
        let dx = config.dx;
        let grid = [(w / dx).ceil() as u32, (h / dx).ceil() as u32, (d / dx).ceil() as u32];

        let slope_tan = config.slope_deg.to_radians().tan();
        let y_flat = 2.0;
        let margin_top = 4.0;
        let x_toe = (0.65 * w).min((h - y_flat - margin_top - config.bowl * 0.25 * d * d) / slope_tan.max(1e-3));
        let terrain = Terrain3 {
            slope_tan,
            x_toe,
            y_flat,
            blend: 5.0,
            bowl: config.bowl,
            z_mid: 0.5 * d,
            rough: config.roughness,
            rough_kx: 0.45,
            rough_kz: 0.6,
            heightmap: config.heightmap.clone(),
        };

        let spacing = dx / config.ppc_axis as f32;
        let vol0 = spacing * spacing * spacing;
        let total = config.total_thickness();
        let margin = 2.0 * dx + 0.5 * spacing;
        let (x_lo, x_hi) = (margin, w - 3.0 * dx);
        let (z_lo, z_hi) = (margin, d - 3.0 * dx);
        let nx = ((x_hi - x_lo) / spacing) as u32;
        let nz = ((z_hi - z_lo) / spacing) as u32;
        let mut particles = Vec::new();
        let layers_kinds = config.layers.kinds();
        for k in 0..nz {
            for i in 0..nx {
                // Only scan the vertical band that can contain snow at this column.
                let (xc, zc) = (x_lo + i as f32 * spacing, z_lo + k as f32 * spacing);
                let ground = terrain.height(xc, zc);
                let (y0, y1) = (ground - spacing, (ground + 2.0 * total).min(h - 3.0 * dx));
                let mut j = (y0 / spacing).floor().max(0.0) as u32;
                loop {
                    let yc = (j as f32 + 0.5) * spacing;
                    if yc >= y1 {
                        break;
                    }
                    j += 1;
                    let p = [
                        (xc + JITTER * jitter(i, j, k, 0) * spacing).clamp(x_lo, x_hi),
                        yc + JITTER * jitter(i, j, k, 1) * spacing,
                        (zc + JITTER * jitter(i, j, k, 2) * spacing).clamp(z_lo, z_hi),
                    ];
                    let dist = terrain.sdf(p);
                    if dist > 0.0 && dist <= total {
                        let mut top = 0.0;
                        for (id, layer) in config.layers.iter().enumerate() {
                            top += layer.thickness;
                            if dist <= top {
                                let mut mat = layer.material;
                                if layers_kinds[id].is_weak() && config.weak_variability > 0.0 {
                                    let v = strength_field(p[0], p[2], config.variability_scale);
                                    // Only strengthen: the weakest spots keep the calibrated strength
                                    // (so triggering is unchanged); stronger patches arrest cracks.
                                    mat.p0 *= 1.0 + config.weak_variability * 0.5 * (v + 1.0);
                                }
                                let alpha = mat.alpha0_3();
                                particles.push(ParticleInit3 { x: p, vol0, material: id as u32, alpha });
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Order particles like the grid's memory layout (by 4×4×4 node block, then by cell within
        // it), so neighbouring GPU threads touch the same grid cache lines.
        let cell_key = |x: &[f32; 3]| {
            let c = x.map(|v| (v / dx) as u32);
            let (b, l) = (c.map(|v| v >> 2), c.map(|v| v & 3));
            let blocks = grid.map(|n| n.div_ceil(4));
            (((b[2] * blocks[1] + b[1]) * blocks[0] + b[0]) << 6) | (l[2] << 4) | (l[1] << 2) | l[0]
        };
        particles.sort_by_cached_key(|p| cell_key(&p.x));
        // Inactive slots at the end, revived as snowballs (sim-core spawn3d.wgsl).
        let parked = [0.5 * w, 0.5 * h, 0.5 * d];
        let reserve = (config.spawn_slots * SPAWN_SLOT) as usize;
        particles.extend(std::iter::repeat_n(
            ParticleInit3 { x: parked, vol0, material: crate::material_id::DEAD, alpha: 0.0 },
            reserve,
        ));

        let mats = || config.layers.iter().map(|l| l.material).chain([config.snowball, config.snowball_shell]);
        let max_wave = mats().map(|m| m.wave_speed()).fold(0.0, f32::max);
        let dt = config.cfl * dx / (max_wave + config.max_flow_speed);
        let mass_ref = vol0 * mats().map(|m| m.density).fold(0.0, f32::max);
        Self { config, terrain, particles, grid, dt, mass_ref }
    }

    /// Material id of spawned snowballs: the slot after the layers.
    pub fn snowball_material(&self) -> u32 {
        self.config.layers.len() as u32
    }

    /// Material id of snow picked up by a snowball: the slot after the snowball's.
    pub fn shell_material(&self) -> u32 {
        self.config.layers.len() as u32 + 1
    }

    /// Index of the first reserved spawn particle (the reserve runs to the end).
    pub fn spawn_start(&self) -> u32 {
        (self.particles.len() - (self.config.spawn_slots * SPAWN_SLOT) as usize) as u32
    }

    pub fn material(&self, id: u32) -> &crate::SnowMaterial {
        match id {
            _ if id == self.snowball_material() => &self.config.snowball,
            _ if id == self.shell_material() => &self.config.snowball_shell,
            _ => &self.config.layers[id as usize].material,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_matches_finite_differences() {
        let s = Scene3::build(Scene3Config::default());
        let t = s.terrain;
        let e = 1e-3;
        for (x, z) in [(3.0, 2.0), (10.0, 6.0), (18.5, 9.1), (25.0, 3.3)] {
            let g = t.gradient(x, z);
            let fx = (t.height(x + e, z) - t.height(x - e, z)) / (2.0 * e);
            let fz = (t.height(x, z + e) - t.height(x, z - e)) / (2.0 * e);
            assert!((g[0] - fx).abs() < 2e-2 && (g[1] - fz).abs() < 2e-2, "({x},{z}): {g:?} vs ({fx},{fz})");
        }
    }

    #[test]
    fn default_scene_is_layered_and_in_budget() {
        let s = Scene3::build(Scene3Config::default());
        // Budget the snowpack: the snowball reserve after it isn't simulated until used.
        let snowpack = &s.particles[..s.spawn_start() as usize];
        let n = snowpack.len();
        assert!(n > 100_000 && n < 600_000, "{n} snowpack particles");
        assert_eq!(s.particles.len() - n, (s.config.spawn_slots * SPAWN_SLOT) as usize);
        assert!(s.particles[snowpack.len()..].iter().all(|p| p.material == crate::material_id::DEAD));
        for p in snowpack.iter().step_by(97) {
            let d = s.terrain.sdf(p.x);
            assert!(d > 0.0 && d <= s.config.total_thickness() + 1e-4);
            assert!(p.x.iter().zip(s.config.domain).all(|(&c, l)| c > 0.0 && c < l));
        }
    }
}
