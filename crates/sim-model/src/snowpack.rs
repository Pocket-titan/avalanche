//! Layered snowpack: layer kinds (material presets), roles, colours and scenario presets.

use crate::{Layer, SnowMaterial, presets};

/// Maximum number of layers (also the size of the GPU material table).
pub const MAX_LAYERS: usize = 8;

/// What a layer is made of. Each kind maps to a material preset, a colour and a role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LayerKind {
    /// Old, dense, well-bonded snow near the ground.
    OldBase = 0,
    /// Buried surface hoar / near-surface facets: the classic persistent weak layer.
    WeakLayer = 1,
    /// Settled, rounded, well-bonded snow: a typical slab.
    SettledSnow = 2,
    /// New snow: light and barely bonded.
    FreshSnow = 3,
    /// Wind-packed snow: dense, stiff and very cohesive. The most dangerous kind of slab.
    WindSlab = 4,
    /// Melt-freeze or rain crust: very hard and slippery, a typical bed surface.
    IceCrust = 5,
    /// Large faceted crystals at the base of the snowpack: a deep persistent weak layer.
    DepthHoar = 6,
}

/// How a layer takes part in a slab avalanche.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Role {
    /// Below the failure layer: the bed the slab slides on.
    Bed = 0,
    /// Can fail and let the slab above it release.
    Weak = 1,
    /// Cohesive snow above a weak layer: what releases.
    Slab = 2,
}

impl LayerKind {
    pub const ALL: [LayerKind; 7] = [
        LayerKind::FreshSnow,
        LayerKind::WindSlab,
        LayerKind::SettledSnow,
        LayerKind::IceCrust,
        LayerKind::WeakLayer,
        LayerKind::DepthHoar,
        LayerKind::OldBase,
    ];

    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|k| *k as u8 == v)
    }

    pub fn name(self) -> &'static str {
        match self {
            LayerKind::OldBase => "Old base snow",
            LayerKind::WeakLayer => "Weak layer (surface hoar)",
            LayerKind::SettledSnow => "Settled snow",
            LayerKind::FreshSnow => "Fresh snow",
            LayerKind::WindSlab => "Wind slab",
            LayerKind::IceCrust => "Ice crust",
            LayerKind::DepthHoar => "Depth hoar",
        }
    }

    pub fn is_weak(self) -> bool {
        matches!(self, LayerKind::WeakLayer | LayerKind::DepthHoar)
    }

    /// Material preset. Stiffness is scaled down like the other presets (time-step budget);
    /// densities and strengths are in a realistic range relative to each other.
    pub fn material(self) -> SnowMaterial {
        match self {
            LayerKind::OldBase => presets::BASE,
            LayerKind::WeakLayer => presets::WEAK,
            LayerKind::SettledSnow => presets::SLAB,
            LayerKind::FreshSnow => SnowMaterial {
                youngs: 5.0e4,
                poisson: 0.25,
                density: 120.0,
                friction_m: 1.0,
                cohesion_beta: 0.1,
                hardening_xi: 1.0,
                p0: 3.0e3,
                softening_strain: 0.1,
                residual_friction_deg: 35.0,
            },
            LayerKind::WindSlab => SnowMaterial {
                youngs: 3.0e5,
                poisson: 0.3,
                density: 320.0,
                friction_m: 1.2,
                cohesion_beta: 0.5,
                hardening_xi: 1.0,
                p0: 40.0e3,
                softening_strain: 0.03,
                residual_friction_deg: 35.0,
            },
            LayerKind::IceCrust => SnowMaterial {
                youngs: 4.0e5,
                poisson: 0.3,
                density: 700.0,
                friction_m: 1.4,
                cohesion_beta: 0.8,
                hardening_xi: 1.0,
                p0: 150.0e3,
                softening_strain: 0.02,
                residual_friction_deg: 20.0,
            },
            LayerKind::DepthHoar => SnowMaterial {
                youngs: 8.0e4,
                poisson: 0.25,
                density: 250.0,
                friction_m: 0.9,
                cohesion_beta: 0.15,
                hardening_xi: 1.0,
                p0: 10.0e3,
                softening_strain: 0.03,
                residual_friction_deg: 30.0,
            },
        }
    }

    /// Display colour (sRGB). The top layer is always drawn white regardless (see `colors`).
    pub fn color(self) -> [u8; 3] {
        match self {
            LayerKind::OldBase => [190, 200, 222],
            LayerKind::WeakLayer => [214, 128, 196],
            LayerKind::SettledSnow => [236, 239, 245],
            LayerKind::FreshSnow => [252, 253, 255],
            LayerKind::WindSlab => [208, 224, 246],
            LayerKind::IceCrust => [140, 196, 236],
            LayerKind::DepthHoar => [168, 126, 214],
        }
    }

    /// Minimum thickness in grid cells. Weak layers need ≥ 3 cells or MPM's grid coupling
    /// glues the slab to the bed across them; other layers need at least one particle row.
    pub fn min_cells(self) -> f32 {
        if self.is_weak() { 3.0 } else { 0.5 }
    }
}

pub const WHITE: [u8; 3] = [252, 253, 255];

/// Up to `MAX_LAYERS` layers, bottom to top. `Copy`, so configurations stay plain values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Snowpack {
    layers: [Layer; MAX_LAYERS],
    kinds: [LayerKind; MAX_LAYERS],
    len: usize,
}

impl Snowpack {
    pub fn new(layers: &[(LayerKind, f32)]) -> Self {
        let mut s = Self { layers: [Layer::EMPTY; MAX_LAYERS], kinds: [LayerKind::OldBase; MAX_LAYERS], len: 0 };
        for &(kind, thickness) in layers.iter().take(MAX_LAYERS) {
            s.push(kind, thickness);
        }
        s
    }

    pub fn push(&mut self, kind: LayerKind, thickness: f32) {
        if self.len < MAX_LAYERS {
            self.layers[self.len] = Layer { thickness, material: kind.material() };
            self.kinds[self.len] = kind;
            self.len += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Layer> {
        self.layers[..self.len].iter()
    }

    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, Layer> {
        self.layers[..self.len].iter_mut()
    }

    pub fn kinds(&self) -> &[LayerKind] {
        &self.kinds[..self.len]
    }

    pub fn total_thickness(&self) -> f32 {
        self.iter().map(|l| l.thickness).sum()
    }

    /// Index of the lowest weak layer, if any.
    pub fn lowest_weak(&self) -> Option<usize> {
        self.kinds().iter().position(|k| k.is_weak())
    }

    /// Role of each layer: weak kinds are Weak; layers above the lowest weak layer are Slab;
    /// everything below it (or everything, if there is no weak layer) is Bed.
    pub fn roles(&self) -> Vec<Role> {
        let lowest = self.lowest_weak();
        self.kinds()
            .iter()
            .enumerate()
            .map(|(i, k)| match lowest {
                _ if k.is_weak() => Role::Weak,
                Some(w) if i > w => Role::Slab,
                _ => Role::Bed,
            })
            .collect()
    }

    /// Bit mask of weak-layer material ids (for the "weak layer only" saw).
    pub fn weak_mask(&self) -> u32 {
        self.kinds().iter().enumerate().filter(|(_, k)| k.is_weak()).fold(0, |m, (i, _)| m | (1 << i))
    }

    /// Bit mask of all layers.
    pub fn all_mask(&self) -> u32 {
        (1u32 << self.len) - 1
    }

    /// Display colours: by kind, with the top layer always white.
    pub fn colors(&self) -> Vec<[u8; 3]> {
        let mut c: Vec<_> = self.kinds().iter().map(|k| k.color()).collect();
        if let Some(top) = c.last_mut() {
            *top = WHITE;
        }
        c
    }

    /// Depth range (from the ground, slope-normal) of layer `i`.
    pub fn depth_range(&self, i: usize) -> (f32, f32) {
        let lo: f32 = self.layers[..i].iter().map(|l| l.thickness).sum();
        (lo, lo + self.layers[i].thickness)
    }

    /// Set the strength p0 (Pa) of every weak layer.
    pub fn set_weak_strength(&mut self, p0: f32) {
        for i in 0..self.len {
            if self.kinds[i].is_weak() {
                self.layers[i].material.p0 = p0;
            }
        }
    }

    /// Strength of the lowest weak layer (Pa).
    pub fn weak_strength(&self) -> Option<f32> {
        self.lowest_weak().map(|i| self.layers[i].material.p0)
    }

    /// Clamp each layer to its minimum thickness for grid cell size `dx`.
    pub fn enforce_min_thickness(&mut self, dx: f32) {
        for i in 0..self.len {
            let min = self.kinds[i].min_cells() * dx;
            self.layers[i].thickness = self.layers[i].thickness.max(min);
        }
    }
}

impl std::ops::Index<usize> for Snowpack {
    type Output = Layer;
    fn index(&self, i: usize) -> &Layer {
        &self.layers[..self.len][i]
    }
}

impl std::ops::IndexMut<usize> for Snowpack {
    fn index_mut(&mut self, i: usize) -> &mut Layer {
        &mut self.layers[..self.len][i]
    }
}

/// Ready-made snowpacks illustrating common avalanche situations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Scenario {
    /// Settled slab on a buried weak layer (the calibrated default).
    Classic = 0,
    /// Storm snow and a fresh wind slab on facets above an ice crust.
    StormOnCrust = 1,
    /// A thick, stiff wind slab on buried surface hoar.
    WindSlab = 2,
    /// Deep persistent instability: depth hoar at the base under a thick slab.
    DeepInstability = 3,
}

impl Scenario {
    pub const ALL: [Scenario; 4] =
        [Scenario::Classic, Scenario::StormOnCrust, Scenario::WindSlab, Scenario::DeepInstability];

    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|s| *s as u8 == v)
    }

    pub fn name(self) -> &'static str {
        match self {
            Scenario::Classic => "Slab on a buried weak layer",
            Scenario::StormOnCrust => "Storm snow on a crust",
            Scenario::WindSlab => "Wind slab",
            Scenario::DeepInstability => "Deep instability (depth hoar)",
        }
    }

    /// Suggested weak-layer strength p0 (Pa): stable when untouched, releasing from a saw cut
    /// of a few metres. 3D values calibrated with `sim-native --pst3 <kPa> 42 <scenario>`;
    /// 2D Classic with `--pst`, other 2D values scaled by the same ratio (not calibrated).
    pub fn suggested_strength(self, three_d: bool) -> f32 {
        let kpa_3d = match self {
            Scenario::Classic => 15.0,
            Scenario::StormOnCrust => 13.0,
            Scenario::WindSlab => 20.0,
            Scenario::DeepInstability => 55.0,
        };
        let scale = if three_d { 1.0 } else { 12.0 / 15.0 };
        kpa_3d * scale * 1e3
    }

    /// Build the snowpack. `weak` is the weak-layer thickness the resolution needs, `p0` its strength.
    pub fn snowpack(self, weak: f32, p0: f32) -> Snowpack {
        use LayerKind::*;
        let mut s = match self {
            Scenario::Classic => Snowpack::new(&[(OldBase, 0.3), (WeakLayer, weak), (SettledSnow, 1.0)]),
            Scenario::StormOnCrust => {
                Snowpack::new(&[(OldBase, 0.3), (IceCrust, 0.15), (WeakLayer, weak), (WindSlab, 0.5), (FreshSnow, 0.4)])
            }
            Scenario::WindSlab => {
                Snowpack::new(&[(OldBase, 0.3), (WeakLayer, weak), (WindSlab, 0.9), (FreshSnow, 0.2)])
            }
            Scenario::DeepInstability => {
                Snowpack::new(&[(DepthHoar, weak), (SettledSnow, 0.8), (WindSlab, 0.4), (FreshSnow, 0.2)])
            }
        };
        s.set_weak_strength(p0);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_masks_and_colors() {
        let s = Scenario::StormOnCrust.snowpack(0.3, 12e3);
        use Role::*;
        assert_eq!(s.roles(), vec![Bed, Bed, Weak, Slab, Slab]);
        assert_eq!(s.weak_mask(), 0b00100);
        assert_eq!(s.all_mask(), 0b11111);
        assert_eq!(*s.colors().last().unwrap(), WHITE);
        assert_eq!(s.colors()[2], LayerKind::WeakLayer.color());
        let d = Scenario::DeepInstability.snowpack(0.3, 12e3);
        assert_eq!(d.roles()[0], Weak);
        assert!(d.roles()[1..].iter().all(|r| *r == Slab));
    }

    #[test]
    fn kinds_round_trip_and_are_physical() {
        for k in LayerKind::ALL {
            assert_eq!(LayerKind::from_u8(k as u8), Some(k));
            let m = k.material();
            assert!(m.density > 50.0 && m.density < 917.0);
            // Wave speeds stay in the range the time step was budgeted for.
            assert!(m.wave_speed() < 40.0, "{k:?}: {}", m.wave_speed());
        }
    }
}
