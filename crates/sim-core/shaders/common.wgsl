// Shared definitions, prepended to every shader module.
// Terrain functions mirror sim-model's `Terrain` exactly; keep them in sync.

struct Terrain {
    slope_tan: f32,
    x_toe: f32,
    y_flat: f32,
    blend: f32,
};

fn terrain_line(t: Terrain, x: f32) -> f32 {
    return t.y_flat + t.slope_tan * (t.x_toe - x);
}

fn terrain_weight(t: Terrain, x: f32) -> f32 {
    return clamp(0.5 + 0.5 * (terrain_line(t, x) - t.y_flat) / t.blend, 0.0, 1.0);
}

fn terrain_height(t: Terrain, x: f32) -> f32 {
    let a = terrain_line(t, x);
    let b = t.y_flat;
    let h = terrain_weight(t, x);
    return b + (a - b) * h + t.blend * h * (1.0 - h);
}

fn terrain_slope(t: Terrain, x: f32) -> f32 {
    return -t.slope_tan * terrain_weight(t, x);
}

fn terrain_sdf(t: Terrain, p: vec2<f32>) -> f32 {
    let s = terrain_slope(t, p.x);
    return (p.y - terrain_height(t, p.x)) / sqrt(1.0 + s * s);
}

fn terrain_normal(t: Terrain, x: f32) -> vec2<f32> {
    let s = terrain_slope(t, x);
    return vec2<f32>(-s, 1.0) / sqrt(1.0 + s * s);
}

// 64 bytes; matches `GpuParticle` in solver.rs.
struct Particle {
    x: vec2<f32>,
    v: vec2<f32>,
    C: mat2x2<f32>,   // APIC affine velocity
    F: mat2x2<f32>,   // elastic deformation gradient
    vol0: f32,
    material: u32,    // index into the material table, or DEAD
    alpha: f32,       // log of plastic volume change (hardening state)
    damage: f32,      // 0 = intact, 1 = granular debris
};

const DEAD: u32 = 0xffffffffu;

// 48 bytes; matches `GpuMaterial` in solver.rs.
struct Material {
    mu: f32,
    lambda: f32,
    density: f32,
    friction_m: f32,  // M: slope of the critical state line
    beta: f32,        // cohesion ratio
    xi: f32,          // hardening factor
    kappa: f32,       // 2D bulk modulus (also the hardening modulus)
    alpha0: f32,      // initial alpha (for visualisation)
    soften: f32,      // plastic strain from intact to fully damaged
    m_res: f32,       // Drucker–Prager slope of the damaged (granular) material
    _pad0: f32,
    _pad1: f32,
};
