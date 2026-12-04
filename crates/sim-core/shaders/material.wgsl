// Shared by 2D and 3D shaders: material table entry and the removed-particle marker.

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
    role: u32,        // 0 bed, 1 weak layer, 2 slab (see sim-model Role)
    color: u32,       // display colour, packed RGBA8 (sRGB)
};

const ROLE_WEAK: u32 = 1u;
const ROLE_SLAB: u32 = 2u;

/// Display colour of a material, converted from sRGB to linear.
fn material_color(m: Material) -> vec3<f32> {
    let c = unpack4x8unorm(m.color).rgb;
    return pow(c, vec3<f32>(2.2));
}
