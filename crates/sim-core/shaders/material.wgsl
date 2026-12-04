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
    _pad0: f32,
    _pad1: f32,
};
