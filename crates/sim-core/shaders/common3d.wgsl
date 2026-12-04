// 3D definitions, prepended (after material.wgsl) to every 3D shader module.
// Terrain functions mirror sim-model's `Terrain3` exactly; keep them in sync.
// Axes: x = down the fall line, y = up, z = across the slope.

// 48 bytes; matches `GpuTerrain3`.
struct Terrain3 {
    slope_tan: f32,
    x_toe: f32,
    y_flat: f32,
    blend: f32,
    bowl: f32,
    z_mid: f32,
    rough: f32,
    rough_kx: f32,
    rough_kz: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

fn t3_line(t: Terrain3, x: f32) -> f32 {
    return t.y_flat + t.slope_tan * (t.x_toe - x);
}

fn t3_weight(t: Terrain3, x: f32) -> f32 {
    return clamp(0.5 + 0.5 * (t3_line(t, x) - t.y_flat) / t.blend, 0.0, 1.0);
}

fn t3_height(t: Terrain3, x: f32, z: f32) -> f32 {
    let a = t3_line(t, x);
    let b = t.y_flat;
    let h = t3_weight(t, x);
    let profile = b + (a - b) * h + t.blend * h * (1.0 - h);
    let dz = z - t.z_mid;
    return profile + t.bowl * dz * dz + t.rough * sin(t.rough_kx * x) * sin(t.rough_kz * z);
}

fn t3_gradient(t: Terrain3, x: f32, z: f32) -> vec2<f32> {
    return vec2<f32>(
        -t.slope_tan * t3_weight(t, x) + t.rough * t.rough_kx * cos(t.rough_kx * x) * sin(t.rough_kz * z),
        2.0 * t.bowl * (z - t.z_mid) + t.rough * t.rough_kz * sin(t.rough_kx * x) * cos(t.rough_kz * z),
    );
}

fn t3_sdf(t: Terrain3, p: vec3<f32>) -> f32 {
    let g = t3_gradient(t, p.x, p.z);
    return (p.y - t3_height(t, p.x, p.z)) / sqrt(1.0 + dot(g, g));
}

fn t3_normal(t: Terrain3, x: f32, z: f32) -> vec3<f32> {
    let g = t3_gradient(t, x, z);
    return normalize(vec3<f32>(-g.x, 1.0, -g.y));
}

// 160 bytes; matches `GpuParticle3` in solver3.rs.
struct Particle3 {
    x: vec3<f32>,
    vol0: f32,
    v: vec3<f32>,
    material: u32,
    C: mat3x3<f32>,       // APIC affine velocity
    F: mat3x3<f32>,       // elastic deformation gradient
    alpha: f32,
    damage: f32,
    tau_off: vec2<f32>,   // Kirchhoff stress τ02, τ12 (computed in g2p, used by p2g)
    tau_diag: vec3<f32>,  // τ00, τ11, τ22
    tau01: f32,
};

fn particle_tau(p: Particle3) -> mat3x3<f32> {
    return mat3x3<f32>(
        vec3<f32>(p.tau_diag.x, p.tau01, p.tau_off.x),
        vec3<f32>(p.tau01, p.tau_diag.y, p.tau_off.y),
        vec3<f32>(p.tau_off.x, p.tau_off.y, p.tau_diag.z),
    );
}
