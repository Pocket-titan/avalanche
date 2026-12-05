// Particles per grid cell, for the renderer's buried-particle culling (render3d.wgsl `buried`).
// occupancy[0..4] = grid size x, y, z and bitcast dx (written once); counts follow.

@group(0) @binding(0) var<storage, read> particles: array<Particle3>;
@group(0) @binding(1) var<storage, read_write> occupancy: array<atomic<u32>>;

@compute @workgroup_size(256)
fn count(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&particles) {
        return;
    }
    let p = particles[i];
    if p.material == DEAD {
        return;
    }
    let g = vec3<u32>(atomicLoad(&occupancy[0]), atomicLoad(&occupancy[1]), atomicLoad(&occupancy[2]));
    let dx = bitcast<f32>(atomicLoad(&occupancy[3]));
    let c = min(vec3<u32>(max(p.x / dx, vec3<f32>(0.0))), g - 1u);
    atomicAdd(&occupancy[4u + (c.z * g.y + c.y) * g.x + c.x], 1u);
}
