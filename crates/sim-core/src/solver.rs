//! GPU MLS-MPM solver: buffers, pipelines and the substep loop.

use sim_model::{GRAVITY, Scene, Terrain};

use crate::shader;
use crate::timer::GpuTimer;

/// Fixed-point scale for grid sums, in units of the reference particle mass.
/// A node collects ~4 particle masses, so |v| may reach ~5000 m/s before i32 overflow.
const FP_SCALE: f32 = 1.0e5;
const WORKGROUP: u32 = 64;

/// GPU particle layout; must match `Particle` in common.wgsl (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuParticle {
    pub x: [f32; 2],
    pub v: [f32; 2],
    /// APIC affine matrix, column-major.
    pub c: [f32; 4],
    /// Deformation gradient, column-major.
    pub f: [f32; 4],
    pub mass: f32,
    pub vol0: f32,
    pub material: u32,
    pub damage: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTerrain {
    pub slope_tan: f32,
    pub x_toe: f32,
    pub y_flat: f32,
    pub blend: f32,
}

impl From<Terrain> for GpuTerrain {
    fn from(t: Terrain) -> Self {
        Self {
            slope_tan: t.slope_tan,
            x_toe: t.x_toe,
            y_flat: t.y_flat,
            blend: t.blend,
        }
    }
}

/// Must match `SimParams` in mpm.wgsl (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimParams {
    gravity: [f32; 2],
    dx: f32,
    inv_dx: f32,
    dt: f32,
    fp_scale: f32,
    inv_fp_scale: f32,
    num_particles: u32,
    grid_w: u32,
    grid_h: u32,
    mu: f32,
    lambda: f32,
    friction: f32,
    _pad: [f32; 3],
    terrain: GpuTerrain,
}

const _: () = assert!(size_of::<GpuParticle>() == 64);
const _: () = assert!(size_of::<SimParams>() == 80);

pub fn initial_particles(scene: &Scene) -> Vec<GpuParticle> {
    scene
        .particles
        .iter()
        .map(|p| GpuParticle {
            x: p.x,
            v: p.v,
            c: [0.0; 4],
            f: [1.0, 0.0, 0.0, 1.0],
            mass: p.mass,
            vol0: p.vol0,
            material: p.material,
            damage: 0.0,
        })
        .collect()
}

pub struct Solver {
    pub scene: Scene,
    pub num_particles: u32,
    pub particles: wgpu::Buffer,
    initial: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    p2g: wgpu::ComputePipeline,
    grid_update: wgpu::ComputePipeline,
    g2p: wgpu::ComputePipeline,
    grid_nodes: u32,
}

impl Solver {
    pub fn new(device: &wgpu::Device, scene: Scene) -> Self {
        use wgpu::util::DeviceExt;

        let init = initial_particles(&scene);
        let num_particles = init.len() as u32;
        let [grid_w, grid_h] = scene.grid;
        let grid_nodes = grid_w * grid_h;
        let dx = scene.config.dx;

        let params = SimParams {
            gravity: [0.0, -GRAVITY],
            dx,
            inv_dx: 1.0 / dx,
            dt: scene.dt,
            fp_scale: FP_SCALE / scene.mass_ref,
            inv_fp_scale: scene.mass_ref / FP_SCALE,
            num_particles,
            grid_w,
            grid_h,
            mu: scene.mu,
            lambda: scene.lambda,
            friction: scene.config.friction,
            _pad: [0.0; 3],
            terrain: scene.terrain.into(),
        };

        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        // wgpu rejects zero-sized bindings; keep at least one element.
        let placeholder = [GpuParticle::default()];
        let particle_bytes: &[u8] =
            bytemuck::cast_slice(if init.is_empty() { &placeholder } else { &init });
        let particles = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles"),
            contents: particle_bytes,
            usage: storage,
        });
        let initial = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles initial"),
            contents: particle_bytes,
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let grid_fixed = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid fixed-point"),
            size: grid_nodes as u64 * 3 * 4,
            usage: storage,
            mapped_at_creation: false,
        });
        let grid_v = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid velocity"),
            size: grid_nodes as u64 * 8,
            usage: storage,
            mapped_at_creation: false,
        });

        let storage_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mpm"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
            ],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mpm"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: grid_fixed.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: grid_v.as_entire_binding(),
                },
            ],
        });

        let module = shader::module(device, "mpm.wgsl", include_str!("../shaders/mpm.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mpm"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Self {
            num_particles,
            particles,
            initial,
            bind_group,
            p2g: pipeline("p2g"),
            grid_update: pipeline("grid_update"),
            g2p: pipeline("g2p"),
            grid_nodes,
            scene,
        }
    }

    /// Record `substeps` solver steps into a single compute pass.
    pub fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        substeps: u32,
        timer: Option<&mut GpuTimer>,
    ) {
        if substeps == 0 || self.num_particles == 0 {
            return;
        }
        let timestamp_writes = timer.and_then(|t| t.compute_pass());
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mpm"),
            timestamp_writes,
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        let pg = self.num_particles.div_ceil(WORKGROUP);
        let gg = self.grid_nodes.div_ceil(WORKGROUP);
        for _ in 0..substeps {
            pass.set_pipeline(&self.p2g);
            pass.dispatch_workgroups(pg, 1, 1);
            pass.set_pipeline(&self.grid_update);
            pass.dispatch_workgroups(gg, 1, 1);
            pass.set_pipeline(&self.g2p);
            pass.dispatch_workgroups(pg, 1, 1);
        }
    }

    /// Restore the initial particle state. (The grid is cleared by every grid_update.)
    pub fn reset(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.initial, 0, &self.particles, 0, self.particles.size());
    }

    /// Blocking readback of all particles (native only; for tests and tools).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_particles(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<GpuParticle> {
        let size = self.num_particles as u64 * size_of::<GpuParticle>() as u64;
        if size == 0 {
            return Vec::new();
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.particles, 0, &staging, 0, size);
        queue.submit(Some(encoder.finish()));
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map particles"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let out =
            bytemuck::cast_slice(&staging.get_mapped_range(..).expect("mapped range")).to_vec();
        staging.unmap();
        out
    }
}
