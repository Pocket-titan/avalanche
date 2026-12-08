//! GPU MLS-MPM solver: buffers, pipelines, the substep loop, cuts and statistics.

use sim_model::{Controls, GRAVITY, Role, Scene, SnowMaterial, Snowpack, Terrain};

use crate::readback::ReadbackRing;
use crate::shader;
use crate::timer::GpuTimer;

/// Fixed-point scale for grid sums, in units of the reference particle mass.
/// A node collects up to ~8 particle masses (3D), so |v| may reach ~600 m/s before i32 overflow.
const FP_SCALE: f32 = 4.0e5;
const WORKGROUP: u32 = 64;
/// Sparse-grid block edge in nodes; must match `BLOCK` in mpm.wgsl.
const BLOCK: u32 = 8;
/// Maximum cut segments applied per frame.
pub const MAX_SEGMENTS: usize = 64;
/// Speed above which a slab particle counts as "moving" (m/s).
pub const MOVING_SPEED: f32 = 0.5;

/// GPU particle layout; must match `Particle` in common.wgsl (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuParticle {
    pub x: [f32; 2],
    pub v: [f32; 2],
    /// APIC affine matrix, column-major.
    pub c: [f32; 4],
    /// Elastic deformation gradient, column-major.
    pub f: [f32; 4],
    pub vol0: f32,
    pub material: u32,
    /// log of plastic volume change (hardening state).
    pub alpha: f32,
    /// 0 = intact, 1 = granular debris.
    pub damage: f32,
}

/// Must match `Material` in common.wgsl (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMaterial {
    pub mu: f32,
    pub lambda: f32,
    pub density: f32,
    pub friction_m: f32,
    pub beta: f32,
    pub xi: f32,
    pub kappa: f32,
    pub alpha0: f32,
    pub soften: f32,
    pub m_res: f32,
    pub role: u32,
    /// Packed RGBA8 display colour.
    pub color: u32,
}

/// Pack an sRGB colour as RGBA8 (matches WGSL `unpack4x8unorm`).
pub fn pack_color(c: [u8; 3]) -> u32 {
    c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16 | 255 << 24
}

impl GpuMaterial {
    fn new(m: &SnowMaterial, role: Role, color: [u8; 3]) -> Self {
        let (mu, lambda) = m.lame();
        Self {
            mu,
            lambda,
            density: m.density,
            friction_m: m.friction_m,
            beta: m.cohesion_beta,
            xi: m.hardening_xi,
            kappa: m.bulk(),
            alpha0: m.alpha0(),
            soften: m.softening_strain,
            m_res: m.residual_m(),
            role: role as u32,
            color: pack_color(color),
        }
    }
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
        Self { slope_tan: t.slope_tan, x_toe: t.x_toe, y_flat: t.y_flat, blend: t.blend }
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
    friction: f32,
    damping: f32,
    plastic: u32,
    _pad: [f32; 3],
    terrain: GpuTerrain,
}

/// A saw-cut segment in world coordinates. Must match `Segment` in cut.wgsl (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CutSegment {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub radius: f32,
    /// Bit i set = particles of material i are removed.
    pub material_mask: u32,
    pub _pad: [f32; 2],
}

impl CutSegment {
    pub fn new(a: [f32; 2], b: [f32; 2], radius: f32, material_mask: u32) -> Self {
        Self { a, b, radius, material_mask, _pad: [0.0; 2] }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CutParams {
    num_particles: u32,
    num_segments: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StatsParams {
    num_particles: u32,
    moving_speed: f32,
    _pad: [u32; 2],
}

/// Must match `Stats` in stats.wgsl (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuStats {
    pub slab_alive: u32,
    pub slab_moving: u32,
    pub max_speed_bits: u32,
    pub weak_alive: u32,
    pub weak_failed: u32,
    pub removed: u32,
    pub _pad: [u32; 2],
}

impl GpuStats {
    pub fn max_speed(&self) -> f32 {
        f32::from_bits(self.max_speed_bits)
    }

    pub fn moving_fraction(&self) -> f32 {
        if self.slab_alive == 0 { 0.0 } else { self.slab_moving as f32 / self.slab_alive as f32 }
    }

    pub fn weak_failed_fraction(&self) -> f32 {
        if self.weak_alive == 0 { 0.0 } else { self.weak_failed as f32 / self.weak_alive as f32 }
    }
}

const _: () = assert!(size_of::<GpuParticle>() == 64);
const _: () = assert!(size_of::<GpuMaterial>() == 48);
const _: () = assert!(size_of::<SimParams>() == 80);
const _: () = assert!(size_of::<CutSegment>() == 32);
const _: () = assert!(size_of::<GpuStats>() == 32);

/// One GPU material per layer, with its role and display colour.
/// `mats` are the layers' materials as simulated (regularised for the cell size).
pub(crate) fn materials_for<M>(
    layers: &Snowpack,
    mats: &[SnowMaterial],
    make: impl Fn(&SnowMaterial, Role, [u8; 3]) -> M,
) -> Vec<M> {
    let (roles, colors) = (layers.roles(), layers.colors());
    mats.iter().zip(roles).zip(colors).map(|((m, r), c)| make(m, r, c)).collect()
}

pub fn initial_particles(scene: &Scene) -> Vec<GpuParticle> {
    scene
        .particles
        .iter()
        .map(|p| GpuParticle {
            x: p.x,
            v: p.v,
            c: [0.0; 4],
            f: [1.0, 0.0, 0.0, 1.0],
            vol0: p.vol0,
            material: p.material,
            alpha: p.alpha,
            damage: 0.0,
        })
        .collect()
}

fn layout_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

pub(crate) fn uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    layout_entry(binding, wgpu::BufferBindingType::Uniform)
}

pub(crate) fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    layout_entry(binding, wgpu::BufferBindingType::Storage { read_only })
}

/// Build a bind group layout plus one compute pipeline per entry point (2D module).
fn compute_pipelines(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
    entry_points: &[&str],
) -> (wgpu::BindGroupLayout, Vec<wgpu::ComputePipeline>) {
    let module = shader::module(device, label, source);
    pipelines_for_module(device, label, &module, entries, entry_points)
}

/// Build a bind group layout plus one compute pipeline per entry point of `module`.
pub(crate) fn pipelines_for_module(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entries: &[wgpu::BindGroupLayoutEntry],
    entry_points: &[&str],
) -> (wgpu::BindGroupLayout, Vec<wgpu::ComputePipeline>) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipelines = entry_points
        .iter()
        .map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .collect();
    (layout, pipelines)
}

/// Bind buffers to explicit binding numbers.
pub(crate) fn bind_at(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> =
        buffers.iter().map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.as_entire_binding() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

/// Bind buffers to consecutive bindings 0..n.
pub(crate) fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

pub struct Solver {
    pub scene: Scene,
    pub num_particles: u32,
    pub particles: wgpu::Buffer,
    pub materials: wgpu::Buffer,
    /// Restore point for `reset` (initial state, replaced by the settled state).
    snapshot: wgpu::Buffer,
    params: SimParams,
    params_buffer: wgpu::Buffer,
    mpm_group: wgpu::BindGroup,
    p2g: wgpu::ComputePipeline,
    grid_update: wgpu::ComputePipeline,
    g2p: wgpu::ComputePipeline,
    /// Number of BLOCK×BLOCK node blocks (one grid_update workgroup each).
    grid_blocks: u32,

    cut_params: wgpu::Buffer,
    segments: wgpu::Buffer,
    cut_group: wgpu::BindGroup,
    cut: wgpu::ComputePipeline,

    stats_buffer: wgpu::Buffer,
    stats_group: wgpu::BindGroup,
    stats: wgpu::ComputePipeline,
    stats_readback: ReadbackRing,
}

impl Solver {
    pub fn new(device: &wgpu::Device, scene: Scene) -> Self {
        use wgpu::BufferUsages as U;
        use wgpu::util::DeviceExt;
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let empty = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };

        let particles_init = initial_particles(&scene);
        let num_particles = particles_init.len() as u32;
        let [grid_w, grid_h] = scene.grid;
        let grid_nodes = grid_w * grid_h;
        let grid_blocks = grid_w.div_ceil(BLOCK) * grid_h.div_ceil(BLOCK);
        let dx = scene.config.dx;

        // wgpu rejects zero-sized bindings; keep at least one element.
        let placeholder = [GpuParticle::default()];
        let particle_bytes: &[u8] =
            bytemuck::cast_slice(if particles_init.is_empty() { &placeholder } else { &particles_init });
        let particles = init("particles", particle_bytes, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let snapshot = init("particles snapshot", particle_bytes, U::COPY_SRC | U::COPY_DST);
        let mats = materials_for(&scene.config.layers, &scene.config.materials(), GpuMaterial::new);
        let materials = init("materials", bytemuck::cast_slice(&mats), U::STORAGE);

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
            friction: scene.config.ground_friction,
            damping: 1.0,
            plastic: 1,
            _pad: [0.0; 3],
            terrain: scene.terrain.into(),
        };
        let params_buffer = init("sim params", bytemuck::bytes_of(&params), U::UNIFORM | U::COPY_DST);
        let grid_fixed = empty("grid fixed-point", grid_nodes as u64 * 12, U::STORAGE);
        let grid_v = empty("grid velocity", grid_nodes as u64 * 8, U::STORAGE);
        let block_flags = empty("block flags", grid_blocks as u64 * 4, U::STORAGE);

        let (mpm_layout, mut mpm) = compute_pipelines(
            device,
            "mpm.wgsl",
            include_str!("../shaders/mpm.wgsl"),
            &[uniform(0), storage(1, false), storage(2, false), storage(3, false), storage(4, true), storage(5, false)],
            &["p2g", "grid_update", "g2p"],
        );
        let mpm_group =
            bind(device, &mpm_layout, &[&params_buffer, &particles, &grid_fixed, &grid_v, &materials, &block_flags]);
        let g2p = mpm.pop().unwrap();
        let grid_update = mpm.pop().unwrap();
        let p2g = mpm.pop().unwrap();

        let cut_params = empty("cut params", size_of::<CutParams>() as u64, U::UNIFORM | U::COPY_DST);
        let segments = empty("cut segments", (MAX_SEGMENTS * size_of::<CutSegment>()) as u64, U::STORAGE | U::COPY_DST);
        let (cut_layout, mut cut) = compute_pipelines(
            device,
            "cut.wgsl",
            include_str!("../shaders/cut.wgsl"),
            &[uniform(0), storage(1, false), storage(2, true)],
            &["cut"],
        );
        let cut_group = bind(device, &cut_layout, &[&cut_params, &particles, &segments]);

        let stats_params = StatsParams { num_particles, moving_speed: MOVING_SPEED, _pad: [0; 2] };
        let stats_params = init("stats params", bytemuck::bytes_of(&stats_params), U::UNIFORM);
        let stats_buffer = empty("stats", size_of::<GpuStats>() as u64, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let (stats_layout, mut stats) = compute_pipelines(
            device,
            "stats.wgsl",
            include_str!("../shaders/stats.wgsl"),
            &[uniform(0), storage(1, true), storage(2, true), storage(3, false)],
            &["stats_main"],
        );
        let stats_group = bind(device, &stats_layout, &[&stats_params, &particles, &materials, &stats_buffer]);
        let stats_readback = ReadbackRing::new(device, size_of::<GpuStats>() as u64, "stats readback");

        Self {
            num_particles,
            particles,
            materials,
            snapshot,
            params,
            params_buffer,
            mpm_group,
            p2g,
            grid_update,
            g2p,
            grid_blocks,
            cut_params,
            segments,
            cut_group,
            cut: cut.pop().unwrap(),
            stats_buffer,
            stats_group,
            stats: stats.pop().unwrap(),
            stats_readback,
            scene,
        }
    }

    /// Set the time-varying controls (settling schedule) for the next `record`.
    /// Uniform writes apply at submit, so use one set of controls per submission.
    pub fn set_controls(&mut self, queue: &wgpu::Queue, c: Controls) {
        self.params.gravity = [0.0, -GRAVITY * c.gravity_scale];
        self.params.damping = (-c.damping_rate * self.scene.dt).exp();
        self.params.plastic = c.plastic as u32;
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));
    }

    /// Record `substeps` solver steps into a single compute pass.
    pub fn record(&self, encoder: &mut wgpu::CommandEncoder, substeps: u32, timer: Option<&mut GpuTimer>) {
        if substeps == 0 || self.num_particles == 0 {
            return;
        }
        let timestamp_writes = timer.and_then(|t| t.compute_pass("sim"));
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mpm"), timestamp_writes });
        pass.set_bind_group(0, &self.mpm_group, &[]);
        let pg = self.num_particles.div_ceil(WORKGROUP);
        let gg = self.grid_blocks;
        for _ in 0..substeps {
            pass.set_pipeline(&self.p2g);
            pass.dispatch_workgroups(pg, 1, 1);
            pass.set_pipeline(&self.grid_update);
            pass.dispatch_workgroups(gg, 1, 1);
            pass.set_pipeline(&self.g2p);
            pass.dispatch_workgroups(pg, 1, 1);
        }
    }

    /// Remove particles along the given segments (at most `MAX_SEGMENTS` are used).
    pub fn record_cut(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, segments: &[CutSegment]) {
        let segments = &segments[..segments.len().min(MAX_SEGMENTS)];
        if segments.is_empty() || self.num_particles == 0 {
            return;
        }
        let params = CutParams { num_particles: self.num_particles, num_segments: segments.len() as u32, _pad: [0; 2] };
        queue.write_buffer(&self.cut_params, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.segments, 0, bytemuck::cast_slice(segments));
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cut"), timestamp_writes: None });
        pass.set_pipeline(&self.cut);
        pass.set_bind_group(0, &self.cut_group, &[]);
        pass.dispatch_workgroups(self.num_particles.div_ceil(WORKGROUP), 1, 1);
    }

    /// Compute summary statistics and start copying them back (see `stats`).
    pub fn record_stats(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.num_particles == 0 {
            return;
        }
        encoder.clear_buffer(&self.stats_buffer, 0, None);
        {
            let mut pass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("stats"), timestamp_writes: None });
            pass.set_pipeline(&self.stats);
            pass.set_bind_group(0, &self.stats_group, &[]);
            pass.dispatch_workgroups(self.num_particles.div_ceil(WORKGROUP), 1, 1);
        }
        self.stats_readback.copy_from(encoder, &self.stats_buffer);
    }

    /// Call at the start of each frame, before recording.
    pub fn begin_frame(&mut self) {
        self.stats_readback.harvest();
    }

    /// Call after the frame's `queue.submit`.
    pub fn after_submit(&mut self) {
        self.stats_readback.after_submit();
    }

    /// Latest statistics (a few frames old), if any have arrived.
    pub fn stats(&self) -> Option<GpuStats> {
        self.stats_readback.latest().map(bytemuck::pod_read_unaligned)
    }

    /// Save the current particle state as the reset point.
    pub fn save_snapshot(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.particles, 0, &self.snapshot, 0, self.particles.size());
    }

    /// Restore the reset point. (The grid is cleared by every grid_update.)
    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.snapshot, 0, &self.particles, 0, self.particles.size());
        self.stats_readback.clear();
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
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let out = bytemuck::cast_slice(&staging.get_mapped_range(..).expect("mapped range")).to_vec();
        staging.unmap();
        out
    }

    /// Blocking: wait for the GPU and return fresh statistics (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_stats_blocking(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> GpuStats {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.record_stats(&mut encoder);
        queue.submit(Some(encoder.finish()));
        self.after_submit();
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        self.begin_frame();
        self.stats().unwrap_or_default()
    }
}
