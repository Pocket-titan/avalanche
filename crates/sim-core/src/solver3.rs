//! 3D GPU MLS-MPM solver. Same structure and API as the 2D `Solver`.

use sim_model::three::{SPAWN_SLOT, Scene3, Terrain3};
use sim_model::{Controls, GRAVITY, Role, SnowMaterial};

use crate::readback::ReadbackRing;
use crate::shader;
use crate::solver::{
    GpuStats, MAX_SEGMENTS, MOVING_SPEED, bind, bind_at, materials_for, pack_color, pipelines_for_module, storage,
    uniform,
};
use crate::timer::GpuTimer;

const FP_SCALE: f32 = 4.0e5;
const WORKGROUP: u32 = 64;
/// Workgroup size of the p2g/g2p particle kernels; must match PARTICLE_WG in mpm3d.wgsl.
const PARTICLE_WG: u32 = 128;
/// Sparse-grid block edge in nodes; must match `BLOCK` in mpm3d.wgsl.
const BLOCK: u32 = 4;

/// Must match `Particle3` in common3d.wgsl (112 bytes). Matrices are column-major, unpadded.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuParticle3 {
    pub x: [f32; 3],
    pub material: u32,
    pub v: [f32; 3],
    pub damage: f32,
    pub alpha: f32,
    pub vol0: f32,
    pub c: [f32; 9],
    pub f: [f32; 9],
}

impl GpuParticle3 {
    /// Row-major 3x3 view of the column-major F.
    pub fn f_rows(&self) -> [[f32; 3]; 3] {
        let f = &self.f;
        [[f[0], f[3], f[6]], [f[1], f[4], f[7]], [f[2], f[5], f[8]]]
    }
}

/// Must match `Material` in material.wgsl (48 bytes), with 3D constants.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuMaterial3 {
    mu: f32,
    lambda: f32,
    density: f32,
    friction_m: f32,
    beta: f32,
    xi: f32,
    kappa: f32,
    alpha0: f32,
    soften: f32,
    m_res: f32,
    role: u32,
    color: u32,
}

impl GpuMaterial3 {
    fn new(m: &SnowMaterial, role: Role, color: [u8; 3]) -> Self {
        let (mu, lambda) = m.lame();
        Self {
            mu,
            lambda,
            density: m.density,
            friction_m: m.friction_m,
            beta: m.cohesion_beta,
            xi: m.hardening_xi,
            kappa: m.bulk3(),
            alpha0: m.alpha0_3(),
            soften: m.softening_strain,
            m_res: m.residual_m3(),
            role: role as u32,
            color: pack_color(color),
        }
    }
}

/// Must match `Terrain3` in common3d.wgsl (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTerrain3 {
    pub slope_tan: f32,
    pub x_toe: f32,
    pub y_flat: f32,
    pub blend: f32,
    pub bowl: f32,
    pub z_mid: f32,
    pub rough: f32,
    pub rough_kx: f32,
    pub rough_kz: f32,
    /// Heightmap cell size (m); 0 = analytic terrain.
    pub hm_cell: f32,
    /// Heightmap dimensions (stored as f32, exact for any realistic size).
    pub hm_nx: f32,
    pub hm_nz: f32,
}

impl From<&Terrain3> for GpuTerrain3 {
    fn from(t: &Terrain3) -> Self {
        Self {
            slope_tan: t.slope_tan,
            x_toe: t.x_toe,
            y_flat: t.y_flat,
            blend: t.blend,
            bowl: t.bowl,
            z_mid: t.z_mid,
            rough: t.rough,
            rough_kx: t.rough_kx,
            rough_kz: t.rough_kz,
            hm_cell: t.heightmap.as_ref().map_or(0.0, |h| h.cell),
            hm_nx: t.heightmap.as_ref().map_or(0.0, |h| h.nx as f32),
            hm_nz: t.heightmap.as_ref().map_or(0.0, |h| h.nz as f32),
        }
    }
}

/// Must match `SimParams3` in mpm3d.wgsl (112 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimParams3 {
    grid: [u32; 3],
    num_particles: u32,
    dx: f32,
    inv_dx: f32,
    dt: f32,
    fp_scale: f32,
    gravity: f32,
    friction: f32,
    damping: f32,
    plastic: u32,
    debris_m_dyn: f32,
    debris_rate: f32,
    debris_cohesion: f32,
    _pad: f32,
    terrain: GpuTerrain3,
}

/// A 3D saw segment. `a`/`b` lie on the ground surface; particles whose ground projection
/// is within `radius` of the segment and whose depth below the snow surface is ≤ `depth`
/// are removed. Must match `Segment3` in cut3d.wgsl (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CutSegment3 {
    pub a: [f32; 3],
    pub radius: f32,
    pub b: [f32; 3],
    pub depth: f32,
    pub material_mask: u32,
    pub _pad: [u32; 3],
}

impl CutSegment3 {
    pub fn new(a: [f32; 3], b: [f32; 3], radius: f32, depth: f32, material_mask: u32) -> Self {
        Self { a, radius, b, depth, material_mask, _pad: [0; 3] }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CutParams3 {
    num_particles: u32,
    num_segments: u32,
    snow_thickness: f32,
    _pad: u32,
    terrain: GpuTerrain3,
}

/// A trigger applied directly to particles. Must match `ImpulseParams` in impulse3d.wgsl.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Impulse {
    pub center: [f32; 3],
    pub radius: f32,
    pub dir: [f32; 3],
    pub crater: f32,
    pub num_particles: u32,
    /// 0 = explosive, 1 = skier load.
    pub mode: u32,
    pub strength: f32,
    pub _pad: f32,
}

impl Impulse {
    /// Explosive charge at `center`: crater of radius `crater`, radial kick of up to
    /// `speed` m/s fading to zero at `radius`.
    pub fn explosive(center: [f32; 3], crater: f32, radius: f32, speed: f32) -> Self {
        Self { center, radius, dir: [0.0; 3], crater, num_particles: 0, mode: 0, strength: speed, _pad: 0.0 }
    }

    /// Distributed load: velocity change `dv` (m/s) along `dir` within `radius` of `center`.
    pub fn load(center: [f32; 3], radius: f32, dir: [f32; 3], dv: f32) -> Self {
        Self { center, radius, dir, crater: 0.0, num_particles: 0, mode: 1, strength: dv, _pad: 0.0 }
    }
}

/// Must match `SpawnParams` in spawn3d.wgsl.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SpawnParams {
    center: [f32; 3],
    start: u32,
    omega: [f32; 3],
    count: u32,
    velocity: [f32; 3],
    material: u32,
    spacing: f32,
    radius: f32,
    seed: u32,
    _pad: u32,
}

/// Must match `BallParams` in ball3d.wgsl.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BallParams {
    spawn_start: u32,
    slots: u32,
    slot_size: u32,
    core_mat: u32,
    shell_mat: u32,
    frame: u32,
    snow_vol: f32,
    core_volume: f32,
    pickup: f32,
    min_speed: f32,
    max_rms: f32,
    gap: f32,
    max_radius: f32,
    _pad: [u32; 3],
}

/// Snowball pick-up: chance per frame that snowpack snow touching a rolling ball sticks to it.
const BALL_PICKUP: f32 = 0.06;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StatsParams {
    num_particles: u32,
    moving_speed: f32,
    reserve_start: u32,
    ball_mat: u32,
    origin: [f32; 2],
    fall: [f32; 2],
    generation: u32,
    _pad: [u32; 3],
}

/// Front histogram in the flow statistics: bins of `REACH_BIN` m downhill of the trigger.
pub const REACH_BINS: usize = 128;
pub const REACH_BIN: f32 = 0.5;

/// Flow statistics after the shared `GpuStats` in the 3D stats buffer (stats3d.wgsl).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuFlow {
    kinetic: u32,
    moving_mass: u32,
    released_mass: u32,
    generation: u32,
    moving_kinetic: u32,
    _pad: [u32; 3],
    front_hist: [u32; REACH_BINS],
}

/// Snowpack flow statistics (3D), for the status and the statistics plots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowStats {
    /// Kinetic energy of the snowpack (J).
    pub kinetic: f32,
    /// Mass moving faster than `MOVING_SPEED` (kg), and its kinetic energy (J).
    pub moving_mass: f32,
    pub moving_kinetic: f32,
    /// Mass of slab and bed snow broken loose (fully damaged; kg).
    pub released_mass: f32,
    /// The `set_stats_origin` generation the front histogram was measured from.
    pub generation: u32,
    /// Moving snow particles by distance downhill of the last trigger point (along its fall line).
    pub front_hist: [u32; REACH_BINS],
}

impl Default for FlowStats {
    fn default() -> Self {
        Self {
            kinetic: 0.0,
            moving_mass: 0.0,
            moving_kinetic: 0.0,
            released_mass: 0.0,
            generation: 0,
            front_hist: [0; REACH_BINS],
        }
    }
}

impl FlowStats {
    /// Leading edge of the moving snow (m downhill of the trigger): the outer edge of the
    /// furthest bin holding at least `min` moving particles (0 if none).
    pub fn front(&self, min: u32) -> f32 {
        (0..REACH_BINS).rev().find(|&i| self.front_hist[i] >= min).map_or(0.0, |i| (i + 1) as f32 * REACH_BIN)
    }
}

impl From<GpuFlow> for FlowStats {
    fn from(g: GpuFlow) -> Self {
        Self {
            kinetic: g.kinetic as f32 * 0.1,
            moving_mass: g.moving_mass as f32 * 0.1,
            moving_kinetic: g.moving_kinetic as f32 * 0.1,
            released_mass: g.released_mass as f32 * 0.1,
            generation: g.generation,
            front_hist: g.front_hist,
        }
    }
}

const STATS3_SIZE: u64 = (size_of::<GpuStats>() + size_of::<GpuFlow>()) as u64;

const _: () = assert!(size_of::<GpuParticle3>() == 112);
const _: () = assert!(size_of::<SpawnParams>() == 64);
const _: () = assert!(size_of::<BallParams>() == 64);
/// Words per slot in the `balls` buffer; must match SLOT_WORDS in ball3d.wgsl.
const BALL_SLOT_WORDS: u64 = 10;
const _: () = assert!(size_of::<GpuMaterial3>() == 48);
const _: () = assert!(size_of::<GpuTerrain3>() == 48);
const _: () = assert!(size_of::<SimParams3>() == 112);
const _: () = assert!(size_of::<CutSegment3>() == 48);
const _: () = assert!(size_of::<CutParams3>() == 64);

const IDENTITY3: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

pub fn initial_particles3(scene: &Scene3) -> Vec<GpuParticle3> {
    scene
        .particles
        .iter()
        .map(|p| GpuParticle3 {
            x: p.x,
            vol0: p.vol0,
            v: [0.0; 3],
            material: p.material,
            c: [0.0; 9],
            f: IDENTITY3,
            alpha: p.alpha,
            damage: 0.0,
        })
        .collect()
}

pub struct Solver3 {
    pub scene: Scene3,
    pub num_particles: u32,
    pub particles: wgpu::Buffer,
    pub materials: wgpu::Buffer,
    /// Real-terrain heights (one placeholder value when the terrain is analytic).
    pub heightmap: wgpu::Buffer,
    snapshot: wgpu::Buffer,
    params: SimParams3,
    params_buffer: wgpu::Buffer,
    /// Two bind groups with the block-flag buffers swapped; substeps alternate between them.
    mpm_groups: [wgpu::BindGroup; 2],
    parity: std::cell::Cell<usize>,
    p2g: wgpu::ComputePipeline,
    grid_update: wgpu::ComputePipeline,
    g2p2g: wgpu::ComputePipeline,
    /// The grid holds the scatter of the last substep, so the next frame starts with
    /// grid_update. Anything that edits particles between frames (cut, trigger, reset) makes it
    /// stale: the next frame then clears it and scatters afresh.
    grid_stale: std::cell::Cell<bool>,
    /// Block grid dimensions (grid_update dispatch is blocks.x·blocks.y × blocks.z).
    blocks: [u32; 3],

    cut_params: wgpu::Buffer,
    segments: wgpu::Buffer,
    cut_group: wgpu::BindGroup,
    cut: wgpu::ComputePipeline,

    stats_params: wgpu::Buffer,
    stats_buffer: wgpu::Buffer,
    stats_group: wgpu::BindGroup,
    stats: wgpu::ComputePipeline,
    stats_readback: ReadbackRing,

    impulse_params: wgpu::Buffer,
    impulse_group: wgpu::BindGroup,
    impulse: wgpu::ComputePipeline,

    spawn_params: wgpu::Buffer,
    spawn_group: wgpu::BindGroup,
    spawn: wgpu::ComputePipeline,
    /// Next spawn slot to (re)use, and how many slots have been used since the reset: passes
    /// over the particles stop after the last used slot, so the unused reserve costs nothing.
    next_slot: std::cell::Cell<u32>,
    slots_used: std::cell::Cell<u32>,

    ball_params: wgpu::Buffer,
    /// Per slot (BALL_SLOT_WORDS): core sums, carried shell counts and core spread (ball3d.wgsl).
    balls: wgpu::Buffer,
    ball_group: wgpu::BindGroup,
    ball_sum: wgpu::ComputePipeline,
    ball_spread: wgpu::ComputePipeline,
    ball_size: wgpu::ComputePipeline,
    accrete: wgpu::ComputePipeline,
    ball_state: wgpu::ComputePipeline,
    /// A snowball exists; volume (m³) of a fresh ball.
    balls_active: std::cell::Cell<bool>,
    ball_volume: std::cell::Cell<f32>,
    ball_frame: std::cell::Cell<u32>,

    /// Live particles per grid cell (after a 4-word header: grid size, dx), for rendering.
    pub occupancy: wgpu::Buffer,
    occupancy_group: wgpu::BindGroup,
    occupancy_count: wgpu::ComputePipeline,
}

impl Solver3 {
    pub fn new(device: &wgpu::Device, scene: Scene3) -> Self {
        use wgpu::BufferUsages as U;
        use wgpu::util::DeviceExt;
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let empty = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };

        let particles_init = initial_particles3(&scene);
        let num_particles = particles_init.len() as u32;
        let grid = scene.grid;
        let grid_nodes = grid[0] as u64 * grid[1] as u64 * grid[2] as u64;
        let blocks = grid.map(|g| g.div_ceil(BLOCK));
        let num_blocks = blocks[0] * blocks[1] * blocks[2];
        let dx = scene.config.dx;

        let placeholder = [GpuParticle3::default()];
        let particle_bytes: &[u8] =
            bytemuck::cast_slice(if particles_init.is_empty() { &placeholder } else { &particles_init });
        let particles = init("particles3", particle_bytes, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let snapshot = init("particles3 snapshot", particle_bytes, U::COPY_SRC | U::COPY_DST);
        let mut mats = materials_for(&scene.config.layers, &scene.config.materials(), GpuMaterial3::new);
        // Snowballs: the material after the layers (Scene3::snowball_material), snow-white.
        let ball = scene.config.snowball.regularized(scene.config.dx, sim_model::three::SOFTENING_REF_DX3);
        mats.push(GpuMaterial3::new(&ball, Role::Slab, [245, 247, 250]));
        let shell = scene.config.snowball_shell.regularized(scene.config.dx, sim_model::three::SOFTENING_REF_DX3);
        mats.push(GpuMaterial3::new(&shell, Role::Slab, [245, 247, 250]));
        let materials = init("materials3", bytemuck::cast_slice(&mats), U::STORAGE);
        let hm_data: Vec<f32> = scene.terrain.heightmap.as_ref().map_or_else(|| vec![0.0], |h| h.heights.clone());
        let heightmap = init("heightmap", bytemuck::cast_slice(&hm_data), U::STORAGE);

        let params = SimParams3 {
            grid,
            num_particles,
            dx,
            inv_dx: 1.0 / dx,
            dt: scene.dt,
            fp_scale: FP_SCALE / scene.mass_ref,
            gravity: -GRAVITY,
            friction: scene.config.ground_friction,
            damping: 1.0,
            plastic: 1,
            // Same Drucker–Prager slope convention as SnowMaterial::residual_m3.
            debris_m_dyn: 3f32.sqrt() * scene.config.debris_dyn_deg().to_radians().sin(),
            debris_rate: scene.config.debris_weakening_rate,
            debris_cohesion: scene.config.debris_cohesion(),
            _pad: 0.0,
            terrain: (&scene.terrain).into(),
        };
        let params_buffer = init("sim params3", bytemuck::bytes_of(&params), U::UNIFORM | U::COPY_DST);
        let grid_fixed = empty("grid3 fixed-point", grid_nodes * 16, U::STORAGE);
        let grid_v = empty("grid3 velocity", grid_nodes * 16, U::STORAGE);
        let block_flags = [0, 1].map(|_| empty("block3 flags", num_blocks as u64 * 4, U::STORAGE));

        let module = shader::module3(device, "mpm3d.wgsl", include_str!("../shaders/mpm3d.wgsl"));
        let (mpm_layout, mut mpm) = pipelines_for_module(
            device,
            "mpm3d.wgsl",
            &module,
            &[
                uniform(0),
                storage(1, false),
                storage(2, false),
                storage(3, false),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(15, true),
            ],
            &["p2g", "grid_update", "g2p2g"],
        );
        let mpm_groups = [0, 1].map(|k| {
            bind_at(
                device,
                &mpm_layout,
                &[
                    (0, &params_buffer),
                    (1, &particles),
                    (2, &grid_fixed),
                    (3, &grid_v),
                    (4, &materials),
                    (5, &block_flags[k]),
                    (6, &block_flags[1 - k]),
                    (15, &heightmap),
                ],
            )
        });
        let g2p2g = mpm.pop().unwrap();
        let grid_update = mpm.pop().unwrap();
        let p2g = mpm.pop().unwrap();

        let cut_params = empty("cut params3", size_of::<CutParams3>() as u64, U::UNIFORM | U::COPY_DST);
        let segments =
            empty("cut segments3", (MAX_SEGMENTS * size_of::<CutSegment3>()) as u64, U::STORAGE | U::COPY_DST);
        let module = shader::module3(device, "cut3d.wgsl", include_str!("../shaders/cut3d.wgsl"));
        let (cut_layout, mut cut) = pipelines_for_module(
            device,
            "cut3d.wgsl",
            &module,
            &[uniform(0), storage(1, false), storage(2, true), storage(15, true)],
            &["cut"],
        );
        let cut_group =
            bind_at(device, &cut_layout, &[(0, &cut_params), (1, &particles), (2, &segments), (15, &heightmap)]);

        let stats_params = StatsParams {
            num_particles,
            moving_speed: MOVING_SPEED,
            reserve_start: scene.spawn_start(),
            ball_mat: scene.snowball_material(),
            origin: [0.0; 2],
            fall: [1.0, 0.0],
            generation: 0,
            _pad: [0; 3],
        };
        let stats_params = init("stats params3", bytemuck::bytes_of(&stats_params), U::UNIFORM | U::COPY_DST);
        let stats_buffer = empty("stats3", STATS3_SIZE, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let module = shader::module3(device, "stats3d.wgsl", include_str!("../shaders/stats3d.wgsl"));
        let (stats_layout, mut stats) = pipelines_for_module(
            device,
            "stats3d.wgsl",
            &module,
            &[uniform(0), storage(1, true), storage(2, true), storage(3, false)],
            &["stats_main"],
        );
        let stats_group = bind(device, &stats_layout, &[&stats_params, &particles, &materials, &stats_buffer]);
        let stats_readback = ReadbackRing::new(device, STATS3_SIZE, "stats3 readback");

        let impulse_params = empty("impulse params", size_of::<Impulse>() as u64, U::UNIFORM | U::COPY_DST);
        let module = shader::module3(device, "impulse3d.wgsl", include_str!("../shaders/impulse3d.wgsl"));
        let (impulse_layout, mut impulse) =
            pipelines_for_module(device, "impulse3d.wgsl", &module, &[uniform(0), storage(1, false)], &["impulse"]);
        let impulse_group = bind(device, &impulse_layout, &[&impulse_params, &particles]);

        let spawn_params = empty("spawn params", size_of::<SpawnParams>() as u64, U::UNIFORM | U::COPY_DST);
        let module = shader::module3(device, "spawn3d.wgsl", include_str!("../shaders/spawn3d.wgsl"));
        let (spawn_layout, mut spawn) = pipelines_for_module(
            device,
            "spawn3d.wgsl",
            &module,
            &[uniform(0), storage(1, false), storage(2, true)],
            &["spawn"],
        );
        let spawn_group = bind(device, &spawn_layout, &[&spawn_params, &particles, &materials]);

        let ball_params = empty("ball params", size_of::<BallParams>() as u64, U::UNIFORM | U::COPY_DST);
        let balls =
            empty("balls", scene.config.spawn_slots.max(1) as u64 * BALL_SLOT_WORDS * 4, U::STORAGE | U::COPY_DST);
        let ball_states = empty("ball state", scene.config.spawn_slots.max(1) as u64 * 32, U::STORAGE);
        let module = shader::module3(device, "ball3d.wgsl", include_str!("../shaders/ball3d.wgsl"));
        let (ball_layout, mut ball_pipes) = pipelines_for_module(
            device,
            "ball3d.wgsl",
            &module,
            &[uniform(0), storage(1, false), storage(2, true), storage(3, false), storage(4, false)],
            &["ball_sum", "ball_spread", "ball_state", "ball_size", "accrete"],
        );
        let ball_group = bind(device, &ball_layout, &[&ball_params, &particles, &materials, &balls, &ball_states]);

        let mut header = grid.to_vec();
        header.push(scene.config.dx.to_bits());
        header.resize(4 + grid_nodes as usize, 0);
        let occupancy = init("occupancy3", bytemuck::cast_slice(&header), U::STORAGE | U::COPY_DST);
        let module = shader::module3(device, "occupancy3d.wgsl", include_str!("../shaders/occupancy3d.wgsl"));
        let (occupancy_layout, mut occupancy_count) = pipelines_for_module(
            device,
            "occupancy3d.wgsl",
            &module,
            &[storage(0, true), storage(1, false)],
            &["count"],
        );
        let occupancy_group = bind(device, &occupancy_layout, &[&particles, &occupancy]);

        Self {
            num_particles,
            particles,
            materials,
            heightmap,
            snapshot,
            params,
            params_buffer,
            mpm_groups,
            parity: std::cell::Cell::new(0),
            p2g,
            grid_update,
            g2p2g,
            grid_stale: std::cell::Cell::new(true),
            blocks,
            cut_params,
            segments,
            cut_group,
            cut: cut.pop().unwrap(),
            stats_params,
            stats_buffer,
            stats_group,
            stats: stats.pop().unwrap(),
            stats_readback,
            impulse_params,
            impulse_group,
            impulse: impulse.pop().unwrap(),
            spawn_params,
            spawn_group,
            spawn: spawn.pop().unwrap(),
            next_slot: std::cell::Cell::new(0),
            slots_used: std::cell::Cell::new(0),
            ball_params,
            balls,
            ball_group,
            accrete: ball_pipes.pop().unwrap(),
            ball_size: ball_pipes.pop().unwrap(),
            ball_state: ball_pipes.pop().unwrap(),
            ball_spread: ball_pipes.pop().unwrap(),
            ball_sum: ball_pipes.pop().unwrap(),
            balls_active: std::cell::Cell::new(false),
            ball_volume: std::cell::Cell::new(0.0),
            ball_frame: std::cell::Cell::new(0),
            occupancy,
            occupancy_group,
            occupancy_count: occupancy_count.pop().unwrap(),
            scene,
        }
    }

    pub fn set_controls(&mut self, queue: &wgpu::Queue, c: Controls) {
        self.params.gravity = -GRAVITY * c.gravity_scale;
        self.params.damping = (-c.damping_rate * self.scene.dt).exp();
        self.params.plastic = c.plastic as u32;
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));
    }

    pub fn record(&self, encoder: &mut wgpu::CommandEncoder, substeps: u32, timer: Option<&mut GpuTimer>) {
        if substeps == 0 || self.num_particles == 0 {
            return;
        }
        let timestamp_writes = timer.and_then(|t| t.compute_pass("sim"));
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mpm3d"), timestamp_writes });
        let pg = self.active_particles().div_ceil(PARTICLE_WG);
        let blocks = (self.blocks[0] * self.blocks[1], self.blocks[2]);
        // Per substep: grid_update + fused g2p2g (one particle read/write per substep). The last
        // g2p2g's scatter carries over to the next frame, unless particles were edited since.
        // Each grid_update + scatter pair flips the block-flag buffers.
        let flip = |pass: &mut wgpu::ComputePass| {
            let k = self.parity.get();
            self.parity.set(1 - k);
            pass.set_bind_group(0, &self.mpm_groups[k], &[]);
        };
        if self.grid_stale.replace(false) {
            // grid_update consumes (zeroes) whatever is on the grid; its velocities are unused.
            flip(&mut pass);
            pass.set_pipeline(&self.grid_update);
            pass.dispatch_workgroups(blocks.0, blocks.1, 1);
            pass.set_pipeline(&self.p2g);
            pass.dispatch_workgroups(pg, 1, 1);
        }
        for _ in 0..substeps {
            flip(&mut pass);
            pass.set_pipeline(&self.grid_update);
            pass.dispatch_workgroups(blocks.0, blocks.1, 1);
            pass.set_pipeline(&self.g2p2g);
            pass.dispatch_workgroups(pg, 1, 1);
        }
    }

    pub fn record_cut(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, segments: &[CutSegment3]) {
        let segments = &segments[..segments.len().min(MAX_SEGMENTS)];
        if segments.is_empty() || self.num_particles == 0 {
            return;
        }
        let params = CutParams3 {
            num_particles: self.num_particles,
            num_segments: segments.len() as u32,
            snow_thickness: self.scene.config.total_thickness(),
            _pad: 0,
            terrain: (&self.scene.terrain).into(),
        };
        queue.write_buffer(&self.cut_params, 0, bytemuck::bytes_of(&params));
        self.grid_stale.set(true);
        queue.write_buffer(&self.segments, 0, bytemuck::cast_slice(segments));
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cut3d"), timestamp_writes: None });
        pass.set_pipeline(&self.cut);
        pass.set_bind_group(0, &self.cut_group, &[]);
        pass.dispatch_workgroups(self.active_particles().div_ceil(WORKGROUP), 1, 1);
    }

    /// Apply a trigger (explosive or load). One per submission: the parameters are a uniform.
    pub fn record_impulse(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, impulse: Impulse) {
        if self.num_particles == 0 {
            return;
        }
        let p = Impulse { num_particles: self.num_particles, ..impulse };
        queue.write_buffer(&self.impulse_params, 0, bytemuck::bytes_of(&p));
        self.grid_stale.set(true);
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("impulse3d"), timestamp_writes: None });
        pass.set_pipeline(&self.impulse);
        pass.set_bind_group(0, &self.impulse_group, &[]);
        pass.dispatch_workgroups(self.active_particles().div_ceil(WORKGROUP), 1, 1);
    }

    pub fn record_stats(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.num_particles == 0 {
            return;
        }
        encoder.clear_buffer(&self.stats_buffer, 0, None);
        {
            let mut pass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("stats3d"), timestamp_writes: None });
            pass.set_pipeline(&self.stats);
            pass.set_bind_group(0, &self.stats_group, &[]);
            pass.dispatch_workgroups(self.active_particles().div_ceil(WORKGROUP), 1, 1);
        }
        self.stats_readback.copy_from(encoder, &self.stats_buffer);
    }

    /// Spawn a snowball of `radius` (m) centred at `center`, moving at `velocity` and spinning at
    /// `omega` (rad/s; `n × v / radius` makes it roll without slipping on a surface with normal n).
    /// It is made of the scene's snowball material, sampled twice as finely as the snowpack (up to
    /// a 16³ lattice) so a 1 m ball is round. Uses the reserved particle slots in turn (the
    /// oldest ball is replaced once all are in use); returns false when the scene has none.
    pub fn record_snowball(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        center: [f32; 3],
        radius: f32,
        velocity: [f32; 3],
        omega: [f32; 3],
    ) -> bool {
        let slots = self.scene.config.spawn_slots;
        if slots == 0 {
            return false;
        }
        let spacing = (0.5 * self.scene.config.dx / self.scene.config.ppc_axis as f32).max(2.0 * radius / 16.0);
        let slot = self.next_slot.get();
        self.next_slot.set((slot + 1) % slots);
        self.slots_used.set(self.slots_used.get().max(slot + 1));
        let params = SpawnParams {
            center,
            start: self.scene.spawn_start() + slot * SPAWN_SLOT,
            omega,
            count: SPAWN_SLOT,
            velocity,
            material: self.scene.snowball_material(),
            spacing,
            radius,
            seed: slot,
            _pad: 0,
        };
        queue.write_buffer(&self.spawn_params, 0, bytemuck::bytes_of(&params));
        encoder.clear_buffer(&self.balls, slot as u64 * BALL_SLOT_WORDS * 4, Some(BALL_SLOT_WORDS * 4));
        self.balls_active.set(true);
        self.ball_volume.set(4.0 / 3.0 * std::f32::consts::PI * radius.powi(3));
        self.grid_stale.set(true);
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("spawn3d"), timestamp_writes: None });
        pass.set_pipeline(&self.spawn);
        pass.set_bind_group(0, &self.spawn_group, &[]);
        pass.dispatch_workgroups(SPAWN_SLOT.div_ceil(64), 1, 1);
        true
    }

    /// Snowballs pick up snow (ball3d.wgsl): snowpack snow touching a rolling ball sticks to it as
    /// shell snow, so the ball grows. Once per frame while a snowball exists; no-op otherwise.
    pub fn record_balls(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
        let slots = self.slots_used.get();
        if !self.balls_active.get() || slots == 0 {
            return;
        }
        let frame = self.ball_frame.get().wrapping_add(1);
        self.ball_frame.set(frame);
        let spacing = self.scene.config.dx / self.scene.config.ppc_axis as f32;
        let r0 = (self.ball_volume.get() * 3.0 / (4.0 * std::f32::consts::PI)).cbrt();
        let params = BallParams {
            spawn_start: self.scene.spawn_start(),
            slots,
            slot_size: SPAWN_SLOT,
            core_mat: self.scene.snowball_material(),
            shell_mat: self.scene.shell_material(),
            frame,
            snow_vol: spacing.powi(3),
            core_volume: self.ball_volume.get(),
            pickup: BALL_PICKUP,
            // Only a rolling, intact ball picks up snow: not the slow remains of one that broke.
            min_speed: 1.5,
            // An intact sphere has rms radius √(3/5)·r ≈ 0.77 r.
            max_rms: 0.9 * r0,
            gap: 1.3 * self.scene.config.dx,
            max_radius: 1.6 * r0,
            _pad: [0; 3],
        };
        queue.write_buffer(&self.ball_params, 0, bytemuck::bytes_of(&params));
        // Clear this frame's words per slot: sums, this frame's carried count, spread. Last frame's
        // carried count (the other parity) is kept: it sets the radius for counting.
        let now = 7 + (frame & 1) as u64;
        for s in 0..slots as u64 {
            let base = s * BALL_SLOT_WORDS * 4;
            encoder.clear_buffer(&self.balls, base, Some(7 * 4));
            encoder.clear_buffer(&self.balls, base + now * 4, Some(4));
            encoder.clear_buffer(&self.balls, base + 9 * 4, Some(4));
        }
        // Materials change mass (density): the fused scatter of the next substep must be redone.
        self.grid_stale.set(true);
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ball3d"), timestamp_writes: None });
        pass.set_bind_group(0, &self.ball_group, &[]);
        let reserve = (slots * SPAWN_SLOT).div_ceil(64);
        pass.set_pipeline(&self.ball_sum);
        pass.dispatch_workgroups(reserve, 1, 1);
        pass.set_pipeline(&self.ball_spread);
        pass.dispatch_workgroups(reserve, 1, 1);
        pass.set_pipeline(&self.ball_state);
        pass.dispatch_workgroups(slots.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.ball_size);
        pass.dispatch_workgroups(self.scene.spawn_start().div_ceil(64), 1, 1);
        pass.set_pipeline(&self.accrete);
        pass.dispatch_workgroups(self.scene.spawn_start().div_ceil(64), 1, 1);
    }

    /// Recount live particles per grid cell (renderer culling of buried particles).
    pub fn record_occupancy(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.occupancy, 16, None);
        if self.num_particles == 0 {
            return;
        }
        let mut pass = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("occupancy3d"), timestamp_writes: None });
        pass.set_pipeline(&self.occupancy_count);
        pass.set_bind_group(0, &self.occupancy_group, &[]);
        pass.dispatch_workgroups(self.active_particles().div_ceil(256), 1, 1);
    }

    /// Particles the passes need to visit: the snowpack plus the spawn slots used since the
    /// reset (the rest of the reserve is all DEAD).
    pub fn active_particles(&self) -> u32 {
        (self.scene.spawn_start() + self.slots_used.get() * SPAWN_SLOT).min(self.num_particles)
    }

    pub fn begin_frame(&mut self) {
        self.stats_readback.harvest();
    }

    pub fn after_submit(&mut self) {
        self.stats_readback.after_submit();
    }

    pub fn stats(&self) -> Option<GpuStats> {
        self.stats_readback.latest().map(|b| bytemuck::pod_read_unaligned(&b[..size_of::<GpuStats>()]))
    }

    pub fn flow_stats(&self) -> Option<FlowStats> {
        self.stats_readback
            .latest()
            .map(|b| bytemuck::pod_read_unaligned::<GpuFlow>(&b[size_of::<GpuStats>()..STATS3_SIZE as usize]).into())
    }

    /// Measure the front from this point (x, z) on, along the fall line there.
    /// Statistics measured from it carry `generation`.
    pub fn set_stats_origin(&self, queue: &wgpu::Queue, origin: [f32; 2], generation: u32) {
        let g = self.scene.terrain.gradient(origin[0], origin[1]);
        let len = (g[0] * g[0] + g[1] * g[1]).sqrt();
        let fall = if len > 1e-3 { [-g[0] / len, -g[1] / len] } else { [1.0, 0.0] };
        queue.write_buffer(&self.stats_params, 16, bytemuck::cast_slice(&[origin[0], origin[1], fall[0], fall[1]]));
        queue.write_buffer(&self.stats_params, 32, bytemuck::bytes_of(&generation));
    }

    pub fn save_snapshot(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.particles, 0, &self.snapshot, 0, self.particles.size());
    }

    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.snapshot, 0, &self.particles, 0, self.particles.size());
        self.balls_active.set(false);
        self.slots_used.set(0);
        self.next_slot.set(0);
        self.grid_stale.set(true);
        self.stats_readback.clear();
    }

    /// Time each kernel separately over `n` dispatches (ms per dispatch: p2g, grid_update, g2p2g).
    /// Native only. Clobbers the simulation state: rebuild the solver afterwards.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn profile_kernels(&self, device: &wgpu::Device, queue: &wgpu::Queue, n: u32) -> [f64; 3] {
        let pg = self.num_particles.div_ceil(PARTICLE_WG);
        let blocks = [self.blocks[0] * self.blocks[1], self.blocks[2], 1];
        let mut out = [0.0; 3];
        for (k, (pipeline, groups)) in
            [(&self.p2g, [pg, 1, 1]), (&self.grid_update, blocks), (&self.g2p2g, [pg, 1, 1])].into_iter().enumerate()
        {
            let run = |count: u32| {
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_bind_group(0, &self.mpm_groups[0], &[]);
                    pass.set_pipeline(pipeline);
                    for _ in 0..count {
                        // grid_update needs flagged blocks to do real work: keep p2g's flags.
                        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                    }
                }
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            };
            run(2);
            let t0 = std::time::Instant::now();
            run(n);
            out[k] = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        }
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_particles(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<GpuParticle3> {
        let size = self.num_particles as u64 * size_of::<GpuParticle3>() as u64;
        if size == 0 {
            return Vec::new();
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle3 readback"),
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
