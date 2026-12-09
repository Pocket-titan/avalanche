//! Core of the avalanche simulator: GPU setup, the MPM solvers (2D and 3D), and rendering.
//!
//! This crate is platform-agnostic. `sim-native` and `sim-wasm` create a
//! `wgpu::Surface` for their window/canvas and hand it to [`Simulator::new`].
//! Headless users (tests, benchmarks) use [`GpuContext`] + [`Solver`]/[`Solver3`] directly.

mod gpu;
mod readback;
mod render;
mod render3;
mod shader;
mod solver;
mod solver3;
mod timer;

pub use gpu::{GpuContext, InitError, Presenter};
pub use render::{Camera, ColorMode};
pub use render3::Camera3;

pub use sim_model::three::{Scene3, Scene3Config};
pub use sim_model::{Controls, Scene, SceneConfig};
pub use solver::{CutSegment, GpuParticle, GpuStats, MAX_SEGMENTS, MOVING_SPEED, Solver, initial_particles};
pub use solver3::{CutSegment3, FlowStats, GpuParticle3, Impulse, Solver3, initial_particles3};
pub use timer::GpuTimer;

/// Without GPU timestamps, substeps grow while frames are faster than this (ms, ~50 fps)…
const BLIND_FAST_MS: f32 = 20.0;
/// …and shrink while slower than this (~36 fps).
const BLIND_SLOW_MS: f32 = 28.0;

use render::Renderer;
pub use render3::Renderer3;

/// Which simulation the [`Simulator`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dim {
    /// Slope cross-section (validated physics, fast).
    Two,
    /// Full 3D slope in an isometric diorama view.
    #[default]
    Three,
}

/// High-level state of the snowpack, derived from the GPU statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum Status {
    /// Initial settling phase (gravity ramp, no plasticity); cuts are ignored.
    #[default]
    Settling,
    Stable,
    /// Weak-layer failure is spreading but the slab hasn't released yet.
    Cracking,
    /// A substantial part of the slab is moving.
    Avalanche,
    /// An avalanche released since the last trigger and has come to rest.
    Stopped,
    /// The weak layer fractured since the last trigger, but the slab stayed put.
    Held,
}

/// Brush for cutting with the pointer.
#[derive(Debug, Clone, Copy)]
pub struct Brush {
    /// Radius when tapping/dragging (m). In 3D this is the lateral half-width of the cut.
    pub radius: f32,
    /// 2D: extra radius per second while held (m/s).
    pub growth: f32,
    pub max_radius: f32,
    /// 3D: initial cut depth below the snow surface (m).
    pub depth: f32,
    /// 3D: extra depth per second while held (m/s): hold to cut deeper.
    pub depth_growth: f32,
    /// Saw only the weak layer(s), like a Propagation Saw Test, instead of everything.
    pub weak_only: bool,
}

impl Default for Brush {
    fn default() -> Self {
        Self { radius: 0.12, growth: 0.4, max_radius: 0.8, depth: 0.3, depth_growth: 1.0, weak_only: false }
    }
}

/// What the pointer does on the snow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tool {
    /// Drag to saw (2D and 3D).
    #[default]
    Saw,
    /// Draw a route; a skier then skis it, carving a track and loading the snowpack (3D).
    Skier,
    /// Click to set off a charge (3D).
    Explosive,
    /// Click to drop a sticky snowball onto the slope; it rolls down (3D).
    Snowball,
}

/// Skier load: ~80 kg + skis, spread through the top of the snowpack under the skis.
/// Snowball radius, drop height of its underside above the snow and initial rolling speed.
const SNOWBALL_RADIUS: f32 = 0.5; // m: a 1 m ball, ~200 kg
const SNOWBALL_DROP: f32 = 0.3; // m
const SNOWBALL_SPEED: f32 = 1.0; // m/s down the fall line, already rolling
/// Frames drawn after the last visible change while asleep: TAA blends 10% per frame.
const TAA_SETTLE_FRAMES: u32 = 24;
const SKIER_SPEED: f32 = 6.0; // m/s
const SKIER_RADIUS: f32 = 0.7; // m
const SKIER_DEPTH: f32 = 0.3; // load centre below the snow surface (m)
const SKIER_ACCEL: f32 = 30.0; // m/s² on the snow in the footprint (≈ 800 N over ~25 kg)
/// The track the skis carve into the surface as the skier passes: half-width and depth (m).
const SKIER_TRACK_RADIUS: f32 = 0.3;
const SKIER_TRACK_DEPTH: f32 = 0.2;

struct Skier {
    path: Vec<[f32; 3]>,
    /// Distance travelled along the path (m).
    s: f32,
    recording: bool,
}

impl Skier {
    fn length(&self) -> f32 {
        self.path.windows(2).map(|w| dist(w[0], w[1])).sum()
    }

    fn position(&self) -> Option<[f32; 3]> {
        let mut left = self.s;
        for w in self.path.windows(2) {
            let l = dist(w[0], w[1]);
            if left <= l {
                let t = if l > 0.0 { left / l } else { 0.0 };
                return Some([0, 1, 2].map(|k| w[0][k] + t * (w[1][k] - w[0][k])));
            }
            left -= l;
        }
        None
    }

    /// The part of the track still ahead of the skier (the whole track while it's being drawn).
    fn remaining(&self) -> Vec<[f32; 3]> {
        if self.recording {
            return self.path.clone();
        }
        let Some(here) = self.position() else { return Vec::new() };
        let mut left = self.s;
        let mut out = vec![here];
        for w in self.path.windows(2) {
            left -= dist(w[0], w[1]);
            if left < 0.0 {
                out.push(w[1]);
            }
        }
        out
    }
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Where to drop a repeat snowball near `at`: the pointer position itself, or the nearest spot
/// across the slope (alternating sides) that is clear of the balls dropped recently. Holding still
/// thus lays a row of balls instead of piling them into one blob. None if the slope is full.
fn free_ball_spot(scene: &Scene3, at: [f32; 3], recent: &[([f32; 3], f32)]) -> Option<[f32; 3]> {
    let gap = 2.2 * SNOWBALL_RADIUS;
    let margin = SNOWBALL_RADIUS + 3.0 * scene.config.dx;
    let width = scene.config.domain[2];
    let ground = |z: f32| scene.terrain.height(at[0], z);
    (0..12u32)
        .map(|i| {
            let k = i.div_ceil(2) as f32;
            if i % 2 == 1 { k } else { -k }
        })
        .map(|k| at[2] + k * gap)
        .filter(|z| (margin..=width - margin).contains(z))
        .map(|z| [at[0], at[1] + ground(z) - ground(at[2]), z])
        .find(|&c| recent.iter().all(|&(d, _)| dist(c, d) >= gap))
}

struct PointerState {
    /// Last point on the snow (world); None if the pointer missed the snowpack (3D).
    last: Option<[f32; 3]>,
    held: f32,
    /// Held time (s) at which the next snowball drops while the button stays down.
    next_ball: f32,
    /// Balls dropped during this hold: (point on the snow, held time when dropped).
    drops: Vec<([f32; 3], f32)>,
}

/// Holding the pointer down with the snowball tool drops another ball this often (s).
const SNOWBALL_REPEAT: f32 = 0.5;
/// A ball dropped less than this long ago (s) may not have rolled clear of its drop point yet;
/// the next one goes beside it instead of merging into it.
const SNOWBALL_CLEAR_TIME: f32 = 1.2;

/// Per-frame statistics exposed to the UI.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameStats {
    /// Total GPU time of all timed passes, in ms (None until timestamps are available).
    pub gpu_ms: Option<f32>,
    pub frame: u64,
    pub particles: u32,
    /// Grid size in nodes (z = 1 in 2D).
    pub grid: [u32; 3],
    /// Substeps run in the last frame.
    pub substeps: u32,
    pub dt: f32,
    /// Simulated time since the last reset (s).
    pub sim_time: f32,
    pub settle_time: f32,
    /// True if the last frame hit the substep cap (simulation running slower than real time).
    pub throttled: bool,
    pub status: Status,
    /// Latest GPU statistics (a few frames old).
    pub gpu: GpuStats,
    /// Current brush radius (m).
    pub brush_radius: f32,
    /// Current cut depth (3D, m).
    pub brush_depth: f32,
    pub dim: Dim,
    /// Simulation at rest (sleeping) until something happens.
    pub asleep: bool,
    /// Simulated time per real time over the last frame (1 = real time, 0 = paused/asleep).
    pub realtime: f32,
}

/// What the frame loop needs from a solver, independent of dimension.
trait SolverOps {
    fn dt(&self) -> f32;
    fn settle_time(&self) -> f32;
    fn controls_at(&self, t: f32) -> Controls;
    fn set_controls(&mut self, queue: &wgpu::Queue, c: Controls);
    fn record(&self, encoder: &mut wgpu::CommandEncoder, substeps: u32, timer: Option<&mut GpuTimer>);
    fn record_stats(&mut self, encoder: &mut wgpu::CommandEncoder);
    fn begin_frame(&mut self);
    fn after_submit(&mut self);
    fn stats(&self) -> Option<GpuStats>;
    fn save_snapshot(&self, encoder: &mut wgpu::CommandEncoder);
    fn reset(&mut self, encoder: &mut wgpu::CommandEncoder);
    fn num_particles(&self) -> u32;
    fn grid(&self) -> [u32; 3];
}

macro_rules! impl_solver_ops {
    ($t:ty, $grid:expr) => {
        impl SolverOps for $t {
            fn dt(&self) -> f32 {
                self.scene.dt
            }
            fn settle_time(&self) -> f32 {
                self.scene.config.settle_time
            }
            fn controls_at(&self, t: f32) -> Controls {
                self.scene.config.controls_at(t)
            }
            fn set_controls(&mut self, queue: &wgpu::Queue, c: Controls) {
                <$t>::set_controls(self, queue, c)
            }
            fn record(&self, encoder: &mut wgpu::CommandEncoder, substeps: u32, timer: Option<&mut GpuTimer>) {
                <$t>::record(self, encoder, substeps, timer)
            }
            fn record_stats(&mut self, encoder: &mut wgpu::CommandEncoder) {
                <$t>::record_stats(self, encoder)
            }
            fn begin_frame(&mut self) {
                <$t>::begin_frame(self)
            }
            fn after_submit(&mut self) {
                <$t>::after_submit(self)
            }
            fn stats(&self) -> Option<GpuStats> {
                <$t>::stats(self)
            }
            fn save_snapshot(&self, encoder: &mut wgpu::CommandEncoder) {
                <$t>::save_snapshot(self, encoder)
            }
            fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
                <$t>::reset(self, encoder)
            }
            fn num_particles(&self) -> u32 {
                self.num_particles
            }
            fn grid(&self) -> [u32; 3] {
                $grid(&self.scene.grid)
            }
        }
    };
}

impl_solver_ops!(Solver, |g: &[u32; 2]| [g[0], g[1], 1]);
impl_solver_ops!(Solver3, |g: &[u32; 3]| *g);

// Only one World exists at a time, so the size difference between variants doesn't matter.
#[allow(clippy::large_enum_variant)]
enum World {
    Two { solver: Solver, renderer: Renderer, camera: Camera, pending: Vec<CutSegment> },
    Three { solver: Solver3, renderer: Renderer3, camera: Camera3, pending: Vec<CutSegment3> },
}

impl World {
    fn solver(&self) -> &dyn SolverOps {
        match self {
            World::Two { solver, .. } => solver,
            World::Three { solver, .. } => solver,
        }
    }

    fn solver_mut(&mut self) -> &mut dyn SolverOps {
        match self {
            World::Two { solver, .. } => solver,
            World::Three { solver, .. } => solver,
        }
    }

    fn dim(&self) -> Dim {
        match self {
            World::Two { .. } => Dim::Two,
            World::Three { .. } => Dim::Three,
        }
    }

    fn clear_pending(&mut self) {
        match self {
            World::Two { pending, .. } => pending.clear(),
            World::Three { pending, .. } => pending.clear(),
        }
    }
}

pub struct Simulator {
    ctx: GpuContext,
    presenter: Presenter,
    world: World,
    config2: SceneConfig,
    config3: Scene3Config,
    timer: Option<GpuTimer>,
    paused: bool,
    pending_reset: bool,
    color_mode: ColorMode,
    /// Hard upper bound on substeps per frame.
    pub max_substeps: u32,
    /// GPU time budget per frame (ms). Substeps are capped to fit it, so a heavy scene runs
    /// in slow motion instead of falling into a spiral of ever-longer frames.
    pub gpu_budget_ms: f32,
    /// Smoothed GPU cost of one substep (ms), from GPU timestamps.
    ms_per_substep: f32,
    /// Substep cap when the GPU has no timestamp queries (most phones): steered by frame time.
    blind_cap: f32,
    /// Smoothed real frame time (ms), for `blind_cap`.
    frame_ms: f32,
    /// Simulated seconds per real second.
    pub time_scale: f32,
    accumulator: f32,
    sim_time: f32,
    frame: u64,
    last_substeps: u32,
    throttled: bool,
    settled: bool,
    pub brush: Brush,
    pointer: Option<PointerState>,
    /// Sun (azimuth, elevation) in degrees for the 3D renderer.
    sun: (f32, f32),
    sun_intensity: f32,
    pub tool: Tool,
    skier: Option<Skier>,
    pending_explosions: Vec<[f32; 3]>,
    pending_snowballs: Vec<[f32; 3]>,
    /// Snowpack at rest: no simulation until something happens (cut, trigger, reset, rebuild).
    asleep: bool,
    /// How long the snowpack has been quiet (s).
    quiet_time: f32,
    /// Stats seen at the last quiet check, to detect slow changes (a creeping crack).
    quiet_ref: (u32, u32, u32),
    /// Something visible changed (camera, colours, sun, size...): redraw even while asleep.
    render_dirty: bool,
    /// Frames still to draw while asleep, so temporal anti-aliasing settles.
    taa_settle: u32,
    /// Simulated seconds per real second over the last frame (1 = real time).
    realtime_factor: f32,
    /// What the snowpack did since the last trigger (status box).
    event: EventState,
    /// Resets and rebuilds so far: the statistics plots start over when it changes.
    resets: u32,
}

/// What happened since the last trigger (cut, explosive, snowball, skier).
#[derive(Debug, Clone, Copy, Default)]
struct EventState {
    /// Triggers so far: the UI starts a new plot when it changes.
    count: u32,
    /// Simulated time of the trigger (s).
    time: f32,
    /// An avalanche was flowing at some point since the trigger, and is flowing now.
    avalanche: bool,
    flowing: bool,
    /// Most snow moving at once since the trigger (kg).
    peak_moving: f32,
    /// Failed weak-layer particles at the trigger, and when that count last grew.
    weak_at_trigger: u32,
    weak_seen: u32,
    weak_grew_at: f32,
    /// Broken-loose snow at the trigger (kg).
    released_at_trigger: f32,
    /// Since when the raw flow signal has disagreed with `flowing` (debounce), if it does.
    flip_since: Option<f32>,
    status: Status,
}

/// An avalanche starts when this much snow (kg) moves…
const AVALANCHE_MASS: f32 = 3000.0;
/// …at this rms speed (m/s) or faster…
const AVALANCHE_SPEED: f32 = 1.0;
/// …and at least this much slab has broken loose since the trigger (kg). An explosive alone
/// throws ~9 t at 2.5 m/s for a moment but breaks only ~1.6 t loose (its crater); a released slab
/// breaks loose tens of tonnes (`sim-native --explosive3`).
const AVALANCHE_RELEASED: f32 = 5000.0;
/// Once flowing, it keeps flowing while more than this much snow moves (kg)…
const FLOWING_MASS: f32 = 1000.0;
/// The flow signal must hold this long (s) to start an avalanche, and be gone this long to
/// stop it, so the status doesn't flicker around the thresholds.
const START_DELAY: f32 = 0.5;
const STOP_DELAY: f32 = 1.5;
/// After an avalanche stopped, a new surge only counts if this fraction of its peak moves again.
const RESTART_FRACTION: f32 = 0.3;
/// An avalanche has stopped once less than this fraction of its peak moving mass still moves
/// (a little snow keeps creeping at the edges long after).
const STOPPED_FRACTION: f32 = 0.05;
/// The weak-layer crack counts as spreading while its failed area grew within this time (s).
const CRACK_ACTIVE: f32 = 0.3;
/// Weak-layer area that must fail before a trigger counts as having fractured it (m²).
const FRACTURE_AREA: f32 = 0.5;
/// Moving particles a distance bin needs to count towards the front (ignores a few strays).
const FRONT_MIN: u32 = 8;
/// Failed weak-layer particles the count must grow by to count as cracking.
const CRACK_GROWTH: u32 = 20;
/// Moving slab particles that count as the slab starting to slide.
const SLAB_MOVING_MIN: u32 = 50;

/// What the snowpack did since the last trigger (3D), for the statistics plots.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EventStats {
    /// Kinetic energy of the snowpack (J).
    pub kinetic: f32,
    /// Snow moving faster than `MOVING_SPEED` (kg).
    pub moving_mass: f32,
    /// Rms speed of that moving snow (m/s).
    pub moving_speed: f32,
    /// Slab and bed snow broken loose (kg).
    pub released_mass: f32,
    /// Leading edge of the moving snow downhill of the trigger point, along its fall line (m).
    pub front_reach: f32,
    /// Weak-layer area failed since the trigger (m²), and as a fraction of the whole weak layer.
    pub fractured_area: f32,
    pub fractured_fraction: f32,
}

/// Below this speed everywhere (m/s) the snowpack counts as quiet.
const QUIET_SPEED: f32 = 0.01;
/// Quiet for this long (s) before the simulation goes to sleep.
const QUIET_TIME: f32 = 1.0;

impl Simulator {
    pub async fn new(
        instance: &wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
        dim: Dim,
    ) -> Result<Self, InitError> {
        let ctx = GpuContext::new(instance, Some(&surface)).await?;
        let presenter = Presenter::new(&ctx, surface, width, height)?;
        let (config2, config3) = (SceneConfig::default(), Scene3Config::default());
        let world = Self::build_world(&ctx, &presenter, dim, &config2, &config3, ColorMode::default());
        let timer = ctx.timestamps.then(|| GpuTimer::new(&ctx.device, &ctx.queue, 10));
        Ok(Self {
            ctx,
            presenter,
            world,
            config2,
            config3,
            timer,
            paused: false,
            pending_reset: false,
            color_mode: ColorMode::default(),
            max_substeps: 160,
            gpu_budget_ms: 14.0,
            ms_per_substep: 0.0,
            blind_cap: 4.0,
            frame_ms: 0.0,
            time_scale: 1.0,
            accumulator: 0.0,
            sim_time: 0.0,
            frame: 0,
            last_substeps: 0,
            throttled: false,
            settled: false,
            brush: Brush::default(),
            pointer: None,
            sun: (-65.0, 17.0),
            sun_intensity: 0.8,
            tool: Tool::default(),
            skier: None,
            pending_explosions: Vec::new(),
            pending_snowballs: Vec::new(),
            asleep: false,
            quiet_time: 0.0,
            quiet_ref: (0, 0, 0),
            render_dirty: true,
            taa_settle: 0,
            realtime_factor: 1.0,
            event: EventState::default(),
            resets: 0,
        })
    }

    fn build_world(
        ctx: &GpuContext,
        presenter: &Presenter,
        dim: Dim,
        config2: &SceneConfig,
        config3: &Scene3Config,
        color_mode: ColorMode,
    ) -> World {
        let format = presenter.config.format;
        match dim {
            Dim::Two => {
                let solver = Solver::new(&ctx.device, Scene::build(*config2));
                let mut renderer = Renderer::new(&ctx.device, format, &solver);
                renderer.color_mode = color_mode;
                let camera = Camera::fit(config2.domain, presenter.config.width, presenter.config.height);
                World::Two { solver, renderer, camera, pending: Vec::new() }
            }
            Dim::Three => {
                let solver = Solver3::new(&ctx.device, Scene3::build(config3.clone()));
                let mut renderer = Renderer3::new(&ctx.device, format, &solver);
                renderer.color_mode = color_mode;
                World::Three { solver, renderer, camera: Camera3::fit(config3.domain), pending: Vec::new() }
            }
        }
    }

    /// Rebuild the current world from its configuration (also resets the simulation).
    fn rebuild(&mut self, dim: Dim) {
        // Keep the 3D camera orientation across rebuilds of the same dimension.
        let old_cam = match &self.world {
            World::Three { camera, .. } => Some(*camera),
            _ => None,
        };
        self.world = Self::build_world(&self.ctx, &self.presenter, dim, &self.config2, &self.config3, self.color_mode);
        if let World::Three { renderer, .. } = &mut self.world {
            (renderer.sun_azimuth, renderer.sun_elevation) = self.sun;
            renderer.sun_intensity = self.sun_intensity;
        }
        if let (World::Three { camera, .. }, Some(old)) = (&mut self.world, old_cam) {
            // Keep the orientation and the framing: zoom scales with the box (e.g. a wider slope).
            let fresh = *camera;
            let half_height = old.half_height * fresh.radius / old.radius.max(1e-3);
            *camera = Camera3 { target: fresh.target, radius: fresh.radius, half_height, ..old };
        }
        self.sim_time = 0.0;
        self.accumulator = 0.0;
        self.settled = false;
        self.pointer = None;
        self.ms_per_substep = 0.0;
        self.blind_cap = 4.0;
        self.frame_ms = 0.0;
        self.skier = None;
        self.pending_explosions.clear();
        self.pending_snowballs.clear();
        self.event = EventState { count: self.event.count + 1, ..Default::default() };
        self.resets += 1;
        self.wake();
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.ctx.adapter_info
    }

    pub fn dim(&self) -> Dim {
        self.world.dim()
    }

    pub fn set_dim(&mut self, dim: Dim) {
        if dim != self.dim() {
            self.rebuild(dim);
        }
    }

    pub fn config(&self) -> SceneConfig {
        self.config2
    }

    pub fn config3(&self) -> Scene3Config {
        self.config3.clone()
    }

    /// Set the 2D configuration (rebuilds if the 2D world is active and it changed).
    pub fn set_config(&mut self, config: SceneConfig) {
        if config != self.config2 {
            self.config2 = config;
            if self.dim() == Dim::Two {
                self.rebuild(Dim::Two);
            }
        }
    }

    /// Set the 3D configuration (rebuilds if the 3D world is active and it changed).
    pub fn set_config3(&mut self, config: Scene3Config) {
        if config != self.config3 {
            self.config3 = config;
            if self.dim() == Dim::Three {
                self.rebuild(Dim::Three);
            }
        }
    }

    fn size(&self) -> [u32; 2] {
        [self.presenter.config.width, self.presenter.config.height]
    }

    fn held(&self) -> f32 {
        self.pointer.as_ref().map_or(0.0, |p| p.held)
    }

    fn current_radius(&self) -> f32 {
        let r = (self.brush.radius + self.brush.growth * self.held()).min(self.brush.max_radius);
        match &self.world {
            World::Two { .. } => r,
            // In 3D the brush must be at least a cell wide to catch any particles.
            World::Three { .. } => self.brush.radius.max(self.config3.dx),
        }
    }

    fn current_depth(&self) -> f32 {
        if self.brush.weak_only {
            return f32::INFINITY;
        }
        (self.brush.depth + self.brush.depth_growth * self.held()).min(self.config3.total_thickness() + 0.1)
    }

    /// Pixel → point on the snow (2D: world position; 3D: picked snow surface point).
    fn pick(&self, px: [f32; 2]) -> Option<[f32; 3]> {
        let size = self.size();
        match &self.world {
            World::Two { camera, .. } => {
                let w = camera.screen_to_world(px, size[0], size[1]);
                Some([w[0], w[1], 0.0])
            }
            World::Three { solver, camera, .. } => {
                let s = &solver.scene;
                camera.pick(px, size, &s.terrain, s.config.total_thickness(), s.config.domain)
            }
        }
    }

    fn push_cut(&mut self, a: [f32; 3], b: [f32; 3]) {
        // Cuts during settling would end up in the reset snapshot; ignore them.
        if !self.settled {
            return;
        }
        let layers = match self.world {
            World::Two { .. } => self.config2.layers,
            World::Three { .. } => self.config3.layers,
        };
        let mask = if self.brush.weak_only { layers.weak_mask() } else { layers.all_mask() };
        let (radius, depth) = (self.current_radius(), self.current_depth());
        match &mut self.world {
            World::Two { pending, .. } => {
                if pending.len() < solver::MAX_SEGMENTS {
                    pending.push(CutSegment::new([a[0], a[1]], [b[0], b[1]], radius, mask));
                }
            }
            World::Three { solver, pending, .. } => {
                if pending.len() < solver::MAX_SEGMENTS {
                    // Project the snow-surface points onto the ground, as cut3d.wgsl expects.
                    let t = &solver.scene.terrain;
                    let ground = |p: [f32; 3]| {
                        let (d, n) = (t.sdf(p), t.normal(p[0], p[2]));
                        [p[0] - d * n[0], p[1] - d * n[1], p[2] - d * n[2]]
                    };
                    pending.push(CutSegment3::new(ground(a), ground(b), radius, depth, mask));
                }
            }
        }
    }

    /// Resume simulating (after a cut, trigger, reset or rebuild).
    fn wake(&mut self) {
        self.asleep = false;
        self.quiet_time = 0.0;
        self.render_dirty = true;
    }

    /// Mark the view as changed so it is redrawn even while the simulation sleeps.
    fn redraw(&mut self) {
        self.render_dirty = true;
    }

    pub fn asleep(&self) -> bool {
        self.asleep
    }

    /// Go to sleep once the settled snowpack has been quiet for a while and nothing is pending.
    fn update_sleep(&mut self, dt: f32) {
        let busy = !self.settled
            || self.paused
            || self.pointer.is_some()
            || self.skier.is_some()
            || !self.pending_explosions.is_empty()
            || !self.pending_snowballs.is_empty()
            || self.pending_reset;
        let Some(s) = self.world.solver().stats() else { return };
        let r = (s.weak_failed, s.slab_moving, s.removed);
        if busy || s.max_speed() > QUIET_SPEED || r != self.quiet_ref {
            self.quiet_ref = r;
            self.quiet_time = 0.0;
            self.asleep = false;
        } else {
            self.quiet_time += dt;
            if self.quiet_time > QUIET_TIME && !self.asleep {
                self.asleep = true;
                log::info!("snowpack at rest: simulation sleeping");
            }
        }
    }

    /// The active tool, falling back to the saw in 2D (other tools are 3D only).
    fn active_tool(&self) -> Tool {
        if self.dim() == Dim::Two { Tool::Saw } else { self.tool }
    }

    /// Pointer pressed at a pixel position (device pixels, origin top-left).
    pub fn pointer_down(&mut self, px: [f32; 2]) {
        self.wake();
        let hit = self.pick(px);
        self.pointer = Some(PointerState {
            last: hit,
            held: 0.0,
            next_ball: SNOWBALL_REPEAT,
            drops: hit.into_iter().map(|h| (h, 0.0)).collect(),
        });
        let Some(h) = hit else { return };
        self.mark_trigger(h);
        match self.active_tool() {
            Tool::Saw => self.push_cut(h, h),
            // Queued until settling finishes (applied in record_triggers).
            Tool::Explosive => self.pending_explosions.push(h),
            Tool::Snowball => self.pending_snowballs.push(h),
            Tool::Skier => self.skier = Some(Skier { path: vec![h], s: 0.0, recording: true }),
        }
    }

    pub fn pointer_move(&mut self, px: [f32; 2]) {
        let Some(p) = &self.pointer else { return };
        let last = p.last;
        let hit = self.pick(px);
        match self.active_tool() {
            Tool::Saw => {
                if let (Some(a), Some(b)) = (last, hit) {
                    self.push_cut(a, b);
                }
            }
            Tool::Skier => {
                if let (Some(sk), Some(h)) = (&mut self.skier, hit)
                    && sk.recording
                    && sk.path.last().is_none_or(|&l| dist(l, h) > 0.3)
                {
                    sk.path.push(h);
                }
            }
            Tool::Explosive | Tool::Snowball => {}
        }
        if let Some(p) = &mut self.pointer {
            p.last = hit;
        }
    }

    pub fn pointer_up(&mut self) {
        self.pointer = None;
        if let Some(sk) = &mut self.skier
            && sk.recording
        {
            sk.recording = false;
            if sk.length() < 1.0 {
                self.skier = None; // too short to ski
            }
        }
    }

    /// Screen position of the skier (device pixels), if one is on the slope. While the route is
    /// being drawn the skier waits at its start.
    pub fn skier_screen(&self) -> Option<[f32; 2]> {
        let World::Three { camera, .. } = &self.world else { return None };
        let sk = self.skier.as_ref()?;
        let p = if sk.recording { *sk.path.first()? } else { sk.position()? };
        Some(camera.project(p, self.presenter.config.width, self.presenter.config.height))
    }

    /// The skier's route still ahead (device pixels), drawn as a dashed line.
    pub fn skier_route_screen(&self) -> Vec<[f32; 2]> {
        let World::Three { camera, .. } = &self.world else { return Vec::new() };
        let Some(sk) = &self.skier else { return Vec::new() };
        let (w, h) = (self.presenter.config.width, self.presenter.config.height);
        sk.remaining().into_iter().map(|p| camera.project(p, w, h)).collect()
    }

    /// Rotate the 3D camera (radians). No-op in 2D.
    pub fn orbit(&mut self, d_yaw: f32, d_pitch: f32) {
        self.redraw();
        if let World::Three { camera, .. } = &mut self.world {
            camera.orbit(d_yaw, d_pitch);
        }
    }

    /// Rotate the 3D view by quarter turns (snapped to isometric angles). No-op in 2D.
    pub fn rotate_view(&mut self, quarter_turns: i32) {
        self.redraw();
        if let World::Three { camera, .. } = &mut self.world {
            camera.rotate_quarter(quarter_turns);
        }
    }

    /// Reset the 3D camera to the default isometric view. No-op in 2D.
    pub fn reset_view(&mut self) {
        self.redraw();
        if let World::Three { camera, solver, .. } = &mut self.world {
            *camera = Camera3::fit(solver.scene.config.domain);
        }
    }

    /// Sun direction for the 3D view: azimuth (0 = from downslope, 90 = from the side) and
    /// elevation above the horizon, in degrees. Kept across rebuilds.
    pub fn set_sun(&mut self, azimuth_deg: f32, elevation_deg: f32) {
        self.redraw();
        self.sun = (azimuth_deg, elevation_deg);
        if let World::Three { renderer, .. } = &mut self.world {
            renderer.sun_azimuth = azimuth_deg;
            renderer.sun_elevation = elevation_deg;
        }
    }

    /// Sunlight brightness for the 3D view (1 = default). Kept across rebuilds.
    pub fn set_sun_intensity(&mut self, intensity: f32) {
        self.redraw();
        self.sun_intensity = intensity;
        if let World::Three { renderer, .. } = &mut self.world {
            renderer.sun_intensity = intensity;
        }
    }

    /// Zoom the 3D camera (factor < 1 zooms in). No-op in 2D.
    pub fn zoom(&mut self, factor: f32) {
        self.redraw();
        if let World::Three { camera, .. } = &mut self.world {
            camera.zoom(factor);
        }
    }

    /// Screen pixels per metre (for drawing the brush outline in the UI).
    pub fn pixels_per_metre(&self) -> f32 {
        match &self.world {
            World::Two { camera, .. } => self.presenter.config.width as f32 / camera.extent[0],
            World::Three { camera, .. } => {
                let (w, h) = (self.presenter.config.width, self.presenter.config.height);
                h as f32 / (2.0 * camera.view_half_height(w.max(1) as f32 / h.max(1) as f32))
            }
        }
    }

    pub fn reset(&mut self) {
        self.pending_reset = true;
        self.wake();
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        self.wake();
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    /// Drop the GPU timer, as on devices without timestamp queries (for testing that path).
    pub fn disable_gpu_timer(&mut self) {
        self.timer = None;
    }

    pub fn set_color_mode(&mut self, mode: ColorMode) {
        self.redraw();
        self.color_mode = mode;
        match &mut self.world {
            World::Two { renderer, .. } => renderer.color_mode = mode,
            World::Three { renderer, .. } => renderer.color_mode = mode,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.redraw();
        self.presenter.resize(&self.ctx.device, width, height);
        if let World::Two { camera, .. } = &mut self.world {
            *camera = Camera::fit(self.config2.domain, width, height);
        }
    }

    /// Update the per-substep cost estimate from the last frame.
    fn update_cost(&mut self, dt: f32) {
        if self.last_substeps == 0 {
            return;
        }
        if let Some(gpu) = self.timer.as_ref().and_then(|t| t.pass_ms("sim")) {
            let sample = gpu / self.last_substeps as f32;
            self.ms_per_substep =
                if self.ms_per_substep == 0.0 { sample } else { 0.9 * self.ms_per_substep + 0.1 * sample };
            return;
        }
        // No GPU timestamps: the frame time can't be split into simulation and rendering, and
        // at vsync it doesn't even grow with the work done, so dividing it by the substep count
        // shrinks the cap every frame down to 1 (slow motion). Steer the cap by frame time
        // instead: grow it while frames stay fast, back off when they get slow.
        let ms = (dt * 1e3).min(100.0);
        self.frame_ms = if self.frame_ms == 0.0 { ms } else { 0.85 * self.frame_ms + 0.15 * ms };
        if self.frame_ms > BLIND_SLOW_MS {
            self.blind_cap *= 0.93;
        } else if self.frame_ms < BLIND_FAST_MS && self.throttled {
            self.blind_cap += 0.25;
        }
        self.blind_cap = self.blind_cap.clamp(1.0, self.max_substeps as f32);
    }

    fn substep_cap(&self) -> u32 {
        if self.timer.is_none() {
            return self.blind_cap as u32;
        }
        if self.ms_per_substep <= 0.0 {
            return 4; // be cautious until the first measurement arrives
        }
        // Simulation gets what's left of the budget after rendering (at least a third).
        let render = self.timer.as_ref().map_or(0.0, |t| t.last_ms().unwrap_or(0.0) - t.pass_ms("sim").unwrap_or(0.0));
        let budget = (self.gpu_budget_ms - render).max(self.gpu_budget_ms / 3.0);
        ((budget / self.ms_per_substep) as u32).clamp(1, self.max_substeps)
    }

    /// Per-pass GPU times of the last measured frame, e.g. "sim 4.1 · shadow 0.9 · …".
    pub fn gpu_breakdown(&self) -> String {
        let Some(t) = &self.timer else { return String::new() };
        let mut merged: Vec<(&str, f32)> = Vec::new();
        for &(l, ms) in t.last_passes() {
            match merged.iter_mut().find(|(m, _)| *m == l) {
                Some(e) => e.1 += ms,
                None => merged.push((l, ms)),
            }
        }
        merged.iter().map(|(l, ms)| format!("{l} {ms:.1}")).collect::<Vec<_>>().join(" · ")
    }

    /// Number of substeps to run for `dt` real seconds (fixed solver dt, accumulated).
    /// Never crosses the end of the settling phase within one frame, so each frame
    /// runs with a single set of controls.
    fn plan_substeps(&mut self, dt: f32) -> u32 {
        if self.paused || self.asleep {
            self.realtime_factor = 0.0;
            return 0;
        }
        // Clamp so a backgrounded tab doesn't produce a giant catch-up.
        self.accumulator += dt.clamp(0.0, 1.0 / 30.0) * self.time_scale;
        let step = self.world.solver().dt();
        let wanted = (self.accumulator / step).floor() as u32;
        let cap = self.substep_cap();
        let mut n = wanted.min(cap);
        self.throttled = wanted > cap;
        if !self.settled {
            let to_settle = ((self.world.solver().settle_time() - self.sim_time) / step).ceil().max(1.0);
            n = n.min(to_settle as u32);
        }
        self.accumulator = if self.throttled { 0.0 } else { self.accumulator - n as f32 * step };
        // Frames alternate between ⌊k⌋ and ⌈k⌉ substeps: smooth so the readout shows the average.
        let now = if dt > 0.0 { n as f32 * step / (dt.min(1.0 / 30.0) * self.time_scale) } else { 1.0 };
        let smooth = if self.realtime_factor > 0.0 { 0.9 * self.realtime_factor + 0.1 * now } else { now };
        self.realtime_factor = smooth;
        n
    }

    /// Advance the simulation by `dt` real seconds and render a frame.
    pub fn frame(&mut self, dt: f32) {
        if let Some(t) = &mut self.timer {
            t.begin_frame();
        }
        self.world.solver_mut().begin_frame();
        self.update_sleep(dt);
        self.update_event();
        // At rest and nothing visible changed: the canvas keeps the last image, the GPU idles.
        let pending_cuts = match &self.world {
            World::Two { pending, .. } => !pending.is_empty(),
            World::Three { pending, .. } => !pending.is_empty(),
        };
        if self.asleep && !self.render_dirty && !pending_cuts && self.taa_settle == 0 {
            self.realtime_factor = 0.0;
            self.last_substeps = 0;
            self.present_last();
            return;
        }
        // After a change, keep drawing a few frames so temporal anti-aliasing converges.
        self.taa_settle = if self.render_dirty { TAA_SETTLE_FRAMES } else { self.taa_settle.saturating_sub(1) };
        self.render_dirty = false;
        let Some(frame) = self.presenter.acquire(&self.ctx.device) else {
            return;
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });

        if self.pending_reset {
            self.world.solver_mut().reset(&mut encoder);
            self.pending_reset = false;
            self.sim_time = if self.settled { self.world.solver().settle_time() } else { 0.0 };
            self.accumulator = 0.0;
            self.world.clear_pending();
            self.event = EventState { count: self.event.count + 1, time: self.sim_time, ..Default::default() };
            self.resets += 1;
        }

        // Holding the pointer down: the saw keeps cutting (2D: wider, 3D: deeper); the snowball
        // tool keeps dropping balls where the pointer is, one per SNOWBALL_REPEAT.
        let tool = self.active_tool();
        if let Some(p) = &mut self.pointer {
            p.held += dt;
            match (tool, p.last) {
                (Tool::Saw, Some(last)) => self.push_cut(last, last),
                (Tool::Snowball, Some(last)) if self.settled && p.held >= p.next_ball => {
                    p.next_ball += SNOWBALL_REPEAT;
                    let held = p.held;
                    p.drops.retain(|&(_, t)| held - t < SNOWBALL_CLEAR_TIME);
                    if let World::Three { solver, .. } = &self.world
                        && let Some(at) = free_ball_spot(&solver.scene, last, &p.drops)
                    {
                        p.drops.push((at, held));
                        self.pending_snowballs.push(at);
                    }
                }
                _ => {}
            }
        }
        let queue = &self.ctx.queue;
        match &mut self.world {
            World::Two { solver, pending, .. } if !pending.is_empty() => {
                solver.record_cut(queue, &mut encoder, pending);
                pending.clear();
            }
            World::Three { solver, pending, .. } if !pending.is_empty() => {
                solver.record_cut(queue, &mut encoder, pending);
                pending.clear();
            }
            _ => {}
        }

        self.update_cost(dt);
        let substeps = self.plan_substeps(dt);
        self.record_triggers(&mut encoder, substeps);
        let solver = self.world.solver_mut();
        let controls = solver.controls_at(self.sim_time);
        solver.set_controls(&self.ctx.queue, controls);
        solver.record(&mut encoder, substeps, self.timer.as_mut());
        self.sim_time += substeps as f32 * solver.dt();
        self.last_substeps = substeps;
        if !self.settled && self.sim_time >= solver.settle_time() - 1e-6 {
            solver.save_snapshot(&mut encoder);
            self.settled = true;
            log::info!("snowpack settled at t = {:.2} s", self.sim_time);
        }
        solver.record_stats(&mut encoder);

        let size = self.size();
        match &mut self.world {
            World::Two { solver, renderer, camera, .. } => {
                let ts = self.timer.as_mut().and_then(|t| t.render_pass("render"));
                renderer.prepare(&self.ctx.queue, size, camera, solver);
                renderer.draw(&mut encoder, &view, solver, ts);
            }
            World::Three { solver, renderer, camera, .. } => {
                renderer.prepare(&self.ctx.queue, size, camera, solver, dt);
                renderer.draw(&self.ctx.device, &mut encoder, &view, size, solver, self.timer.as_mut());
            }
        }

        if let Some(t) = &self.timer {
            t.resolve(&mut encoder);
        }
        self.ctx.queue.submit(Some(encoder.finish()));
        if let Some(t) = &mut self.timer {
            t.after_submit();
        }
        self.world.solver_mut().after_submit();
        self.ctx.queue.present(frame);

        // Drive map_async callbacks on native; a no-op on WebGPU.
        let _ = self.ctx.device.poll(wgpu::PollType::Poll);
        self.frame += 1;
    }

    /// Nothing changed: present the last image again (a texture copy) rather than skip the frame.
    /// The GPU stays essentially idle, and browsers that rotate canvas buffers (Firefox) don't
    /// flash an older one.
    fn present_last(&mut self) {
        let c = self.presenter.config.clone();
        let World::Three { renderer, .. } = &self.world else { return };
        if !c.usage.contains(wgpu::TextureUsages::COPY_DST) || !renderer.has_last_image([c.width, c.height], c.format) {
            return;
        }
        let Some(frame) = self.presenter.acquire(&self.ctx.device) else { return };
        if frame.texture.size().width != c.width || frame.texture.format() != c.format {
            return;
        }
        let mut encoder =
            self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("re-present") });
        renderer.present_last(&mut encoder, &frame.texture);
        self.ctx.queue.submit(Some(encoder.finish()));
        self.ctx.queue.present(frame);
    }

    /// Explosives, snowballs and the skier load (3D). One impulse per frame: its parameters are a uniform.
    fn record_triggers(&mut self, encoder: &mut wgpu::CommandEncoder, substeps: u32) {
        // Triggers made during settling wait for it to finish (it becomes the reset snapshot).
        if !self.settled {
            return;
        }
        let World::Three { solver, .. } = &self.world else { return };
        let queue = &self.ctx.queue;
        if substeps > 0 {
            solver.record_balls(queue, encoder);
        }
        if let Some(c) = self.pending_explosions.pop() {
            // ~1 kg charge at the surface: 1 m crater, kick fading out over 3.5 m.
            solver.record_impulse(queue, encoder, Impulse::explosive(c, 1.0, 3.5, 12.0));
            return;
        }
        if let Some(c) = self.pending_snowballs.pop() {
            // Dropped just above the clicked point, already rolling slowly down the fall line
            // (spin matched to roll without slipping); gravity does the rest.
            let cfg = &solver.scene.config;
            let r = SNOWBALL_RADIUS;
            let n = solver.scene.terrain.normal(c[0], c[2]);
            // Down the fall line: gravity projected onto the surface.
            let down = normalize3([n[0] * n[1], n[1] * n[1] - 1.0, n[2] * n[1]]);
            let margin = r + 3.0 * cfg.dx;
            let ceiling = cfg.domain[1] - margin;
            let center = [
                (c[0] + n[0] * (r + SNOWBALL_DROP)).clamp(margin, cfg.domain[0] - margin),
                (c[1] + n[1] * (r + SNOWBALL_DROP)).min(ceiling),
                (c[2] + n[2] * (r + SNOWBALL_DROP)).clamp(margin, cfg.domain[2] - margin),
            ];
            let v = down.map(|d| d * SNOWBALL_SPEED);
            let omega = cross3(n, v).map(|w| w / r);
            solver.record_snowball(queue, encoder, center, r, v, omega);
            return;
        }
        let frame_dt = substeps as f32 * solver.scene.dt;
        let terrain = solver.scene.terrain.clone();
        let mut track = None;
        if let Some(sk) = &mut self.skier
            && !sk.recording
            && frame_dt > 0.0
        {
            let from = sk.position();
            sk.s += SKIER_SPEED * frame_dt;
            match sk.position() {
                Some(p) => {
                    let n = terrain.normal(p[0], p[2]);
                    let c = [0, 1, 2].map(|k| p[k] - n[k] * SKIER_DEPTH);
                    let load = Impulse::load(c, SKIER_RADIUS, [0.0, -1.0, 0.0], SKIER_ACCEL * frame_dt);
                    solver.record_impulse(queue, encoder, load);
                    track = from.map(|a| (a, p));
                }
                None => self.skier = None, // reached the end of the track
            }
        }
        // The skis carve a shallow track behind the skier (applied with the next frame's cuts).
        if let (Some((a, b)), World::Three { solver, pending, .. }) = (track, &mut self.world)
            && pending.len() < solver::MAX_SEGMENTS
        {
            let t = &solver.scene.terrain;
            let ground = |p: [f32; 3]| {
                let (d, n) = (t.sdf(p), t.normal(p[0], p[2]));
                [p[0] - d * n[0], p[1] - d * n[1], p[2] - d * n[2]]
            };
            let mask = self.config3.layers.all_mask();
            pending.push(CutSegment3::new(ground(a), ground(b), SKIER_TRACK_RADIUS, SKIER_TRACK_DEPTH, mask));
        }
    }

    pub fn stats(&self) -> FrameStats {
        let solver = self.world.solver();
        FrameStats {
            gpu_ms: self.timer.as_ref().and_then(|t| t.last_ms()),
            frame: self.frame,
            particles: solver.num_particles(),
            grid: solver.grid(),
            substeps: self.last_substeps,
            dt: solver.dt(),
            sim_time: self.sim_time,
            settle_time: solver.settle_time(),
            throttled: self.throttled,
            status: self.status(),
            gpu: solver.stats().unwrap_or_default(),
            brush_radius: self.current_radius(),
            brush_depth: self.current_depth(),
            dim: self.dim(),
            asleep: self.asleep,
            realtime: self.realtime_factor.min(1.0),
        }
    }

    pub fn status(&self) -> Status {
        if self.settled { self.event.status } else { Status::Settling }
    }

    /// Snowpack flow statistics (3D only; a few frames old).
    pub fn flow_stats(&self) -> Option<FlowStats> {
        match &self.world {
            World::Three { solver, .. } => solver.flow_stats(),
            World::Two { .. } => None,
        }
    }

    /// What the snowpack did since the last trigger (3D only).
    pub fn event_stats(&self) -> Option<EventStats> {
        let f = self.flow_stats()?;
        // Measured from an older trigger's origin (readback lag): no front yet.
        let front_reach = if f.generation == self.event.count { f.front(FRONT_MIN) } else { 0.0 };
        Some(EventStats {
            kinetic: f.kinetic,
            moving_mass: f.moving_mass,
            moving_speed: if f.moving_mass > 1.0 { (2.0 * f.moving_kinetic / f.moving_mass).sqrt() } else { 0.0 },
            released_mass: f.released_mass,
            front_reach,
            fractured_area: self.fractured_area(),
            fractured_fraction: self.world.solver().stats().map_or(0.0, |s| {
                s.weak_failed.saturating_sub(self.event.weak_at_trigger) as f32 / s.weak_alive.max(1) as f32
            }),
        })
    }

    /// Resets and rebuilds so far (the statistics plots start over when this changes).
    pub fn resets(&self) -> u32 {
        self.resets
    }

    /// Triggers so far, and the simulated time of the last one (s).
    pub fn trigger(&self) -> (u32, f32) {
        (self.event.count, self.event.time)
    }

    /// Weak-layer area that failed since the last trigger (m², 3D).
    pub fn fractured_area(&self) -> f32 {
        let Some(s) = self.world.solver().stats() else { return 0.0 };
        let failed = s.weak_failed.saturating_sub(self.event.weak_at_trigger);
        match &self.world {
            World::Three { solver, .. } => {
                let c = &solver.scene.config;
                let spacing = c.dx / c.ppc_axis as f32;
                // Area of the failed volume spread over the (lowest) weak layer's thickness.
                let weak = c.layers.lowest_weak().map_or(1.0, |i| c.layers.iter().nth(i).map_or(1.0, |l| l.thickness));
                failed as f32 * spacing.powi(3) / weak.max(spacing)
            }
            World::Two { .. } => 0.0,
        }
    }

    /// A new trigger at `h` (a stroke, explosive, snowball or skier): start a new event.
    fn mark_trigger(&mut self, h: [f32; 3]) {
        if !self.settled {
            return;
        }
        if let World::Three { solver, .. } = &self.world {
            solver.set_stats_origin(&self.ctx.queue, [h[0], h[2]], self.event.count + 1);
        }
        let weak = self.world.solver().stats().map_or(0, |s| s.weak_failed);
        let released = self.flow_stats().map_or(0.0, |f| f.released_mass);
        self.event = EventState {
            released_at_trigger: released,
            count: self.event.count + 1,
            time: self.sim_time,
            weak_at_trigger: weak,
            weak_seen: weak,
            weak_grew_at: self.sim_time,
            status: Status::Stable,
            ..Default::default()
        };
    }

    /// Classify what the snowpack is doing from the latest statistics.
    fn update_event(&mut self) {
        let Some(s) = self.world.solver().stats() else { return };
        let flow = self.flow_stats();
        let e = &mut self.event;
        if s.weak_failed >= e.weak_seen + CRACK_GROWTH {
            e.weak_seen = s.weak_failed;
            e.weak_grew_at = self.sim_time;
        }
        let raw = match flow {
            Some(f) => {
                if e.flowing {
                    f.moving_mass > FLOWING_MASS.max(STOPPED_FRACTION * e.peak_moving)
                } else {
                    let rms = (2.0 * f.moving_kinetic / f.moving_mass.max(1.0)).sqrt();
                    let restart = if e.avalanche { RESTART_FRACTION * e.peak_moving } else { 0.0 };
                    f.moving_mass > AVALANCHE_MASS.max(restart)
                        && rms >= AVALANCHE_SPEED
                        && f.released_mass - e.released_at_trigger > AVALANCHE_RELEASED
                }
            }
            None => s.moving_fraction() > 0.15,
        };
        // Debounce: switch only once the raw signal has disagreed for long enough.
        if raw == e.flowing {
            e.flip_since = None;
        } else {
            let since = *e.flip_since.get_or_insert(self.sim_time);
            if self.sim_time - since >= if raw { START_DELAY } else { STOP_DELAY } {
                e.flowing = raw;
                e.flip_since = None;
            }
        }
        if let Some(f) = flow
            && e.flowing
        {
            e.peak_moving = e.peak_moving.max(f.moving_mass);
        }
        let flowing = e.flowing;
        e.avalanche |= flowing;
        let cracking = self.sim_time - e.weak_grew_at < CRACK_ACTIVE && s.weak_failed > e.weak_at_trigger;
        let fractured = match &self.world {
            World::Three { .. } => self.fractured_area() > FRACTURE_AREA,
            World::Two { .. } => s.weak_failed_fraction() > 0.01,
        };
        let e = &mut self.event;
        e.status = if flowing {
            Status::Avalanche
        } else if e.avalanche {
            Status::Stopped
        } else if cracking || s.slab_moving > SLAB_MOVING_MIN {
            Status::Cracking
        } else if fractured {
            Status::Held
        } else {
            Status::Stable
        };
    }
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
    a.map(|c| c / l)
}
