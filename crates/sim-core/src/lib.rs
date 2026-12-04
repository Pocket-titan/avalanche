//! Core of the avalanche simulator: GPU setup, the MPM solver, and rendering.
//!
//! This crate is platform-agnostic. `sim-native` and `sim-wasm` create a
//! `wgpu::Surface` for their window/canvas and hand it to [`Simulator::new`].
//! Headless users (tests, benchmarks) use [`GpuContext`] + [`Solver`] directly.

mod gpu;
mod readback;
mod render;
mod shader;
mod solver;
mod timer;

pub use gpu::{GpuContext, InitError, Presenter};
pub use render::{Camera, ColorMode};
pub use sim_model::{Scene, SceneConfig};
pub use solver::{CutSegment, GpuParticle, GpuStats, MOVING_SPEED, Solver, initial_particles};
pub use timer::GpuTimer;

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
}

/// Brush for cutting with the pointer.
#[derive(Debug, Clone, Copy)]
pub struct Brush {
    /// Radius when tapping/dragging (m).
    pub radius: f32,
    /// Extra radius per second while the pointer is held (m/s): "deeper" cuts.
    pub growth: f32,
    pub max_radius: f32,
    /// Which materials the saw removes (see `CutSegment::ALL` / `WEAK_ONLY`).
    pub material_mask: u32,
}

impl Default for Brush {
    fn default() -> Self {
        Self { radius: 0.12, growth: 0.4, max_radius: 0.8, material_mask: CutSegment::ALL }
    }
}

struct PointerState {
    last: [f32; 2],
    held: f32,
}

use render::Renderer;

/// Per-frame statistics exposed to the UI.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameStats {
    /// Total GPU time of all timed passes, in ms (None until timestamps are available).
    pub gpu_ms: Option<f32>,
    pub frame: u64,
    pub particles: u32,
    pub grid: [u32; 2],
    /// Substeps run in the last frame.
    pub substeps: u32,
    pub dt: f32,
    /// Simulated time since the last reset (s).
    pub sim_time: f32,
    /// True if the last frame hit the substep cap (simulation running slower than real time).
    pub throttled: bool,
    pub status: Status,
    /// Latest GPU statistics (a few frames old).
    pub gpu: GpuStats,
    /// Current brush radius (grows while the pointer is held).
    pub brush_radius: f32,
}

pub struct Simulator {
    ctx: GpuContext,
    presenter: Presenter,
    solver: Solver,
    renderer: Renderer,
    timer: Option<GpuTimer>,
    camera: Camera,
    paused: bool,
    pending_reset: bool,
    /// Upper bound on substeps per frame; beyond it the simulation slows down.
    pub max_substeps: u32,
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
    pending_cuts: Vec<CutSegment>,
}

impl Simulator {
    pub async fn new(
        instance: &wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self, InitError> {
        let ctx = GpuContext::new(instance, Some(&surface)).await?;
        let presenter = Presenter::new(&ctx, surface, width, height)?;
        let config = SceneConfig::default();
        let solver = Solver::new(&ctx.device, Scene::build(config));
        let renderer = Renderer::new(&ctx.device, presenter.config.format, &solver);
        let timer = ctx.timestamps.then(|| GpuTimer::new(&ctx.device, &ctx.queue, 4));
        let camera = Camera::fit(config.domain, width, height);
        Ok(Self {
            ctx,
            presenter,
            solver,
            renderer,
            timer,
            camera,
            paused: false,
            pending_reset: false,
            max_substeps: 160,
            time_scale: 1.0,
            accumulator: 0.0,
            sim_time: 0.0,
            frame: 0,
            last_substeps: 0,
            throttled: false,
            settled: false,
            brush: Brush::default(),
            pointer: None,
            pending_cuts: Vec::new(),
        })
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.ctx.adapter_info
    }

    pub fn config(&self) -> SceneConfig {
        self.solver.scene.config
    }

    /// Rebuild the scene with a new configuration (also resets the simulation).
    pub fn set_config(&mut self, config: SceneConfig) {
        if config == self.solver.scene.config {
            return;
        }
        self.solver = Solver::new(&self.ctx.device, Scene::build(config));
        self.renderer.bind_solver(&self.ctx.device, &self.solver);
        self.camera = Camera::fit(config.domain, self.presenter.config.width, self.presenter.config.height);
        self.sim_time = 0.0;
        self.accumulator = 0.0;
        self.settled = false;
        self.pending_cuts.clear();
    }

    fn to_world(&self, px: [f32; 2]) -> [f32; 2] {
        self.camera.screen_to_world(px, self.presenter.config.width, self.presenter.config.height)
    }

    fn current_radius(&self) -> f32 {
        let held = self.pointer.as_ref().map_or(0.0, |p| p.held);
        (self.brush.radius + self.brush.growth * held).min(self.brush.max_radius)
    }

    fn push_cut(&mut self, a: [f32; 2], b: [f32; 2]) {
        // Cuts during settling would end up in the reset snapshot; ignore them.
        if self.settled && self.pending_cuts.len() < solver::MAX_SEGMENTS {
            let seg = CutSegment::new(a, b, self.current_radius(), self.brush.material_mask);
            self.pending_cuts.push(seg);
        }
    }

    /// Start cutting at a pixel position (device pixels, origin top-left).
    pub fn pointer_down(&mut self, px: [f32; 2]) {
        let w = self.to_world(px);
        self.pointer = Some(PointerState { last: w, held: 0.0 });
        self.push_cut(w, w);
    }

    pub fn pointer_move(&mut self, px: [f32; 2]) {
        let w = self.to_world(px);
        if let Some(last) = self.pointer.as_ref().map(|p| p.last) {
            self.push_cut(last, w);
            if let Some(p) = &mut self.pointer {
                p.last = w;
            }
        }
    }

    pub fn pointer_up(&mut self) {
        self.pointer = None;
    }

    /// Cut along a world-space segment (for scripted experiments).
    pub fn cut(&mut self, segment: CutSegment) {
        if self.settled {
            self.pending_cuts.push(segment);
        }
    }

    /// Pixels per metre on screen (for drawing the brush outline in the UI).
    pub fn pixels_per_metre(&self) -> f32 {
        self.presenter.config.width as f32 / self.camera.extent[0]
    }

    pub fn reset(&mut self) {
        self.pending_reset = true;
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn paused(&self) -> bool {
        self.paused
    }

    pub fn set_color_mode(&mut self, mode: ColorMode) {
        self.renderer.color_mode = mode;
    }

    pub fn camera(&self) -> Camera {
        self.camera
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.presenter.resize(&self.ctx.device, width, height);
        self.camera = Camera::fit(self.solver.scene.config.domain, width, height);
    }

    /// Number of substeps to run for `dt` real seconds (fixed solver dt, accumulated).
    /// Never crosses the end of the settling phase within one frame, so each frame
    /// runs with a single set of controls.
    fn plan_substeps(&mut self, dt: f32) -> u32 {
        if self.paused {
            return 0;
        }
        // Clamp so a backgrounded tab doesn't produce a giant catch-up.
        self.accumulator += dt.clamp(0.0, 1.0 / 30.0) * self.time_scale;
        let step = self.solver.scene.dt;
        let wanted = (self.accumulator / step).floor() as u32;
        let mut n = wanted.min(self.max_substeps);
        self.throttled = wanted > self.max_substeps;
        if !self.settled {
            let to_settle = ((self.solver.scene.config.settle_time - self.sim_time) / step).ceil().max(1.0);
            n = n.min(to_settle as u32);
        }
        self.accumulator = if self.throttled { 0.0 } else { self.accumulator - n as f32 * step };
        n
    }

    /// Advance the simulation by `dt` real seconds and render a frame.
    pub fn frame(&mut self, dt: f32) {
        if let Some(t) = &mut self.timer {
            t.begin_frame();
        }
        self.solver.begin_frame();
        let Some(frame) = self.presenter.acquire(&self.ctx.device) else {
            return;
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });

        if self.pending_reset {
            self.solver.reset(&mut encoder);
            self.pending_reset = false;
            self.sim_time = if self.settled { self.solver.scene.config.settle_time } else { 0.0 };
            self.accumulator = 0.0;
            self.pending_cuts.clear();
        }

        // Holding the pointer still keeps cutting, with a growing radius.
        if let Some(last) = self.pointer.as_ref().map(|p| p.last) {
            self.push_cut(last, last);
            if let Some(p) = &mut self.pointer {
                p.held += dt;
            }
        }
        if !self.pending_cuts.is_empty() {
            self.solver.record_cut(&self.ctx.queue, &mut encoder, &self.pending_cuts);
            self.pending_cuts.clear();
        }

        let substeps = self.plan_substeps(dt);
        let controls = self.solver.scene.config.controls_at(self.sim_time);
        self.solver.set_controls(&self.ctx.queue, controls);
        self.solver.record(&mut encoder, substeps, self.timer.as_mut());
        self.sim_time += substeps as f32 * self.solver.scene.dt;
        self.last_substeps = substeps;
        if !self.settled && self.sim_time >= self.solver.scene.config.settle_time - 1e-6 {
            self.solver.save_snapshot(&mut encoder);
            self.settled = true;
            log::info!("snowpack settled at t = {:.2} s", self.sim_time);
        }
        self.solver.record_stats(&mut encoder);

        let size = [self.presenter.config.width, self.presenter.config.height];
        let ts = self.timer.as_mut().and_then(|t| t.render_pass());
        self.renderer.prepare(&self.ctx.queue, size, &self.camera, &self.solver);
        self.renderer.draw(&mut encoder, &view, &self.solver, ts);

        if let Some(t) = &self.timer {
            t.resolve(&mut encoder);
        }
        self.ctx.queue.submit(Some(encoder.finish()));
        if let Some(t) = &mut self.timer {
            t.after_submit();
        }
        self.solver.after_submit();
        self.ctx.queue.present(frame);

        // Drive map_async callbacks on native; a no-op on WebGPU.
        let _ = self.ctx.device.poll(wgpu::PollType::Poll);
        self.frame += 1;
    }

    pub fn stats(&self) -> FrameStats {
        FrameStats {
            gpu_ms: self.timer.as_ref().and_then(|t| t.last_ms()),
            frame: self.frame,
            particles: self.solver.num_particles,
            grid: self.solver.scene.grid,
            substeps: self.last_substeps,
            dt: self.solver.scene.dt,
            sim_time: self.sim_time,
            throttled: self.throttled,
            status: self.status(),
            gpu: self.solver.stats().unwrap_or_default(),
            brush_radius: self.current_radius(),
        }
    }

    pub fn status(&self) -> Status {
        if !self.settled {
            return Status::Settling;
        }
        match self.solver.stats() {
            Some(s) if s.moving_fraction() > 0.15 => Status::Avalanche,
            Some(s) if s.weak_failed_fraction() > 0.01 || s.slab_moving > 0 => Status::Cracking,
            _ => Status::Stable,
        }
    }
}
