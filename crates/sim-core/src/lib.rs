//! Core of the avalanche simulator: GPU setup, the MPM solver, and rendering.
//!
//! This crate is platform-agnostic. `sim-native` and `sim-wasm` create a
//! `wgpu::Surface` for their window/canvas and hand it to [`Simulator::new`].
//! Headless users (tests, benchmarks) use [`GpuContext`] + [`Solver`] directly.

mod gpu;
mod render;
mod shader;
mod solver;
mod timer;

pub use gpu::{GpuContext, InitError, Presenter};
pub use render::{Camera, ColorMode};
pub use sim_model::{Scene, SceneConfig};
pub use solver::{GpuParticle, Solver, initial_particles};
pub use timer::GpuTimer;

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
        let timer = ctx
            .timestamps
            .then(|| GpuTimer::new(&ctx.device, &ctx.queue, 4));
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
        self.camera = Camera::fit(
            config.domain,
            self.presenter.config.width,
            self.presenter.config.height,
        );
        self.sim_time = 0.0;
        self.accumulator = 0.0;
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
    fn plan_substeps(&mut self, dt: f32) -> u32 {
        if self.paused {
            return 0;
        }
        // Clamp so a backgrounded tab doesn't produce a giant catch-up.
        self.accumulator += dt.clamp(0.0, 1.0 / 30.0) * self.time_scale;
        let step = self.solver.scene.dt;
        let wanted = (self.accumulator / step).floor() as u32;
        let n = wanted.min(self.max_substeps);
        self.throttled = wanted > self.max_substeps;
        self.accumulator = if self.throttled {
            0.0
        } else {
            self.accumulator - n as f32 * step
        };
        n
    }

    /// Advance the simulation by `dt` real seconds and render a frame.
    pub fn frame(&mut self, dt: f32) {
        if let Some(t) = &mut self.timer {
            t.begin_frame();
        }
        let Some(frame) = self.presenter.acquire(&self.ctx.device) else {
            return;
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        if self.pending_reset {
            self.solver.reset(&mut encoder);
            self.pending_reset = false;
            self.sim_time = 0.0;
            self.accumulator = 0.0;
        }

        let substeps = self.plan_substeps(dt);
        self.solver
            .record(&mut encoder, substeps, self.timer.as_mut());
        self.sim_time += substeps as f32 * self.solver.scene.dt;
        self.last_substeps = substeps;

        let size = [self.presenter.config.width, self.presenter.config.height];
        let ts = self.timer.as_mut().and_then(|t| t.render_pass());
        self.renderer
            .prepare(&self.ctx.queue, size, &self.camera, &self.solver);
        self.renderer.draw(&mut encoder, &view, &self.solver, ts);

        if let Some(t) = &self.timer {
            t.resolve(&mut encoder);
        }
        self.ctx.queue.submit(Some(encoder.finish()));
        if let Some(t) = &mut self.timer {
            t.after_submit();
        }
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
        }
    }
}
