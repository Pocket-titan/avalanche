//! Core of the avalanche simulator: GPU setup, (soon) the MPM solver, and rendering.
//!
//! This crate is platform-agnostic. `sim-native` and `sim-wasm` create a
//! `wgpu::Surface` for their window/canvas and hand it to [`Simulator::new`].

mod gpu;
mod scene;
mod timer;

pub use gpu::{Gpu, InitError};

use scene::{ScenePass, SceneUniforms};
use timer::GpuTimer;

/// Per-frame statistics exposed to the UI.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameStats {
    /// Total GPU time of all timed passes, in ms (None until timestamps are available).
    pub gpu_ms: Option<f32>,
    pub frame: u64,
    pub width: u32,
    pub height: u32,
}

/// User-tunable parameters (grows as the solver lands).
#[derive(Debug, Clone, Copy)]
pub struct Params {
    pub slope_deg: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self { slope_deg: 38.0 }
    }
}

pub struct Simulator {
    gpu: Gpu,
    scene: ScenePass,
    timer: Option<GpuTimer>,
    params: Params,
    time: f32,
    frame: u64,
}

impl Simulator {
    pub async fn new(
        instance: &wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self, InitError> {
        let gpu = Gpu::new(instance, surface, width, height).await?;
        let scene = ScenePass::new(&gpu.device, gpu.config.format);
        let timer = gpu.timestamps.then(|| GpuTimer::new(&gpu.device, &gpu.queue, 16));
        Ok(Self { gpu, scene, timer, params: Params::default(), time: 0.0, frame: 0 })
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.gpu.adapter_info
    }

    pub fn params(&self) -> Params {
        self.params
    }

    pub fn set_params(&mut self, params: Params) {
        self.params = params;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.gpu.resize(width, height);
    }

    /// Advance the simulation by `dt` seconds and render a frame.
    pub fn frame(&mut self, dt: f32) {
        // Clamp dt so a backgrounded tab doesn't produce a giant step.
        self.time += dt.clamp(0.0, 0.1);

        if let Some(t) = &mut self.timer {
            t.begin_frame();
        }

        let Some(frame) = self.gpu.acquire() else { return };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

        let uniforms = SceneUniforms {
            resolution: [self.gpu.config.width as f32, self.gpu.config.height as f32],
            time: self.time,
            slope_deg: self.params.slope_deg,
            base_m: 1.2,
            weak_m: 0.6,
            slab_m: 2.2,
            view_width_m: 100.0,
        };
        self.scene.update(&self.gpu.queue, &uniforms);

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });

        let timestamps = self.timer.as_mut().and_then(|t| t.render_pass());
        self.scene.draw(&mut encoder, &view, timestamps);

        if let Some(t) = &self.timer {
            t.resolve(&mut encoder);
        }
        self.gpu.queue.submit(Some(encoder.finish()));
        if let Some(t) = &mut self.timer {
            t.after_submit();
        }
        self.gpu.queue.present(frame);

        // Drive map_async callbacks on native; a no-op on WebGPU.
        let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        self.frame += 1;
    }

    pub fn stats(&self) -> FrameStats {
        FrameStats {
            gpu_ms: self.timer.as_ref().and_then(|t| t.last_ms()),
            frame: self.frame,
            width: self.gpu.config.width,
            height: self.gpu.config.height,
        }
    }
}
