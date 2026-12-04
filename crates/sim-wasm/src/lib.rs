#![cfg(target_arch = "wasm32")]
//! Browser bindings. Keeps the JS↔Rust surface small and coarse-grained:
//! one `frame()` call per animation frame, plus occasional parameter/interaction calls.

use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);
}

/// Snapshot of per-frame statistics.
#[wasm_bindgen]
#[derive(Clone, Copy)]
pub struct Stats {
    /// GPU ms of the last measured frame, NaN if timestamps are unavailable.
    #[wasm_bindgen(js_name = gpuMs)]
    pub gpu_ms: f32,
    pub particles: u32,
    #[wasm_bindgen(js_name = gridW)]
    pub grid_w: u32,
    #[wasm_bindgen(js_name = gridH)]
    pub grid_h: u32,
    pub substeps: u32,
    /// Solver time step in ms.
    #[wasm_bindgen(js_name = dtMs)]
    pub dt_ms: f32,
    #[wasm_bindgen(js_name = simTime)]
    pub sim_time: f32,
    pub throttled: bool,
}

#[wasm_bindgen]
pub struct Simulator {
    inner: sim_core::Simulator,
}

#[wasm_bindgen]
impl Simulator {
    /// Create a simulator rendering into `canvas`. Rejects if WebGPU is unavailable.
    pub async fn create(canvas: HtmlCanvasElement) -> Result<Simulator, JsError> {
        let (width, height) = (canvas.width(), canvas.height());
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::BROWSER_WEBGPU;
        let instance = wgpu::Instance::new(desc);
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| JsError::new(&format!("create surface: {e}")))?;
        let inner = sim_core::Simulator::new(&instance, surface, width, height)
            .await
            .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(Simulator { inner })
    }

    /// Advance by `dt` real seconds and render.
    pub fn frame(&mut self, dt: f32) {
        self.inner.frame(dt);
    }

    /// Resize the drawing buffer (device pixels).
    pub fn resize(&mut self, width: u32, height: u32) {
        self.inner.resize(width, height);
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    #[wasm_bindgen(js_name = setPaused)]
    pub fn set_paused(&mut self, paused: bool) {
        self.inner.set_paused(paused);
    }

    /// Slope angle in degrees. Rebuilds the scene.
    #[wasm_bindgen(js_name = setSlopeDeg)]
    pub fn set_slope_deg(&mut self, deg: f32) {
        let mut c = self.inner.config();
        c.slope_deg = deg.clamp(15.0, 60.0);
        self.inner.set_config(c);
    }

    /// Grid cell size in metres (quality). Rebuilds the scene.
    #[wasm_bindgen(js_name = setCellSize)]
    pub fn set_cell_size(&mut self, dx: f32) {
        let mut c = self.inner.config();
        c.dx = dx.clamp(0.03, 0.5);
        self.inner.set_config(c);
    }

    /// Snow–ground Coulomb friction coefficient. Rebuilds the scene.
    #[wasm_bindgen(js_name = setFriction)]
    pub fn set_friction(&mut self, mu: f32) {
        let mut c = self.inner.config();
        c.friction = mu.clamp(0.0, 2.0);
        self.inner.set_config(c);
    }

    /// 0 = snow, 1 = speed.
    #[wasm_bindgen(js_name = setColorMode)]
    pub fn set_color_mode(&mut self, mode: u32) {
        self.inner.set_color_mode(if mode == 1 {
            sim_core::ColorMode::Speed
        } else {
            sim_core::ColorMode::Snow
        });
    }

    #[wasm_bindgen(js_name = setTimeScale)]
    pub fn set_time_scale(&mut self, scale: f32) {
        self.inner.time_scale = scale.clamp(0.0, 4.0);
    }

    pub fn stats(&self) -> Stats {
        let s = self.inner.stats();
        Stats {
            gpu_ms: s.gpu_ms.unwrap_or(f32::NAN),
            particles: s.particles,
            grid_w: s.grid[0],
            grid_h: s.grid[1],
            substeps: s.substeps,
            dt_ms: s.dt * 1e3,
            sim_time: s.sim_time,
            throttled: s.throttled,
        }
    }

    #[wasm_bindgen(js_name = adapterName)]
    pub fn adapter_name(&self) -> String {
        let info = self.inner.adapter_info();
        if info.name.is_empty() {
            format!("{:?}", info.backend)
        } else {
            info.name.clone()
        }
    }
}
