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

    /// Advance by `dt` seconds and render.
    pub fn frame(&mut self, dt: f32) {
        self.inner.frame(dt);
    }

    /// Resize the drawing buffer (device pixels).
    pub fn resize(&mut self, width: u32, height: u32) {
        self.inner.resize(width, height);
    }

    #[wasm_bindgen(js_name = setSlopeDeg)]
    pub fn set_slope_deg(&mut self, deg: f32) {
        let mut p = self.inner.params();
        p.slope_deg = deg.clamp(0.0, 60.0);
        self.inner.set_params(p);
    }

    /// GPU time of the last measured frame in ms, or NaN if timestamps are unavailable.
    #[wasm_bindgen(js_name = gpuMs)]
    pub fn gpu_ms(&self) -> f32 {
        self.inner.stats().gpu_ms.unwrap_or(f32::NAN)
    }

    #[wasm_bindgen(js_name = adapterName)]
    pub fn adapter_name(&self) -> String {
        let info = self.inner.adapter_info();
        if info.name.is_empty() { format!("{:?}", info.backend) } else { info.name.clone() }
    }
}
