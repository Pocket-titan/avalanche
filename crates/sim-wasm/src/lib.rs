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
    /// 0 = settling, 1 = stable, 2 = cracking, 3 = avalanche.
    pub status: u32,
    /// Settling progress 0..1.
    #[wasm_bindgen(js_name = settleProgress)]
    pub settle_progress: f32,
    /// Fraction of slab particles moving faster than 0.5 m/s.
    #[wasm_bindgen(js_name = slabMoving)]
    pub slab_moving: f32,
    /// Fraction of the weak layer that has failed (damage > 0.5).
    #[wasm_bindgen(js_name = weakFailed)]
    pub weak_failed: f32,
    #[wasm_bindgen(js_name = maxSpeed)]
    pub max_speed: f32,
    /// Particles removed by cuts.
    pub removed: u32,
    /// Current brush radius in screen pixels (device pixels).
    #[wasm_bindgen(js_name = brushPx)]
    pub brush_px: f32,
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

    /// Weak-layer strength: initial consolidation pressure p0 in kPa. Rebuilds the scene.
    #[wasm_bindgen(js_name = setWeakStrength)]
    pub fn set_weak_strength(&mut self, kpa: f32) {
        let mut c = self.inner.config();
        c.layers[sim_model::material_id::WEAK as usize].material.p0 = kpa.clamp(1.0, 100.0) * 1e3;
        self.inner.set_config(c);
    }

    /// Slab thickness (slope-normal, m). Rebuilds the scene.
    #[wasm_bindgen(js_name = setSlabThickness)]
    pub fn set_slab_thickness(&mut self, m: f32) {
        let mut c = self.inner.config();
        c.layers[sim_model::material_id::SLAB as usize].thickness = m.clamp(0.2, 3.0);
        self.inner.set_config(c);
    }

    /// 0 = layers, 1 = speed, 2 = damage/compaction.
    #[wasm_bindgen(js_name = setColorMode)]
    pub fn set_color_mode(&mut self, mode: u32) {
        self.inner.set_color_mode(match mode {
            1 => sim_core::ColorMode::Speed,
            2 => sim_core::ColorMode::Softening,
            _ => sim_core::ColorMode::Layers,
        });
    }

    /// Saw only the weak layer (like a Propagation Saw Test) instead of everything.
    #[wasm_bindgen(js_name = setWeakLayerOnly)]
    pub fn set_weak_layer_only(&mut self, on: bool) {
        self.inner.brush.material_mask = if on { sim_core::CutSegment::WEAK_ONLY } else { sim_core::CutSegment::ALL };
    }

    /// Base brush radius in metres.
    #[wasm_bindgen(js_name = setBrushRadius)]
    pub fn set_brush_radius(&mut self, m: f32) {
        self.inner.brush.radius = m.clamp(0.05, 1.0);
    }

    /// Pointer events in device pixels (origin top-left of the canvas).
    #[wasm_bindgen(js_name = pointerDown)]
    pub fn pointer_down(&mut self, x: f32, y: f32) {
        self.inner.pointer_down([x, y]);
    }

    #[wasm_bindgen(js_name = pointerMove)]
    pub fn pointer_move(&mut self, x: f32, y: f32) {
        self.inner.pointer_move([x, y]);
    }

    #[wasm_bindgen(js_name = pointerUp)]
    pub fn pointer_up(&mut self) {
        self.inner.pointer_up();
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
            status: s.status as u32,
            settle_progress: (s.sim_time / self.inner.config().settle_time).min(1.0),
            slab_moving: s.gpu.moving_fraction(),
            weak_failed: s.gpu.weak_failed_fraction(),
            max_speed: s.gpu.max_speed(),
            removed: s.gpu.removed,
            brush_px: s.brush_radius * self.inner.pixels_per_metre(),
        }
    }

    #[wasm_bindgen(js_name = adapterName)]
    pub fn adapter_name(&self) -> String {
        let info = self.inner.adapter_info();
        if info.name.is_empty() { format!("{:?}", info.backend) } else { info.name.clone() }
    }
}
