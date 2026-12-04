#![cfg(target_arch = "wasm32")]
//! Browser bindings. Keeps the JS↔Rust surface small and coarse-grained:
//! one `frame()` call per animation frame, plus occasional parameter/interaction calls.

use sim_core::{ColorMode, CutSegment, Dim};
use sim_model::material_id;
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
    /// 1 in 2D.
    #[wasm_bindgen(js_name = gridD)]
    pub grid_d: u32,
    pub substeps: u32,
    #[wasm_bindgen(js_name = dtMs)]
    pub dt_ms: f32,
    #[wasm_bindgen(js_name = simTime)]
    pub sim_time: f32,
    pub throttled: bool,
    /// 0 = settling, 1 = stable, 2 = cracking, 3 = avalanche.
    pub status: u32,
    #[wasm_bindgen(js_name = settleProgress)]
    pub settle_progress: f32,
    #[wasm_bindgen(js_name = slabMoving)]
    pub slab_moving: f32,
    #[wasm_bindgen(js_name = weakFailed)]
    pub weak_failed: f32,
    #[wasm_bindgen(js_name = maxSpeed)]
    pub max_speed: f32,
    pub removed: u32,
    /// Current brush radius in device pixels.
    #[wasm_bindgen(js_name = brushPx)]
    pub brush_px: f32,
    /// Current 3D cut depth in metres (Infinity when sawing the weak layer only).
    #[wasm_bindgen(js_name = brushDepth)]
    pub brush_depth: f32,
    /// 2 or 3.
    pub dim: u32,
}

#[wasm_bindgen]
pub struct Simulator {
    inner: sim_core::Simulator,
}

#[wasm_bindgen]
impl Simulator {
    /// Create a simulator rendering into `canvas` (`dim` = 2 or 3). Rejects if WebGPU is unavailable.
    pub async fn create(canvas: HtmlCanvasElement, dim: u32) -> Result<Simulator, JsError> {
        let (width, height) = (canvas.width(), canvas.height());
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::BROWSER_WEBGPU;
        let instance = wgpu::Instance::new(desc);
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| JsError::new(&format!("create surface: {e}")))?;
        let inner = sim_core::Simulator::new(&instance, surface, width, height, to_dim(dim))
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

    /// Switch between the 2D cross-section (2) and the 3D slope (3). Rebuilds.
    #[wasm_bindgen(js_name = setDimension)]
    pub fn set_dimension(&mut self, dim: u32) {
        self.inner.set_dim(to_dim(dim));
    }

    /// Slope angle in degrees (both 2D and 3D). Rebuilds the active scene.
    #[wasm_bindgen(js_name = setSlopeDeg)]
    pub fn set_slope_deg(&mut self, deg: f32) {
        let deg = deg.clamp(15.0, 60.0);
        self.edit(|c| c.slope_deg = deg, |c| c.slope_deg = deg);
    }

    /// Weak-layer strength p0 in kPa (both). Rebuilds the active scene.
    #[wasm_bindgen(js_name = setWeakStrength)]
    pub fn set_weak_strength(&mut self, kpa: f32) {
        let p0 = kpa.clamp(1.0, 100.0) * 1e3;
        let w = material_id::WEAK as usize;
        self.edit(|c| c.layers[w].material.p0 = p0, |c| c.layers[w].material.p0 = p0);
    }

    /// Slab thickness in metres (both). Rebuilds the active scene.
    #[wasm_bindgen(js_name = setSlabThickness)]
    pub fn set_slab_thickness(&mut self, m: f32) {
        let m = m.clamp(0.2, 3.0);
        let s = material_id::SLAB as usize;
        self.edit(|c| c.layers[s].thickness = m, |c| c.layers[s].thickness = m);
    }

    /// Grid cell size in metres for the active dimension. Rebuilds.
    #[wasm_bindgen(js_name = setCellSize)]
    pub fn set_cell_size(&mut self, dx: f32) {
        match self.inner.dim() {
            Dim::Two => self.edit(|c| c.dx = dx.clamp(0.03, 0.5), |_| {}),
            Dim::Three => self.edit(|_| {}, |c| c.dx = dx.clamp(0.15, 0.6)),
        }
    }

    /// Cross-slope curvature of the 3D terrain (1/m; 0 = planar, > 0 = gully). Rebuilds.
    #[wasm_bindgen(js_name = setBowl)]
    pub fn set_bowl(&mut self, k: f32) {
        self.edit(|_| {}, |c| c.bowl = k.clamp(-0.05, 0.1));
    }

    /// 0 = layers, 1 = speed, 2 = damage/compaction.
    #[wasm_bindgen(js_name = setColorMode)]
    pub fn set_color_mode(&mut self, mode: u32) {
        self.inner.set_color_mode(match mode {
            1 => ColorMode::Speed,
            2 => ColorMode::Softening,
            _ => ColorMode::Layers,
        });
    }

    /// Saw only the weak layer (like a Propagation Saw Test) instead of everything.
    #[wasm_bindgen(js_name = setWeakLayerOnly)]
    pub fn set_weak_layer_only(&mut self, on: bool) {
        self.inner.brush.material_mask = if on { CutSegment::WEAK_ONLY } else { CutSegment::ALL };
    }

    /// Base brush radius in metres.
    #[wasm_bindgen(js_name = setBrushRadius)]
    pub fn set_brush_radius(&mut self, m: f32) {
        self.inner.brush.radius = m.clamp(0.05, 2.0);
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

    /// Rotate the 3D camera by a pointer drag in device pixels.
    pub fn orbit(&mut self, dx_px: f32, dy_px: f32) {
        self.inner.orbit(dx_px * 0.006, dy_px * 0.006);
    }

    /// Zoom the 3D camera (factor < 1 zooms in).
    pub fn zoom(&mut self, factor: f32) {
        self.inner.zoom(factor);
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
            grid_d: s.grid[2],
            substeps: s.substeps,
            dt_ms: s.dt * 1e3,
            sim_time: s.sim_time,
            throttled: s.throttled,
            status: s.status as u32,
            settle_progress: (s.sim_time / s.settle_time).min(1.0),
            slab_moving: s.gpu.moving_fraction(),
            weak_failed: s.gpu.weak_failed_fraction(),
            max_speed: s.gpu.max_speed(),
            removed: s.gpu.removed,
            brush_px: s.brush_radius * self.inner.pixels_per_metre(),
            brush_depth: s.brush_depth,
            dim: if s.dim == Dim::Two { 2 } else { 3 },
        }
    }

    /// Per-pass GPU times of the last measured frame (empty without timestamp support).
    #[wasm_bindgen(js_name = gpuBreakdown)]
    pub fn gpu_breakdown(&self) -> String {
        self.inner.gpu_breakdown()
    }

    #[wasm_bindgen(js_name = adapterName)]
    pub fn adapter_name(&self) -> String {
        let info = self.inner.adapter_info();
        if info.name.is_empty() { format!("{:?}", info.backend) } else { info.name.clone() }
    }
}

impl Simulator {
    /// Apply an edit to both configurations; the active world rebuilds if its config changed.
    fn edit(&mut self, two: impl FnOnce(&mut sim_core::SceneConfig), three: impl FnOnce(&mut sim_core::Scene3Config)) {
        let mut c2 = self.inner.config();
        two(&mut c2);
        self.inner.set_config(c2);
        let mut c3 = self.inner.config3();
        three(&mut c3);
        self.inner.set_config3(c3);
    }
}

fn to_dim(d: u32) -> Dim {
    if d == 2 { Dim::Two } else { Dim::Three }
}
