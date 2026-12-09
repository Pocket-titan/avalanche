#![cfg(target_arch = "wasm32")]
//! Browser bindings. Keeps the JS↔Rust surface small and coarse-grained:
//! one `frame()` call per animation frame, plus occasional parameter/interaction calls.

use sim_core::{ColorMode, Dim};
use sim_model::{LayerKind, MAX_LAYERS, Scenario, Snowpack};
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
    /// 0 = settling, 1 = stable, 2 = cracking, 3 = avalanche, 4 = avalanche stopped,
    /// 5 = weak layer fractured but the slab held.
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
    /// Simulation sleeping because the snowpack is at rest.
    pub asleep: bool,
    /// Simulated time per real time (1 = real time).
    pub realtime: f32,
    /// Flow statistics (3D; 0 in 2D). Kinetic energy of the snowpack (J).
    pub kinetic: f32,
    /// Snow moving faster than 0.5 m/s (kg).
    #[wasm_bindgen(js_name = movingMass)]
    pub moving_mass: f32,
    /// Rms speed of the moving snow (m/s).
    #[wasm_bindgen(js_name = movingSpeed)]
    pub moving_speed: f32,
    /// Slab and bed snow broken loose (kg).
    #[wasm_bindgen(js_name = releasedMass)]
    pub released_mass: f32,
    /// Leading edge of the moving snow downhill of the last trigger point (m, horizontal along
    /// the fall line).
    #[wasm_bindgen(js_name = frontReach)]
    pub front_reach: f32,
    /// Weak-layer area failed since the last trigger (m²).
    #[wasm_bindgen(js_name = fracturedArea)]
    pub fractured_area: f32,
    /// The same as a fraction of the whole weak layer (0–1).
    #[wasm_bindgen(js_name = fracturedFraction)]
    pub fractured_fraction: f32,
    /// Triggers so far (changes when a new event starts) and the simulated time of the last (s).
    #[wasm_bindgen(js_name = triggerCount)]
    pub trigger_count: u32,
    #[wasm_bindgen(js_name = triggerTime)]
    pub trigger_time: f32,
    /// Resets and rebuilds so far: statistics are shown since the last one.
    #[wasm_bindgen(js_name = resetCount)]
    pub reset_count: u32,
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
        self.edit(|c| c.layers.set_weak_strength(p0), |c| c.layers.set_weak_strength(p0));
    }

    // ---- snowpack editing (active dimension) ----

    /// Load a scenario preset (see `scenarioName`) with its suggested weak-layer strength
    /// (read it back with `weakStrength`).
    #[wasm_bindgen(js_name = setScenario)]
    pub fn set_scenario(&mut self, id: u8) {
        let Some(sc) = Scenario::from_u8(id) else { return };
        let dx = self.active_dx_and_strength().0;
        let p0 = sc.suggested_strength(self.inner.dim() == Dim::Three);
        // Weak layers need ≥ 3 cells: 0.3 m at the 2D default, 0.75 m at the 3D default.
        let mut pack = sc.snowpack(LayerKind::WeakLayer.min_cells() * dx, p0);
        pack.enforce_min_thickness(dx);
        self.set_active_layers(pack);
    }

    /// Replace the active snowpack. `kinds` and `thickness` are bottom to top; thicknesses are
    /// raised to each kind's minimum for the current resolution.
    #[wasm_bindgen(js_name = setLayers)]
    pub fn set_layers(&mut self, kinds: Vec<u8>, thickness: Vec<f32>) {
        let (dx, p0) = self.active_dx_and_strength();
        let layers: Vec<(LayerKind, f32)> = kinds
            .iter()
            .zip(&thickness)
            .filter_map(|(&k, &t)| LayerKind::from_u8(k).map(|k| (k, t.clamp(0.0, 5.0))))
            .collect();
        if layers.is_empty() {
            return;
        }
        let mut pack = Snowpack::new(&layers);
        pack.set_weak_strength(p0);
        pack.enforce_min_thickness(dx);
        self.set_active_layers(pack);
    }

    /// Strength of the active snowpack's weak layer (kPa), or NaN if it has none.
    #[wasm_bindgen(js_name = weakStrength)]
    pub fn weak_strength(&self) -> f32 {
        self.active_layers().weak_strength().map_or(f32::NAN, |p| p / 1e3)
    }

    /// Active snowpack layer kinds, bottom to top.
    #[wasm_bindgen(js_name = layerKinds)]
    pub fn layer_kinds(&self) -> Vec<u8> {
        self.active_layers().kinds().iter().map(|k| *k as u8).collect()
    }

    /// Active snowpack layer thicknesses (m), bottom to top.
    #[wasm_bindgen(js_name = layerThickness)]
    pub fn layer_thickness(&self) -> Vec<f32> {
        self.active_layers().iter().map(|l| l.thickness).collect()
    }

    /// Display colours of the active layers (CSS hex), bottom to top; the top one is white.
    #[wasm_bindgen(js_name = layerColors)]
    pub fn layer_colors(&self) -> Vec<String> {
        self.active_layers().colors().iter().map(|c| hex(*c)).collect()
    }

    /// Minimum thickness (m) of a layer kind at the current resolution.
    #[wasm_bindgen(js_name = minThickness)]
    pub fn min_thickness(&self, kind: u8) -> f32 {
        LayerKind::from_u8(kind).map_or(0.0, |k| k.min_cells() * self.active_dx_and_strength().0)
    }

    #[wasm_bindgen(js_name = maxLayers)]
    pub fn max_layers(&self) -> u32 {
        MAX_LAYERS as u32
    }

    /// Grid cell size in metres for the active dimension. Rebuilds.
    #[wasm_bindgen(js_name = setCellSize)]
    pub fn set_cell_size(&mut self, dx: f32) {
        // Layers keep their minimum thickness in cells (weak layers ≥ 3) at the new resolution.
        match self.inner.dim() {
            Dim::Two => self.edit(
                |c| {
                    c.dx = dx.clamp(0.03, 0.5);
                    c.layers.enforce_min_thickness(c.dx);
                },
                |_| {},
            ),
            Dim::Three => self.edit(
                |_| {},
                |c| {
                    c.dx = dx.clamp(0.15, 0.6);
                    c.layers.enforce_min_thickness(c.dx);
                },
            ),
        }
    }

    /// Use real terrain for the 3D slope. `heights` (m) are samples on a regular grid,
    /// row-major `k * nx + i`, with `i` running down the fall line and `k` across it, `spacing`
    /// metres apart on the ground. The patch is scaled uniformly (slope angles are kept) to fit
    /// the box; the box height grows to fit the relief. Rebuilds.
    /// `width` (m) is the box's width across the slope, as `setSlopeWidth`; the patch should
    /// have the box's aspect (`BOX_LENGTH / width`).
    #[wasm_bindgen(js_name = setRealTerrain)]
    pub fn set_real_terrain(&mut self, heights: Vec<f32>, nx: u32, nz: u32, spacing: f32, width: f32) {
        if nx < 2 || nz < 2 || heights.len() != (nx * nz) as usize || spacing.is_nan() || spacing <= 0.0 {
            log::error!("setRealTerrain: bad grid ({nx} × {nz}, {} heights, spacing {spacing})", heights.len());
            return;
        }
        let patch = sim_model::three::ElevationPatch { nx, nz, spacing, heights };
        let mut c = self.inner.config3();
        c.domain[2] = clamp_width(width);
        let headroom = c.layers.total_thickness() + 4.0;
        let (hm, height) = patch.fit(c.domain[0], c.domain[2], 2.0, headroom);
        c.domain[1] = height.clamp(8.0, 48.0);
        c.heightmap = Some(std::sync::Arc::new(hm));
        self.inner.set_config3(c);
    }

    /// Back to the synthetic slope. Rebuilds.
    #[wasm_bindgen(js_name = clearRealTerrain)]
    pub fn clear_real_terrain(&mut self) {
        let mut c = self.inner.config3();
        c.heightmap = None;
        c.domain[1] = sim_core::Scene3Config::default().domain[1];
        self.inner.set_config3(c);
    }

    /// Snow character (3D): −1 dry powder, 0 default, +1 wet and sticky. Changes how released
    /// snow breaks up and flows, not what releases. Rebuilds.
    #[wasm_bindgen(js_name = setSnowType)]
    pub fn set_snow_type(&mut self, t: f32) {
        self.edit(|_| {}, |c| c.snow_type = t.clamp(-1.0, 1.0));
    }

    /// Width of the slope box across the fall line (m, 3D). With real terrain, load a patch of
    /// the new aspect with `setRealTerrain` instead. Rebuilds.
    #[wasm_bindgen(js_name = setSlopeWidth)]
    pub fn set_slope_width(&mut self, width: f32) {
        self.edit(|_| {}, |c| c.domain[2] = clamp_width(width));
    }

    /// Length of the slope box down the fall line (m, 3D).
    #[wasm_bindgen(js_name = slopeLength)]
    pub fn slope_length(&self) -> f32 {
        self.inner.config3().domain[0]
    }

    /// Cross-slope curvature of the 3D terrain (1/m; 0 = planar, > 0 = gully). Rebuilds.
    #[wasm_bindgen(js_name = setBowl)]
    pub fn set_bowl(&mut self, k: f32) {
        self.edit(|_| {}, |c| c.bowl = k.clamp(-0.05, 0.1));
    }

    /// 0 = natural, 1 = speed, 2 = damage/compaction, 3 = layers.
    #[wasm_bindgen(js_name = setColorMode)]
    pub fn set_color_mode(&mut self, mode: u32) {
        self.inner.set_color_mode(match mode {
            1 => ColorMode::Speed,
            2 => ColorMode::Softening,
            3 => ColorMode::Layers,
            _ => ColorMode::Natural,
        });
    }

    /// Saw only the weak layer (like a Propagation Saw Test) instead of everything.
    #[wasm_bindgen(js_name = setWeakLayerOnly)]
    pub fn set_weak_layer_only(&mut self, on: bool) {
        self.inner.brush.weak_only = on;
    }

    /// Pointer tool: 0 = saw, 1 = skier, 2 = explosive, 3 = snowball (all but the saw are 3D only).
    #[wasm_bindgen(js_name = setTool)]
    pub fn set_tool(&mut self, tool: u32) {
        self.inner.tool = match tool {
            1 => sim_core::Tool::Skier,
            2 => sim_core::Tool::Explosive,
            3 => sim_core::Tool::Snowball,
            _ => sim_core::Tool::Saw,
        };
    }

    /// The skier's route still ahead, in device pixels: [x0, y0, x1, y1, …] (empty if none).
    #[wasm_bindgen(js_name = skierRouteScreen)]
    pub fn skier_route_screen(&self) -> Vec<f32> {
        self.inner.skier_route_screen().into_iter().flatten().collect()
    }

    /// Skier position on screen (device pixels) as [x, y], or empty if there is no skier.
    #[wasm_bindgen(js_name = skierScreen)]
    pub fn skier_screen(&self) -> Vec<f32> {
        self.inner.skier_screen().map_or_else(Vec::new, |p| p.to_vec())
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

    /// Rotate the 3D view by quarter turns (±1), snapped to isometric angles.
    #[wasm_bindgen(js_name = rotateView)]
    pub fn rotate_view(&mut self, quarter_turns: i32) {
        self.inner.rotate_view(quarter_turns);
    }

    #[wasm_bindgen(js_name = resetView)]
    pub fn reset_view(&mut self) {
        self.inner.reset_view();
    }

    /// Sun direction: azimuth (0 = from downslope, 90 = from the side) and elevation, in degrees.
    #[wasm_bindgen(js_name = setSun)]
    pub fn set_sun(&mut self, azimuth_deg: f32, elevation_deg: f32) {
        self.inner.set_sun(azimuth_deg, elevation_deg.clamp(2.0, 90.0));
    }

    /// Sunlight brightness (1 = default).
    #[wasm_bindgen(js_name = setSunIntensity)]
    pub fn set_sun_intensity(&mut self, intensity: f32) {
        self.inner.set_sun_intensity(intensity.clamp(0.0, 3.0));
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
        let ev = self.inner.event_stats().unwrap_or_default();
        let (trigger_count, trigger_time) = self.inner.trigger();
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
            asleep: s.asleep,
            realtime: s.realtime,
            kinetic: ev.kinetic,
            moving_mass: ev.moving_mass,
            moving_speed: ev.moving_speed,
            released_mass: ev.released_mass,
            front_reach: ev.front_reach,
            fractured_area: ev.fractured_area,
            fractured_fraction: ev.fractured_fraction,
            trigger_count,
            trigger_time,
            reset_count: self.inner.resets(),
        }
    }

    /// Per-pass GPU times of the last measured frame (empty without timestamp support).
    #[wasm_bindgen(js_name = gpuBreakdown)]
    pub fn gpu_breakdown(&self) -> String {
        self.inner.gpu_breakdown()
    }

    /// Behave as on a GPU without timestamp queries (most phones), for testing.
    #[wasm_bindgen(js_name = disableGpuTimer)]
    pub fn disable_gpu_timer(&mut self) {
        self.inner.disable_gpu_timer();
    }

    #[wasm_bindgen(js_name = adapterName)]
    pub fn adapter_name(&self) -> String {
        let info = self.inner.adapter_info();
        if info.name.is_empty() { format!("{:?}", info.backend) } else { info.name.clone() }
    }
}

/// Static information about layer kinds and scenarios (for building the UI).
#[wasm_bindgen(js_name = layerKindList)]
pub fn layer_kind_list() -> Vec<u8> {
    LayerKind::ALL.iter().map(|k| *k as u8).collect()
}

#[wasm_bindgen(js_name = layerKindName)]
pub fn layer_kind_name(kind: u8) -> String {
    LayerKind::from_u8(kind).map_or_else(String::new, |k| k.name().to_string())
}

#[wasm_bindgen(js_name = layerKindColor)]
pub fn layer_kind_color(kind: u8) -> String {
    LayerKind::from_u8(kind).map_or_else(String::new, |k| hex(k.color()))
}

#[wasm_bindgen(js_name = layerKindIsWeak)]
pub fn layer_kind_is_weak(kind: u8) -> bool {
    LayerKind::from_u8(kind).is_some_and(|k| k.is_weak())
}

#[wasm_bindgen(js_name = scenarioName)]
pub fn scenario_name(id: u8) -> String {
    Scenario::from_u8(id).map_or_else(String::new, |s| s.name().to_string())
}

#[wasm_bindgen(js_name = scenarioCount)]
pub fn scenario_count() -> u8 {
    Scenario::ALL.len() as u8
}

fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

impl Simulator {
    fn active_layers(&self) -> Snowpack {
        match self.inner.dim() {
            Dim::Two => self.inner.config().layers,
            Dim::Three => self.inner.config3().layers,
        }
    }

    fn set_active_layers(&mut self, layers: Snowpack) {
        match self.inner.dim() {
            Dim::Two => self.edit(|c| c.layers = layers, |_| {}),
            Dim::Three => self.edit(|_| {}, |c| c.layers = layers),
        }
    }

    /// Cell size of the active dimension and the current weak-layer strength (Pa).
    fn active_dx_and_strength(&self) -> (f32, f32) {
        let (dx, layers) = match self.inner.dim() {
            Dim::Two => (self.inner.config().dx, self.inner.config().layers),
            Dim::Three => (self.inner.config3().dx, self.inner.config3().layers),
        };
        (dx, layers.weak_strength().unwrap_or(12.0e3))
    }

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

/// Allowed slope widths (m): narrower boxes get too few particles across, wider ones too many.
fn clamp_width(w: f32) -> f32 {
    if w.is_finite() { w.clamp(6.0, 24.0) } else { 15.0 }
}

fn to_dim(d: u32) -> Dim {
    if d == 2 { Dim::Two } else { Dim::Three }
}
