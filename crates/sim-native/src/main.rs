//! Native desktop runner: same `sim-core` as the web build, in a winit window.
//! Useful for a fast dev loop and GPU debuggers/profilers.
//!
//! Mouse: left-drag = cut, right-drag = orbit (3D), wheel = zoom (3D).
//! Keys: Space = pause, R = reset, C = cycle colour mode, Esc = quit. `--2d` for the cross-section.
//! `--bench` runs a headless solver benchmark instead.
//! `--pst [weak_p0_kPa] [slope_deg]` runs a headless propagation-saw-test sweep.

use std::sync::Arc;
use std::time::Instant;

use sim_core::{ColorMode, CutSegment, Dim, GpuContext, Scene, SceneConfig, Simulator, Solver, Solver3};
use sim_model::material_id;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

/// Layer indices of the Classic scenario (base, weak layer, slab) used by these tools.
const CLASSIC_WEAK: u32 = 1;
const CLASSIC_SLAB: u32 = 2;
/// Saw mask selecting the Classic weak layer.
const WEAK_MASK: u32 = 1 << CLASSIC_WEAK;

struct App {
    instance: wgpu::Instance,
    dim: Dim,
    state: Option<State>,
}

struct State {
    window: Arc<Window>,
    sim: Simulator,
    last: Instant,
    title_timer: Instant,
    frames_since_title: u32,
    color_mode: ColorMode,
    cursor: [f32; 2],
    cutting: bool,
    orbiting: bool,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Avalanche Simulator")
                        .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0)),
                )
                .expect("create window"),
        );
        let size = window.inner_size();
        let surface = self.instance.create_surface(window.clone()).expect("create surface");
        let sim = pollster::block_on(Simulator::new(&self.instance, surface, size.width, size.height, self.dim))
            .unwrap_or_else(|e| panic!("GPU init failed: {e}"));
        let now = Instant::now();
        self.state = Some(State {
            window,
            sim,
            last: now,
            title_timer: now,
            frames_since_title: 0,
            color_mode: ColorMode::Natural,
            cursor: [0.0; 2],
            cutting: false,
            orbiting: false,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested
            | WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key: Key::Named(NamedKey::Escape), state: ElementState::Pressed, .. },
                ..
            } => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key: Key::Named(NamedKey::Space), state: ElementState::Pressed, .. },
                ..
            } => {
                let p = s.sim.paused();
                s.sim.set_paused(!p);
            }
            WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key: Key::Character(c), state: ElementState::Pressed, .. },
                ..
            } => match c.as_str() {
                "r" => s.sim.reset(),
                "c" => {
                    s.color_mode = match s.color_mode {
                        ColorMode::Natural => ColorMode::Layers,
                        ColorMode::Layers => ColorMode::Speed,
                        ColorMode::Speed => ColorMode::Softening,
                        ColorMode::Softening => ColorMode::Natural,
                    };
                    s.sim.set_color_mode(s.color_mode);
                }
                _ => {}
            },
            WindowEvent::CursorMoved { position, .. } => {
                let p = [position.x as f32, position.y as f32];
                if s.orbiting {
                    s.sim.orbit((p[0] - s.cursor[0]) * 0.006, (p[1] - s.cursor[1]) * 0.006);
                }
                if s.cutting {
                    s.sim.pointer_move(p);
                }
                s.cursor = p;
            }
            WindowEvent::MouseInput { state, button, .. } => match (button, state) {
                (MouseButton::Left, ElementState::Pressed) => {
                    s.cutting = true;
                    s.sim.pointer_down(s.cursor);
                }
                (MouseButton::Left, ElementState::Released) => {
                    s.cutting = false;
                    s.sim.pointer_up();
                }
                (MouseButton::Right, st) => s.orbiting = st == ElementState::Pressed,
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                s.sim.zoom((-0.1 * lines).exp());
            }
            WindowEvent::Resized(size) => s.sim.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - s.last).as_secs_f32();
                s.last = now;
                s.sim.frame(dt);
                s.frames_since_title += 1;

                // Cheap stats display until the native app gets an overlay.
                let since = (now - s.title_timer).as_secs_f32();
                if since >= 0.5 {
                    let fps = s.frames_since_title as f32 / since;
                    let st = s.sim.stats();
                    let gpu = st.gpu_ms.map_or("n/a".into(), |ms| format!("{ms:.2} ms"));
                    s.window.set_title(&format!(
                        "Avalanche Simulator — {fps:.0} fps, GPU {gpu}, {} particles, {} substeps, t = {:.1} s",
                        st.particles, st.substeps, st.sim_time
                    ));
                    s.title_timer = now;
                    s.frames_since_title = 0;
                }
                s.window.request_redraw();
            }
            _ => {}
        }
    }
}

/// Headless benchmark: substep throughput at several resolutions.
fn bench() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    println!(
        "{:>6} {:>10} {:>11} {:>10} {:>12} {:>14}",
        "dx(m)", "particles", "grid", "dt(ms)", "ms/substep", "substeps@60Hz"
    );
    for dx in [0.2, 0.1, 0.05] {
        let scene = Scene::build(SceneConfig { dx, ..Default::default() });
        let (dt, grid) = (scene.dt, scene.grid);
        let solver = Solver::new(&ctx.device, scene);
        let run = |n: u32| {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, n, None);
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        };
        run(50); // warm-up
        let n = 1000;
        let t0 = Instant::now();
        run(n);
        let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        let needed = (1.0 / 60.0 / dt as f64).ceil();
        println!(
            "{dx:>6.2} {:>10} {:>11} {:>10.3} {ms:>12.4} {:>9.0} ({:.1} ms)",
            solver.num_particles,
            format!("{}x{}", grid[0], grid[1]),
            dt * 1e3,
            needed,
            needed * ms
        );
    }
}

/// Run `seconds` of simulated time following the settling schedule from `*t`.
fn advance(ctx: &GpuContext, solver: &mut Solver, t: &mut f32, seconds: f32) {
    let dt = solver.scene.dt;
    let mut remaining = (seconds / dt).round() as u32;
    while remaining > 0 {
        let n = remaining.min(200);
        let c = solver.scene.config.controls_at(*t);
        solver.set_controls(&ctx.queue, c);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        solver.record(&mut enc, n, None);
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        *t += n as f32 * dt;
        remaining -= n;
    }
}

/// Headless propagation saw test: saw the weak layer upslope→downslope over increasing
/// lengths and report how much of the slab releases.
fn pst(weak_p0_kpa: f32, slope_deg: f32) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = SceneConfig { slope_deg, ..Default::default() };
    config.layers.set_weak_strength(weak_p0_kpa * 1e3);
    let mut solver = Solver::new(&ctx.device, Scene::build(config));
    let terrain = solver.scene.terrain;
    let weak_mid = config.layers[0].thickness + 0.5 * config.layers[1].thickness;

    let mut t = 0.0;
    advance(&ctx, &mut solver, &mut t, config.settle_time);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.save_snapshot(&mut enc);
    ctx.queue.submit(Some(enc.finish()));
    let settled = solver.read_stats_blocking(&ctx.device, &ctx.queue);
    println!(
        "slope {slope_deg}°, weak layer p0 = {weak_p0_kpa} kPa, slab {} m, dx {} m — settled: {} slab moving, {} weak failed",
        config.layers[2].thickness, config.dx, settled.slab_moving, settled.weak_failed
    );
    println!("{:>8} {:>10} {:>12} {:>12} {:>10}", "cut (m)", "removed", "weak failed", "slab moving", "max v");

    // Point on the weak layer at horizontal position x.
    let on_weak = |x: f32| {
        let n = terrain.normal(x);
        [x + n[0] * weak_mid, terrain.height(x) + n[1] * weak_mid]
    };
    let x_start = 0.35 * terrain.x_toe;
    let cos = 1.0 / (1.0 + terrain.slope_tan * terrain.slope_tan).sqrt();
    for len in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0] {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        solver.reset(&mut enc);
        ctx.queue.submit(Some(enc.finish()));
        let radius = 0.5 * config.layers[1].thickness + 0.05;
        let seg = CutSegment::new(on_weak(x_start), on_weak(x_start + len * cos), radius, WEAK_MASK);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        if len > 0.0 {
            solver.record_cut(&ctx.queue, &mut enc, &[seg]);
        }
        ctx.queue.submit(Some(enc.finish()));
        let mut tt = config.settle_time;
        advance(&ctx, &mut solver, &mut tt, 4.0);
        let s = solver.read_stats_blocking(&ctx.device, &ctx.queue);
        println!(
            "{len:>8.2} {:>10} {:>11.1}% {:>11.1}% {:>8.4} m/s",
            s.removed,
            100.0 * s.weak_failed_fraction(),
            100.0 * s.moving_fraction(),
            s.max_speed()
        );
    }
}

/// Diagnostics: stress state of each layer after settling, relative to its yield surface.
fn diag(weak_p0_kpa: f32) {
    use sim_ref::constitutive::{MatConst, p0, svd2};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = SceneConfig::default();
    config.layers.set_weak_strength(weak_p0_kpa * 1e3);
    let mut solver = Solver::new(&ctx.device, Scene::build(config));
    let mut t = 0.0;
    advance(&ctx, &mut solver, &mut t, config.settle_time);
    let parts = solver.read_particles(&ctx.device, &ctx.queue);
    let terrain = solver.scene.terrain;
    for (id, name) in [(0u32, "base"), (1, "weak"), (2, "slab")] {
        let mat = MatConst::from(&config.layers[id as usize].material);
        let mut rows: Vec<(f64, f64, f64, f32, f32)> = Vec::new(); // (ratio, p, q, x, depth)
        for g in parts.iter().filter(|p| p.material == id) {
            let f = [[g.f[0] as f64, g.f[2] as f64], [g.f[1] as f64, g.f[3] as f64]];
            let (_, sig, _) = svd2(f);
            let eps = [sig[0].ln(), sig[1].abs().ln()];
            let tr = eps[0] + eps[1];
            let p = -mat.kappa * tr;
            let q = 1.5f64.sqrt() * 2.0 * mat.mu * ((eps[0] - 0.5 * tr).powi(2) + (eps[1] - 0.5 * tr).powi(2)).sqrt();
            let pz = p0(g.alpha as f64, &mat);
            // Yield ratio: q relative to the yield q at this p (∞ if p outside [-βp0, p0]).
            let qy2 = -mat.m * mat.m * (p + mat.beta * pz) * (p - pz) / (1.0 + 2.0 * mat.beta);
            let ratio = if qy2 > 0.0 { q / qy2.sqrt() } else { f64::INFINITY };
            rows.push((ratio, p, q, g.x[0], terrain.sdf(g.x)));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let pct = |k: usize| rows[(rows.len() - 1) * k / 100];
        let over = rows.iter().filter(|r| r.0 > 1.0).count();
        println!(
            "{name}: {} particles, {over} over yield; ratio p50 {:.2} p90 {:.2} p99 {:.2}",
            rows.len(),
            pct(50).0,
            pct(90).0,
            pct(99).0
        );
        let mean_p = rows.iter().map(|r| r.1).sum::<f64>() / rows.len() as f64;
        let mean_q = rows.iter().map(|r| r.2).sum::<f64>() / rows.len() as f64;
        println!("    mean p {:.0} Pa, mean q {:.0} Pa", mean_p, mean_q);
        for r in rows.iter().rev().take(4) {
            println!("    worst: ratio {:.2} p {:.0} q {:.0} at x {:.1} depth {:.2}", r.0, r.1, r.2, r.3, r.4);
        }
    }
}

/// Profile along the slope after a weak-layer cut: slab speed and weak-layer damage per bin.
fn profile(weak_p0_kpa: f32, seconds: f32) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = SceneConfig::default();
    config.layers.set_weak_strength(weak_p0_kpa * 1e3);
    let mut solver = Solver::new(&ctx.device, Scene::build(config));
    let terrain = solver.scene.terrain;
    let mut t = 0.0;
    advance(&ctx, &mut solver, &mut t, config.settle_time);
    let weak_mid = config.layers[0].thickness + 0.5 * config.layers[1].thickness;
    let on_weak = |x: f32| {
        let n = terrain.normal(x);
        [x + n[0] * weak_mid, terrain.height(x) + n[1] * weak_mid]
    };
    let x0 = 0.35 * terrain.x_toe;
    let cos = 1.0 / (1.0 + terrain.slope_tan * terrain.slope_tan).sqrt();
    let seg = CutSegment::new(on_weak(x0), on_weak(x0 + 4.0 * cos), 0.2, WEAK_MASK);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record_cut(&ctx.queue, &mut enc, &[seg]);
    ctx.queue.submit(Some(enc.finish()));
    println!("cut at x = {x0:.1}..{:.1} m, weak p0 = {weak_p0_kpa} kPa", x0 + 4.0 * cos);
    let initial = solver.read_particles(&ctx.device, &ctx.queue);
    let initial_n: Vec<usize> = (0..13)
        .map(|b| initial.iter().filter(|p| p.material == CLASSIC_SLAB && (p.x[0] / 5.0) as usize == b).count())
        .collect();
    println!("initial slab particles per 5 m bin: {initial_n:?}");
    for step in 1..=3 {
        advance(&ctx, &mut solver, &mut t, seconds / 3.0);
        let parts = solver.read_particles(&ctx.device, &ctx.queue);
        println!("t = {:.1} s after cut", step as f32 * seconds / 3.0);
        println!("{:>8} {:>10} {:>12} {:>12} {:>14}", "x bin", "slab n", "slab |v|", "slab damage", "weak damage");
        for b in 0..13 {
            let (lo, hi) = (b as f32 * 5.0, b as f32 * 5.0 + 5.0);
            let mut acc = [(0.0f32, 0.0f32, 0u32); 3];
            for p in parts.iter().filter(|p| p.material != material_id::DEAD) {
                // Bin by initial-ish position: use current x.
                if p.x[0] >= lo && p.x[0] < hi {
                    let a = &mut acc[p.material as usize];
                    a.0 += (p.v[0] * p.v[0] + p.v[1] * p.v[1]).sqrt();
                    a.1 += p.damage;
                    a.2 += 1;
                }
            }
            let mean = |a: (f32, f32, u32), k: usize| {
                if a.2 == 0 {
                    f32::NAN
                } else if k == 0 {
                    a.0 / a.2 as f32
                } else {
                    a.1 / a.2 as f32
                }
            };
            println!(
                "{:>3}-{:<4} {:>10} {:>10.2} m/s {:>12.2} {:>14.2}",
                lo,
                hi,
                acc[2].2,
                mean(acc[2], 0),
                mean(acc[2], 1),
                mean(acc[1], 1)
            );
        }
    }
}

/// Headless 3D saw test: remove a full-width weak-layer band of length L (down the fall line)
/// and report how much of the slab releases.
fn pst3(weak_p0_kpa: f32, slope_deg: f32, scenario: u8) {
    use sim_core::CutSegment3;
    use sim_model::three::{Scene3, Scene3Config};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = Scene3Config { slope_deg, ..Default::default() };
    let sc = sim_model::Scenario::from_u8(scenario).expect("scenario id 0..3");
    config.layers = sc.snowpack(0.75, weak_p0_kpa * 1e3);
    // PST_DX: run at another resolution (as the Low/High quality presets do in the browser).
    config.snow_type = std::env::var("SNOW_TYPE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    if let Some(dx) = std::env::var("PST_DX").ok().and_then(|v| v.parse().ok()) {
        config.dx = dx;
        config.layers.enforce_min_thickness(dx);
    }
    let weak_mask = config.layers.weak_mask();
    let mut solver = Solver3::new(&ctx.device, Scene3::build(config.clone()));
    let terrain = solver.scene.terrain.clone();
    let dt = solver.scene.dt;
    let advance3 = |solver: &mut Solver3, t: &mut f32, seconds: f32| {
        let mut remaining = (seconds / dt).round() as u32;
        while remaining > 0 {
            let n = remaining.min(100);
            solver.set_controls(&ctx.queue, config.controls_at(*t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, n, None);
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            *t += n as f32 * dt;
            remaining -= n;
        }
    };
    let mut t = 0.0;
    advance3(&mut solver, &mut t, config.settle_time);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.save_snapshot(&mut enc);
    ctx.queue.submit(Some(enc.finish()));
    println!(
        "3D: {}, slope {slope_deg}°, weak p0 = {weak_p0_kpa} kPa, {} particles, dx {} m",
        sc.name(),
        solver.num_particles,
        config.dx
    );
    println!("{:>8} {:>10} {:>12} {:>12} {:>10}", "cut (m)", "removed", "weak failed", "slab moving", "max v");
    let x0 = 0.4 * terrain.x_toe;
    let d = config.domain[2];
    // PST_CUTS="1.2,1.4": cut lengths to try (m).
    let cuts: Vec<f32> = std::env::var("PST_CUTS")
        .ok()
        .map(|v| v.split(',').filter_map(|c| c.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![0.0, 0.5, 1.0, 2.0, 4.0]);
    for len in cuts {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        solver.reset(&mut enc);
        ctx.queue.submit(Some(enc.finish()));
        if len > 0.0 {
            let g = |z: f32| [x0, terrain.height(x0, z), z];
            // A segment across the slope with lateral radius L/2 removes a band ≈ L long.
            // PST3_WIDTH limits it to a centred part of the slope width (local trigger).
            let w: f32 = std::env::var("PST3_WIDTH").ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            let (z0, z1) = (0.5 * (d - w), 0.5 * (d + w));
            let seg = CutSegment3::new(g(z0), g(z1), 0.5 * len, f32::INFINITY, weak_mask);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record_cut(&ctx.queue, &mut enc, &[seg]);
            ctx.queue.submit(Some(enc.finish()));
        }
        let mut tt = config.settle_time;
        advance3(&mut solver, &mut tt, 4.0);
        let s = solver.read_stats_blocking(&ctx.device, &ctx.queue);
        if std::env::var("PST3_WIDTH").is_ok() {
            // Lateral extent of the release: moving slab fraction near the walls vs the centre.
            let parts = solver.read_particles(&ctx.device, &ctx.queue);
            let slab_ids: Vec<u32> = config
                .layers
                .roles()
                .iter()
                .enumerate()
                .filter(|(_, r)| **r == sim_model::Role::Slab)
                .map(|(i, _)| i as u32)
                .collect();
            let frac = |zlo: f32, zhi: f32| {
                let sel: Vec<_> =
                    parts.iter().filter(|p| slab_ids.contains(&p.material) && p.x[2] >= zlo && p.x[2] < zhi).collect();
                let mv = sel.iter().filter(|p| (p.v[0].powi(2) + p.v[1].powi(2) + p.v[2].powi(2)).sqrt() > 0.5).count();
                100.0 * mv as f32 / sel.len().max(1) as f32
            };
            println!(
                "   moving by width: edges {:.0}% / {:.0}%, centre {:.0}%",
                frac(0.0, 2.5),
                frac(d - 2.5, d),
                frac(0.5 * d - 1.5, 0.5 * d + 1.5)
            );
        }
        if std::env::var("PST3_PROBE").is_ok() && len == 2.0 {
            let parts = solver.read_particles(&ctx.device, &ctx.queue);
            let weak: Vec<_> = parts.iter().filter(|p| p.material == CLASSIC_WEAK).collect();
            let full = weak.iter().filter(|p| p.damage >= 1.0).count();
            let half = weak.iter().filter(|p| p.damage >= 0.5).count();
            println!("  probe: weak {} particles, D>=0.5: {half}, D>=1: {full}", weak.len());
            for b in 0..6 {
                let (lo, hi) = (b as f32 * 5.0, b as f32 * 5.0 + 5.0);
                let sl: Vec<_> =
                    parts.iter().filter(|p| p.material == CLASSIC_SLAB && p.x[0] >= lo && p.x[0] < hi).collect();
                let wk: Vec<_> = weak.iter().filter(|p| p.x[0] >= lo && p.x[0] < hi).collect();
                let mv = |v: &[f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let sv = sl.iter().map(|p| mv(&p.v)).sum::<f32>() / sl.len().max(1) as f32;
                let wd = wk.iter().map(|p| p.damage).sum::<f32>() / wk.len().max(1) as f32;
                let walpha = wk.iter().map(|p| p.alpha).sum::<f32>() / wk.len().max(1) as f32;
                println!(
                    "  x {lo:>4}-{hi:<4} slab n {:>6} |v| {sv:.3}  weak n {:>6} mean D {wd:.2} mean alpha {walpha:.3}",
                    sl.len(),
                    wk.len()
                );
            }
        }
        println!(
            "{len:>8.2} {:>10} {:>11.1}% {:>11.1}% {:>8.3} m/s",
            s.removed,
            100.0 * s.weak_failed_fraction(),
            100.0 * s.moving_fraction(),
            s.max_speed()
        );
    }
}

/// Snowball (3D): drop a 1 m snowball near the top of the default slope and track its centre,
/// speed, size (rms radius: grows as it picks up snow, jumps if it breaks apart) and the
/// snowpack's response.
fn snowball3(weak_p0_kpa: f32) {
    use sim_model::three::{Scene3, Scene3Config};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = Scene3Config::default();
    config.layers.set_weak_strength(weak_p0_kpa * 1e3);
    let mut solver = Solver3::new(&ctx.device, Scene3::build(config.clone()));
    let (dt, terrain) = (solver.scene.dt, solver.scene.terrain.clone());
    let mut t = 0.0;
    let run = |solver: &mut Solver3, t: &mut f32, seconds: f32| {
        let mut left = (seconds / dt) as u32;
        while left > 0 {
            let k = left.min(50);
            solver.set_controls(&ctx.queue, config.controls_at(*t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, k, None);
            ctx.queue.submit(Some(enc.finish()));
            *t += k as f32 * dt;
            left -= k;
        }
    };
    run(&mut solver, &mut t, config.settle_time);
    let (x, z) = (0.25 * terrain.x_toe, 0.5 * config.domain[2]);
    let n = terrain.normal(x, z);
    let total = config.total_thickness();
    let r = 0.5;
    let c = [0, 1, 2].map(|k| [x, terrain.height(x, z), z][k] + n[k] * (total + r + 0.3));
    let down = {
        let d = [n[0] * n[1], n[1] * n[1] - 1.0, n[2] * n[1]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        d.map(|v| v / l)
    };
    let v = down.map(|d| d * 1.0);
    let omega = [n[1] * v[2] - n[2] * v[1], n[2] * v[0] - n[0] * v[2], n[0] * v[1] - n[1] * v[0]].map(|w| w / r);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    assert!(solver.record_snowball(&ctx.queue, &mut enc, c, r, v, omega));
    ctx.queue.submit(Some(enc.finish()));
    // Like the app: one snowball pick-up pass per 60 Hz frame.
    let frame = (1.0 / 60.0 / dt).round().max(1.0) as u32;
    let run = |solver: &mut Solver3, t: &mut f32, seconds: f32| {
        let mut left = (seconds / dt) as u32;
        while left > 0 {
            let k = left.min(frame);
            solver.set_controls(&ctx.queue, config.controls_at(*t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record_balls(&ctx.queue, &mut enc);
            solver.record(&mut enc, k, None);
            ctx.queue.submit(Some(enc.finish()));
            *t += k as f32 * dt;
            left -= k;
        }
    };
    let shell_id = solver.scene.shell_material();
    let ball_id = solver.scene.snowball_material();
    let start = solver.scene.spawn_start() as usize;
    println!("snowball r {r} m dropped at x {:.1} m (toe at {:.1} m), weak p0 {weak_p0_kpa} kPa", c[0], terrain.x_toe);
    println!(
        "{:>5} {:>6} {:>7} {:>8} {:>7} {:>8} {:>9} {:>10} {:>9}",
        "t", "core", "shell", "x", "speed", "rms r", "spin w", "weak fail", "slab mov"
    );
    for k in 0..=16 {
        if k > 0 {
            run(&mut solver, &mut t, 0.5);
        }
        let parts = solver.read_particles(&ctx.device, &ctx.queue);
        let ball: Vec<_> = parts[start..].iter().filter(|p| p.material == ball_id).collect();
        let m = ball.len() as f32;
        let cx = [0, 1, 2].map(|a| ball.iter().map(|p| p.x[a]).sum::<f32>() / m);
        let cv = [0, 1, 2].map(|a| ball.iter().map(|p| p.v[a]).sum::<f32>() / m);
        let rms = (ball.iter().map(|p| (0..3).map(|a| (p.x[a] - cx[a]).powi(2)).sum::<f32>()).sum::<f32>() / m).sqrt();
        // Spin about the centre: mean |r × (v − v_c)| / |r|².
        let spin = ball
            .iter()
            .map(|p| {
                let d = [0, 1, 2].map(|a| p.x[a] - cx[a]);
                let u = [0, 1, 2].map(|a| p.v[a] - cv[a]);
                let cr = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
                let d2 = d.iter().map(|v| v * v).sum::<f32>().max(1e-6);
                (cr.iter().map(|v| v * v).sum::<f32>()).sqrt() / d2
            })
            .sum::<f32>()
            / m;
        let speed = cv.iter().map(|v| v * v).sum::<f32>().sqrt();
        let shell = parts.iter().filter(|p| p.material == shell_id).count();
        let nearest = parts[..start]
            .iter()
            .filter(|p| p.material < ball_id)
            .map(|p| (0..3).map(|a| (p.x[a] - cx[a]).powi(2)).sum::<f32>().sqrt())
            .fold(f32::INFINITY, f32::min);
        if std::env::var("BALL_DEBUG").is_ok() {
            let near = |d: f32| {
                parts
                    .iter()
                    .filter(|p| p.material == shell_id)
                    .filter(|p| (0..3).map(|a| (p.x[a] - cx[a]).powi(2)).sum::<f32>().sqrt() < d)
                    .count()
            };
            println!(
                "      centre y {:.2}, nearest snowpack particle {nearest:.3} m, shell within 0.8 m: {}, within 1.2 m: {}",
                cx[1],
                near(0.8),
                near(1.2)
            );
        }
        let s = solver.read_stats_blocking(&ctx.device, &ctx.queue);
        println!(
            "{:>5.1} {:>6} {:>7} {:>8.2} {:>7.2} {:>8.3} {:>9.2} {:>9.1}% {:>8.1}%",
            0.5 * k as f32,
            ball.len(),
            shell,
            cx[0],
            speed,
            rms,
            spin,
            100.0 * s.weak_failed_fraction(),
            100.0 * s.moving_fraction()
        );
    }
}

/// Explosive (3D): the app's ~1 kg surface charge at `x_frac` of the way down to the toe, then
/// the flow statistics every 0.1 s (to tune the status classifier on).
fn explosive3(weak_p0_kpa: f32, x_frac: f32, seconds: f32) {
    use sim_core::Impulse;
    use sim_model::three::{Scene3, Scene3Config};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = Scene3Config::default();
    config.layers.set_weak_strength(weak_p0_kpa * 1e3);
    let mut solver = Solver3::new(&ctx.device, Scene3::build(config.clone()));
    let (dt, terrain) = (solver.scene.dt, solver.scene.terrain.clone());
    let mut t = 0.0;
    let frame = (1.0 / 60.0 / dt).round().max(1.0) as u32;
    let run = |solver: &mut Solver3, t: &mut f32, seconds: f32| {
        let mut left = (seconds / dt).round() as u32;
        while left > 0 {
            let k = left.min(frame);
            solver.set_controls(&ctx.queue, config.controls_at(*t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, k, None);
            ctx.queue.submit(Some(enc.finish()));
            *t += k as f32 * dt;
            left -= k;
        }
    };
    run(&mut solver, &mut t, config.settle_time);
    let (x, z) = (x_frac * terrain.x_toe, 0.5 * config.domain[2]);
    let n = terrain.normal(x, z);
    let total = config.total_thickness();
    let c = [0, 1, 2].map(|k| [x, terrain.height(x, z), z][k] + n[k] * total);
    solver.set_stats_origin(&ctx.queue, [x, z], 1);
    let base = solver.read_stats_blocking(&ctx.device, &ctx.queue);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record_impulse(&ctx.queue, &mut enc, Impulse::explosive(c, 1.0, 3.5, 12.0));
    ctx.queue.submit(Some(enc.finish()));
    println!("explosive at x {x:.1} m (toe {:.1} m), weak p0 {weak_p0_kpa} kPa", terrain.x_toe);
    println!(
        "{:>5} {:>9} {:>6} {:>10} {:>7} {:>8} {:>9}",
        "t", "moving kg", "rms", "released", "front", "weak %", "slab mov"
    );
    let steps = (seconds / 0.1).round() as u32;
    for k in 0..=steps {
        if k > 0 {
            run(&mut solver, &mut t, 0.1);
        }
        let s = solver.read_stats_blocking(&ctx.device, &ctx.queue);
        let f = solver.flow_stats().expect("flow stats");
        let rms = (2.0 * f.moving_kinetic / f.moving_mass.max(1.0)).sqrt();
        println!(
            "{:>5.1} {:>9.0} {:>6.2} {:>10.0} {:>7.1} {:>7.2}% {:>9}",
            0.1 * k as f32,
            f.moving_mass,
            rms,
            f.released_mass,
            f.front(8),
            100.0 * (s.weak_failed.saturating_sub(base.weak_failed)) as f32 / s.weak_alive.max(1) as f32,
            s.slab_moving
        );
    }
}

/// Crack propagation speed (3D): saw a full-width band of the weak layer, then track how far
/// the failed zone (weak-layer particles with damage ≥ 0.5) extends up- and downslope over time.
fn crack3(weak_p0_kpa: f32, cut_len: f32) {
    use sim_core::CutSegment3;
    use sim_model::three::{Scene3, Scene3Config};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = Scene3Config::default();
    config.layers.set_weak_strength(weak_p0_kpa * 1e3);
    let weak_mask = config.layers.weak_mask();
    let mut solver = Solver3::new(&ctx.device, Scene3::build(config.clone()));
    let (dt, terrain) = (solver.scene.dt, solver.scene.terrain.clone());
    let mut t = 0.0;
    let run = |solver: &mut Solver3, t: &mut f32, n: u32| {
        let mut left = n;
        while left > 0 {
            let k = left.min(50);
            solver.set_controls(&ctx.queue, config.controls_at(*t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, k, None);
            ctx.queue.submit(Some(enc.finish()));
            *t += k as f32 * dt;
            left -= k;
        }
    };
    run(&mut solver, &mut t, (config.settle_time / dt).ceil() as u32);
    let x0 = 0.4 * terrain.x_toe;
    let d = config.domain[2];
    let g = |z: f32| [x0, terrain.height(x0, z), z];
    let seg = CutSegment3::new(g(0.0), g(d), 0.5 * cut_len, f32::INFINITY, weak_mask);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record_cut(&ctx.queue, &mut enc, &[seg]);
    ctx.queue.submit(Some(enc.finish()));
    // Distance along the slope surface (the fall line is +x).
    let along = |x: f32| -> f32 {
        let (mut s, steps) = (0.0, 200);
        let (a, b) = (x0.min(x), x0.max(x));
        let h = (b - a) / steps as f32;
        for i in 0..steps {
            let (xa, xb) = (a + i as f32 * h, a + (i + 1) as f32 * h);
            s += ((xb - xa).powi(2) + (terrain.height(xb, 0.5 * d) - terrain.height(xa, 0.5 * d)).powi(2)).sqrt();
        }
        s * (x - x0).signum()
    };
    println!("weak p0 {weak_p0_kpa} kPa, cut {cut_len} m at x = {x0:.1} m (toe {:.1} m)", terrain.x_toe);
    println!("{:>8} {:>10} {:>10} {:>10}", "t (ms)", "up (m)", "down (m)", "failed %");
    let weak: Vec<u32> = (0..config.layers.len() as u32).filter(|i| weak_mask & (1 << i) != 0).collect();
    let mut rows = Vec::new();
    let every = (0.01 / dt).round().max(1.0) as u32; // ~10 ms
    for k in 0..=150 {
        let parts = solver.read_particles(&ctx.device, &ctx.queue);
        // Front = furthest failed particle, ignoring isolated ones: take the 1st/99th percentile.
        let mut xs: Vec<f32> = parts
            .iter()
            .filter(|p| weak.contains(&p.material) && p.damage >= 0.5 && (p.x[0] - x0).abs() > 0.5 * cut_len)
            .map(|p| p.x[0])
            .collect();
        let total = parts.iter().filter(|p| weak.contains(&p.material)).count().max(1);
        xs.sort_by(|a, b| a.total_cmp(b));
        let (up, down) = if xs.len() > 20 {
            (along(xs[xs.len() / 100]).min(0.0), along(xs[xs.len() * 99 / 100]).max(0.0))
        } else {
            (0.0, 0.0)
        };
        let ms = k as f32 * every as f32 * dt * 1e3;
        if k % 5 == 0 {
            println!("{ms:>8.0} {:>10.2} {:>10.2} {:>9.1}%", -up, down, 100.0 * xs.len() as f32 / total as f32);
        }
        rows.push((ms, -up, down));
        run(&mut solver, &mut t, every);
    }
    // Speed from a linear fit while the front is between 1 m and 8 m from the cut.
    for (name, col) in [("upslope", 1), ("downslope", 2)] {
        let pts: Vec<(f32, f32)> = rows
            .iter()
            .map(|r| (r.0 * 1e-3, if col == 1 { r.1 } else { r.2 }))
            .filter(|p| p.1 > 1.0 && p.1 < 8.0)
            .collect();
        if pts.len() < 3 {
            println!("{name}: front didn't travel 1–8 m");
            continue;
        }
        let n = pts.len() as f32;
        let (mt, mx) = (pts.iter().map(|p| p.0).sum::<f32>() / n, pts.iter().map(|p| p.1).sum::<f32>() / n);
        let cov: f32 = pts.iter().map(|p| (p.0 - mt) * (p.1 - mx)).sum();
        let var: f32 = pts.iter().map(|p| (p.0 - mt).powi(2)).sum();
        println!("{name}: crack speed ≈ {:.1} m/s ({} samples)", cov / var, pts.len());
    }
}

/// Flow statistics (3D): saw the weak layer across the default slope and print the GPU flow
/// statistics the UI plots (kinetic energy, moving and released mass, front).
fn flow3(weak_p0_kpa: f32, seconds: f32) {
    use sim_core::CutSegment3;
    use sim_model::three::{Scene3, Scene3Config};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = Scene3Config::default();
    config.layers.set_weak_strength(weak_p0_kpa * 1e3);
    let weak_mask = config.layers.weak_mask();
    let mut solver = Solver3::new(&ctx.device, Scene3::build(config.clone()));
    let (dt, terrain) = (solver.scene.dt, solver.scene.terrain.clone());
    let mut t = 0.0;
    let step = |solver: &mut Solver3, t: &mut f32, n: u32| {
        let mut left = n;
        while left > 0 {
            let k = left.min(50);
            solver.set_controls(&ctx.queue, config.controls_at(*t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, k, None);
            ctx.queue.submit(Some(enc.finish()));
            *t += k as f32 * dt;
            left -= k;
        }
    };
    step(&mut solver, &mut t, (config.settle_time / dt).ceil() as u32);
    let x0 = 0.4 * terrain.x_toe;
    let d = config.domain[2];
    let g = |z: f32| [x0, terrain.height(x0, z), z];
    let seg = CutSegment3::new(g(0.0), g(d), 1.0, f32::INFINITY, weak_mask);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record_cut(&ctx.queue, &mut enc, &[seg]);
    ctx.queue.submit(Some(enc.finish()));
    solver.set_stats_origin(&ctx.queue, [x0, 0.5 * d], 1);
    println!("weak p0 {weak_p0_kpa} kPa, cut at x = {x0:.1} m (toe {:.1} m)", terrain.x_toe);
    println!(
        "{:>6} {:>10} {:>10} {:>10} {:>8} {:>7}",
        "t (s)", "KE (kJ)", "moving t", "released t", "front m", "max v"
    );
    let every = (0.1 / dt).round() as u32;
    let mut el = 0.0;
    while el <= seconds {
        let s = solver.read_stats_blocking(&ctx.device, &ctx.queue);
        let f = solver.flow_stats().unwrap_or_default();
        println!(
            "{el:>6.1} {:>10.2} {:>10.2} {:>10.2} {:>8.2} {:>7.2}",
            f.kinetic * 1e-3,
            f.moving_mass * 1e-3,
            f.released_mass * 1e-3,
            f.front(8),
            s.max_speed()
        );
        step(&mut solver, &mut t, every);
        el += every as f32 * dt;
    }
    // Cost of the statistics pass (it runs once per frame): many passes in one submission.
    for _ in 0..3 {
        let n = 500;
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        for _ in 0..n {
            solver.record_stats(&mut enc);
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let t0 = std::time::Instant::now();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        for _ in 0..n {
            solver.record_stats(&mut enc);
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        println!(
            "stats pass: {:.3} ms each ({} particles)",
            t0.elapsed().as_secs_f64() * 1e3 / n as f64,
            solver.num_particles
        );
    }
}

/// Headless 3D benchmark of a running avalanche: settle, saw the weak layer across the slope,
/// let it flow, then time substeps at several moments (particle order degrades as snow moves).
fn bench3_flow() {
    use sim_core::CutSegment3;
    use sim_model::three::{Scene3, Scene3Config};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let config = Scene3Config::default();
    let weak_mask = config.layers.weak_mask();
    let mut solver = Solver3::new(&ctx.device, Scene3::build(config.clone()));
    let (dt, terrain) = (solver.scene.dt, solver.scene.terrain.clone());
    let run = |solver: &mut Solver3, t: &mut f32, n: u32| {
        let mut left = n;
        while left > 0 {
            let k = left.min(50);
            solver.set_controls(&ctx.queue, config.controls_at(*t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, k, None);
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            *t += k as f32 * dt;
            left -= k;
        }
    };
    let mut t = 0.0;
    run(&mut solver, &mut t, (config.settle_time / dt).ceil() as u32);
    let x0 = 0.4 * terrain.x_toe;
    let d = config.domain[2];
    let g = |z: f32| [x0, terrain.height(x0, z), z];
    let seg = CutSegment3::new(g(0.0), g(d), 1.0, f32::INFINITY, weak_mask);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record_cut(&ctx.queue, &mut enc, &[seg]);
    ctx.queue.submit(Some(enc.finish()));
    let start = t;
    for _ in 0..12 {
        let t0 = Instant::now();
        run(&mut solver, &mut t, 200);
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 200.0;
        let s = solver.read_stats_blocking(&ctx.device, &ctx.queue);
        println!(
            "t = {:>4.1} s after cut: {ms:.4} ms/substep, {:.0}% slab moving, max v {:.1} m/s",
            t - start,
            100.0 * s.moving_fraction(),
            s.max_speed()
        );
        run(&mut solver, &mut t, (1.0 / dt) as u32);
    }
}

/// Headless 3D render benchmark: per-pass GPU times at a few resolutions, for the settled
/// snowpack and (optionally, `--bench-render flow`) mid-avalanche.
fn bench_render(flow: bool) {
    use sim_core::{Camera3, CutSegment3, GpuTimer, Renderer3};
    use sim_model::three::{Scene3, Scene3Config};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    assert!(ctx.timestamps, "needs timestamp queries");
    let config = Scene3Config::default();
    let mut solver = Solver3::new(&ctx.device, Scene3::build(config.clone()));
    let dt = solver.scene.dt;
    let mut t = 0.0;
    let mut run = |solver: &mut Solver3, seconds: f32| {
        let mut left = (seconds / dt) as u32;
        while left > 0 {
            let k = left.min(50);
            solver.set_controls(&ctx.queue, config.controls_at(t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, k, None);
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            t += k as f32 * dt;
            left -= k;
        }
    };
    run(&mut solver, config.settle_time);
    if flow {
        let terrain = solver.scene.terrain.clone();
        let x0 = 0.4 * terrain.x_toe;
        let g = |z: f32| [x0, terrain.height(x0, z), z];
        let seg = CutSegment3::new(g(0.0), g(config.domain[2]), 1.0, f32::INFINITY, config.layers.weak_mask());
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        solver.record_cut(&ctx.queue, &mut enc, &[seg]);
        ctx.queue.submit(Some(enc.finish()));
        // BENCH_T=<s>: time after the cut (default 7 s, mid-avalanche).
        run(&mut solver, std::env::var("BENCH_T").ok().and_then(|v| v.parse().ok()).unwrap_or(7.0));
    }
    let format = wgpu::TextureFormat::Bgra8Unorm;
    let mut renderer = Renderer3::new(&ctx.device, format, &solver);
    let camera = Camera3::fit(config.domain);
    let mut timer = GpuTimer::new(&ctx.device, &ctx.queue, 12);
    println!("{} particles, {}", solver.num_particles, if flow { "mid-avalanche" } else { "settled" });
    // 585x1266: a phone in portrait (390x844 CSS px at the 1.5x render-scale cap).
    for size in [[585u32, 1266u32], [1280, 800], [1920, 1200], [2880, 1800]] {
        let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bench target"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let mut sums: Vec<(&'static str, f32)> = Vec::new();
        let frames = 60;
        let mut wall = 0.0;
        for f in 0..frames + 10 {
            let t0 = Instant::now();
            timer.begin_frame();
            if f >= 10 {
                for &(l, ms) in timer.last_passes() {
                    match sums.iter_mut().find(|(m, _)| *m == l) {
                        Some(e) => e.1 += ms,
                        None => sums.push((l, ms)),
                    }
                }
            }
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            renderer.prepare(&ctx.queue, size, &camera, &solver, 1.0 / 60.0);
            renderer.draw(&ctx.device, &mut enc, &view, size, &solver, Some(&mut timer));
            timer.resolve(&mut enc);
            ctx.queue.submit(Some(enc.finish()));
            timer.after_submit();
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            if f >= 10 {
                wall += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        println!("{:>4}x{:<4} wall {:.2} ms/frame", size[0], size[1], wall / frames as f64);
        // BENCH_IMAGE=path.ppm saves the 1920x1200 frame for visual comparisons (and the phone
        // frame as path-phone.ppm).
        if let Ok(path) = std::env::var("BENCH_IMAGE") {
            match size {
                [1920, 1200] => save_ppm(&ctx, &target, size, &path),
                [585, 1266] => save_ppm(&ctx, &target, size, &path.replace(".ppm", "-phone.ppm")),
                _ => {}
            }
        }
        let total: f32 = sums.iter().map(|s| s.1).sum::<f32>() / frames as f32;
        let parts: Vec<String> = sums.iter().map(|(l, ms)| format!("{l} {:.2}", ms / frames as f32)).collect();
        println!("{:>4}x{:<4} total {total:.2} ms: {}", size[0], size[1], parts.join(" · "));
    }
    // Close-up of the release zone (crown and flanks), for judging shading detail.
    if let Ok(path) = std::env::var("BENCH_IMAGE") {
        let size = [1920u32, 1200u32];
        let terrain = solver.scene.terrain.clone();
        let x = 0.85 * terrain.x_toe;
        let z = 0.5 * config.domain[2];
        let close = Camera3 { half_height: 4.0, target: [x, terrain.height(x, z) + 0.5, z], ..camera };
        let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("close target"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        // Default sun, then low and behind the slope (backlit: shows light through thin snow).
        for (suffix, az, el) in
            [("-close.ppm", renderer.sun_azimuth, renderer.sun_elevation), ("-back.ppm", 200.0, 20.0)]
        {
            (renderer.sun_azimuth, renderer.sun_elevation) = (az, el);
            // Enough frames for the temporal anti-aliasing to converge.
            for _ in 0..30 {
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                renderer.prepare(&ctx.queue, size, &close, &solver, 1.0 / 60.0);
                renderer.draw(&ctx.device, &mut enc, &view, size, &solver, None);
                ctx.queue.submit(Some(enc.finish()));
                ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            }
            save_ppm(&ctx, &target, size, &path.replace(".ppm", suffix));
        }
    }
}

fn save_ppm(ctx: &GpuContext, texture: &wgpu::Texture, size: [u32; 2], path: &str) {
    let row = (size[0] * 4).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("image readback"),
        size: (row * size[1]) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
        },
        wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
    );
    ctx.queue.submit(Some(enc.finish()));
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    let mut out = format!("P6 {} {} 255\n", size[0], size[1]).into_bytes();
    for y in 0..size[1] {
        for x in 0..size[0] {
            let i = (y * row + x * 4) as usize;
            out.extend_from_slice(&[data[i + 2], data[i + 1], data[i]]); // BGRA → RGB
        }
    }
    std::fs::write(path, out).expect("write image");
}

/// Headless 3D benchmark.
fn bench3() {
    use sim_model::three::{Scene3, Scene3Config};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    println!(
        "{:>6} {:>10} {:>14} {:>10} {:>12} {:>14}",
        "dx(m)", "particles", "grid", "dt(ms)", "ms/substep", "substeps@60Hz"
    );
    for dx in [0.35, 0.25, 0.2] {
        let scene = Scene3::build(Scene3Config { dx, ..Default::default() });
        let (dt, grid) = (scene.dt, scene.grid);
        let mut solver = Solver3::new(&ctx.device, scene);
        solver.set_controls(&ctx.queue, sim_model::Controls { gravity_scale: 1.0, damping_rate: 0.0, plastic: true });
        let run = |n: u32| {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, n, None);
            ctx.queue.submit(Some(enc.finish()));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        };
        run(20);
        let n = 200;
        let t0 = Instant::now();
        run(n);
        let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        let needed = (1.0 / 60.0 / dt as f64).ceil();
        let fresh = Solver3::new(&ctx.device, Scene3::build(Scene3Config { dx, ..Default::default() }));
        let k = fresh.profile_kernels(&ctx.device, &ctx.queue, 50);
        println!("         kernels: p2g {:.3} ms, grid_update {:.3} ms, fused g2p2g {:.3} ms", k[0], k[1], k[2]);
        println!(
            "{dx:>6.2} {:>10} {:>14} {:>10.3} {ms:>12.4} {:>9.0} ({:.1} ms)",
            solver.num_particles,
            format!("{}x{}x{}", grid[0], grid[1], grid[2]),
            dt * 1e3,
            needed,
            needed * ms
        );
    }
}

/// Runout comparison with AvaFrame (tools/avaframe): instant release of the whole slab on the
/// slope (the weak layer under it is sawn out at t = 0, like a depth-averaged model's release),
/// then track the flow until it stops. Writes, to `out_dir`:
/// - `front.csv`: t, front x (furthest x with ≥ 5 cm of released snow), mean and p99 speed
/// - `profile.csv`: final deposit thickness of released snow along x (width-averaged)
/// - `bed.asc`: the surface the slab slides on (ground + snow that didn't move), ESRI ASCII grid
/// - `release.txt`: release rectangle, slope-normal thickness, density, mass
///
/// The domain is lengthened (`length` m, default 60) so the flow stops before the end wall.
fn runout3(length: f32, seconds: f32, out_dir: &str) {
    use sim_core::CutSegment3;
    use sim_model::three::{Scene3, Scene3Config};
    use std::fmt::Write as _;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let ctx = pollster::block_on(GpuContext::new(&instance, None)).expect("GPU");
    let mut config = Scene3Config::default();
    config.domain[0] = length;
    // DEBRIS_DYN=<deg> / DEBRIS_RATE=<1/s>: override the rate-weakening debris friction.
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
    config.debris_friction_dyn_deg = env("DEBRIS_DYN").unwrap_or(config.debris_friction_dyn_deg);
    config.snow_type = env("SNOW_TYPE").unwrap_or(0.0);
    config.debris_weakening_rate = env("DEBRIS_RATE").unwrap_or(config.debris_weakening_rate);
    println!(
        "snow type {}: debris friction residual at rest → {}° when sheared fast (half at {} 1/s), cohesion {} Pa",
        config.snow_type,
        config.debris_dyn_deg(),
        config.debris_weakening_rate,
        config.debris_cohesion()
    );
    let scene = Scene3::build(config.clone());
    let live = scene.spawn_start() as usize;
    let densities: Vec<f32> = config.layers.iter().map(|l| l.material.density).collect();
    let spacing = config.dx / config.ppc_axis as f32;
    let mut solver = Solver3::new(&ctx.device, scene);
    let (dt, terrain) = (solver.scene.dt, solver.scene.terrain.clone());
    let d = config.domain[2];
    let mut t = 0.0;
    let run = |solver: &mut Solver3, t: &mut f32, seconds: f32| {
        let mut left = (seconds / dt).round() as u32;
        while left > 0 {
            let k = left.min(50);
            solver.set_controls(&ctx.queue, config.controls_at(*t));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, k, None);
            ctx.queue.submit(Some(enc.finish()));
            *t += k as f32 * dt;
            left -= k;
        }
    };
    run(&mut solver, &mut t, config.settle_time);
    // Saw out the weak layer under the whole slope at once: a lattice of short pieces (the
    // ground is curved across the slope, so long straight strips would miss the middle).
    let weak_mask = config.layers.weak_mask();
    let g = |x: f32, z: f32| [x, terrain.height(x, z), z];
    let lattice = |x_from: f32, x_to: f32, mask: u32| -> Vec<CutSegment3> {
        let xs = (0..).map(|i| x_from + 0.5 * i as f32).take_while(|&x| x < x_to);
        xs.flat_map(|x| (0..(d / 0.5).ceil() as u32).map(move |k| (x, k as f32 * 0.5)))
            .map(|(x, z)| CutSegment3::new(g(x, z), g(x, z + 0.5), 0.4, f32::INFINITY, mask))
            .collect()
    };
    let mut segs = lattice(0.25, terrain.x_toe, weak_mask);
    // RUNOUT_CLEAR_FLAT=1: also remove the snow above the base layer on the runout flat, so the
    // flow isn't held back by the snowpack it runs into (a depth-averaged model has none).
    if std::env::var("RUNOUT_CLEAR_FLAT").is_ok() {
        segs.extend(lattice(terrain.x_toe + 0.75, length, ((1u32 << config.layers.len()) - 1) & !1));
    }
    for chunk in segs.chunks(sim_core::MAX_SEGMENTS) {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        solver.record_cut(&ctx.queue, &mut enc, chunk);
        ctx.queue.submit(Some(enc.finish()));
    }
    let start = solver.read_particles(&ctx.device, &ctx.queue);
    let t0 = t;
    let mass = |p: &sim_core::GpuParticle3| p.vol0 * densities[p.material as usize];
    let alive = |p: &sim_core::GpuParticle3| p.material != material_id::DEAD;
    // Snow extent across the slope (the box walls confine it).
    let (z_lo, z_hi) = start[..live]
        .iter()
        .filter(|p| alive(p))
        .fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.x[2]), b.max(p.x[2])));
    let width = z_hi - z_lo + spacing;
    let bin = 0.5;
    let nbins = (length / bin).ceil() as usize;
    let profile = |parts: &[sim_core::GpuParticle3], released: &dyn Fn(usize) -> bool, rho: f32| -> Vec<f32> {
        let mut m = vec![0.0f32; nbins];
        for (i, p) in parts[..live].iter().enumerate() {
            if alive(p) && released(i) {
                let b = ((p.x[0] / bin) as usize).min(nbins - 1);
                m[b] += mass(p);
            }
        }
        m.iter().map(|m| m / (rho * bin * width)).collect()
    };
    let front_of = |h: &[f32]| h.iter().rposition(|&h| h >= 0.05).map_or(0.0, |b| (b as f32 + 1.0) * bin);

    // Track the flow; "released" is decided at the end (moved > 1 m), so log raw frames first.
    let every = 0.25;
    let mut frames: Vec<(f32, Vec<sim_core::GpuParticle3>)> = Vec::new();
    while t - t0 < seconds {
        run(&mut solver, &mut t, every);
        let parts = solver.read_particles(&ctx.device, &ctx.queue);
        // RUNOUT_PROFILE=1: speed and damage through the depth at mid-slope (x 8–12 m).
        if std::env::var("RUNOUT_PROFILE").is_ok() && ((t - t0) - 2.0).abs() < 0.13 {
            let mut bins = [(0.0f32, 0.0f32, 0u32, 0u32); 24];
            for p in parts[..live].iter().filter(|p| alive(p) && (8.0..12.0).contains(&p.x[0])) {
                let n = terrain.normal(p.x[0], p.x[2]);
                let h = (p.x[1] - terrain.height(p.x[0], p.x[2])) * n[1];
                let k = ((h / 0.125) as usize).min(23);
                let speed = (p.v[0].powi(2) + p.v[1].powi(2) + p.v[2].powi(2)).sqrt();
                bins[k] = (bins[k].0 + speed, bins[k].1 + p.damage, bins[k].2 + 1, p.material);
            }
            println!("t = {:.2} s: height above ground (m), mean speed, mean damage, material", t - t0);
            for (k, b) in bins.iter().enumerate().filter(|(_, b)| b.2 > 0) {
                println!("  {:.3} {:6.2} {:5.2} {}", (k as f32 + 0.5) * 0.125, b.0 / b.2 as f32, b.1 / b.2 as f32, b.3);
            }
        }
        let moving = parts[..live]
            .iter()
            .filter(|p| alive(p) && (p.v[0].powi(2) + p.v[1].powi(2) + p.v[2].powi(2)) > 0.1)
            .count();
        frames.push((t - t0, parts));
        if t - t0 > 3.0 && moving < 50 {
            break;
        }
    }
    let end = &frames.last().expect("frames").1;
    let released: Vec<bool> = (0..live)
        .map(|i| {
            let (a, b) = (&start[i], &end[i]);
            alive(a)
                && alive(b)
                && ((b.x[0] - a.x[0]).powi(2) + (b.x[1] - a.x[1]).powi(2) + (b.x[2] - a.x[2]).powi(2)) > 1.0
        })
        .collect();
    let rel = |i: usize| released[i];
    let m_rel: f32 = (0..live).filter(|&i| rel(i)).map(|i| mass(&start[i])).sum();
    let vol_rel: f32 = (0..live).filter(|&i| rel(i)).map(|i| start[i].vol0).sum();
    let rho = m_rel / vol_rel;

    let mut csv = String::from("t,front_x,mean_speed,p99_speed\n");
    for (ft, parts) in &frames {
        let h = profile(parts, &rel, rho);
        let mut speeds: Vec<(f32, f32)> = (0..live)
            .filter(|&i| rel(i) && alive(&parts[i]))
            .map(|i| {
                let v = parts[i].v;
                ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(), mass(&parts[i]))
            })
            .collect();
        let mw: f32 = speeds.iter().map(|s| s.1).sum();
        let mean = speeds.iter().map(|s| s.0 * s.1).sum::<f32>() / mw.max(1e-6);
        speeds.sort_by(|a, b| a.0.total_cmp(&b.0));
        let p99 = speeds.get(speeds.len() * 99 / 100).map_or(0.0, |s| s.0);
        writeln!(csv, "{ft:.2},{:.2},{mean:.2},{p99:.2}", front_of(&h)).unwrap();
    }
    // Starting and final state.
    let mut prof = String::from("x,thickness\n");
    for (b, h) in profile(end, &rel, rho).iter().enumerate() {
        writeln!(prof, "{:.2},{h:.4}", (b as f32 + 0.5) * bin).unwrap();
    }

    // Release: rectangle spanning the released snow's start positions; slope-normal thickness
    // from its mass over the true (inclined) surface area.
    let mut xs: Vec<f32> = (0..live).filter(|&i| rel(i)).map(|i| start[i].x[0]).collect();
    xs.sort_by(|a, b| a.total_cmp(b));
    let (x0, x1) = (xs[xs.len() / 200] - 0.5 * spacing, xs[xs.len() * 199 / 200] + 0.5 * spacing);
    let zc = 0.5 * d;
    let steps = 400;
    let surface_len: f32 = (0..steps)
        .map(|k| {
            let (a, b) = (x0 + (x1 - x0) * k as f32 / steps as f32, x0 + (x1 - x0) * (k + 1) as f32 / steps as f32);
            ((b - a).powi(2) + (terrain.height(b, zc) - terrain.height(a, zc)).powi(2)).sqrt()
        })
        .sum();
    let thickness = m_rel / (rho * surface_len * width);
    // Centre-of-mass travel angle (start → end): a Coulomb block's equals atan(μ).
    let com = |parts: &[sim_core::GpuParticle3]| {
        let mut c = [0.0f32; 2];
        for i in (0..live).filter(|&i| rel(i)) {
            let m = mass(&start[i]);
            c[0] += m * parts[i].x[0];
            c[1] += m * parts[i].x[1];
        }
        [c[0] / m_rel, c[1] / m_rel]
    };
    let (ca, cb) = (com(&start), com(end));
    let travel_deg = ((ca[1] - cb[1]) / (cb[0] - ca[0])).atan().to_degrees();
    let runout = front_of(&profile(end, &rel, rho));
    let release = format!(
        "x0 {x0:.3}\nx1 {x1:.3}\nz0 {:.3}\nz1 {:.3}\nthickness {thickness:.4}\nrho {rho:.1}\nmass {m_rel:.0}\n\
         x_toe {:.3}\nslope_deg {}\nduration {:.2}\nrunout_x {runout:.2}\ncom_travel_deg {travel_deg:.2}\n",
        z_lo - 0.5 * spacing,
        z_hi + 0.5 * spacing,
        terrain.x_toe,
        config.slope_deg,
        frames.last().unwrap().0,
    );

    // Bed: ground plus the snow that stayed put (initial positions), on a 0.25 m grid.
    let cell = 0.25;
    let (ncols, nrows) = ((length / cell).round() as usize, (d / cell).round() as usize);
    let mut bed = vec![f32::MIN; ncols * nrows];
    for (i, p) in start[..live].iter().enumerate() {
        if alive(p) && !rel(i) {
            let (c, r) = ((p.x[0] / cell) as usize, (p.x[2] / cell) as usize);
            if c < ncols && r < nrows {
                let top = p.x[1] + 0.5 * spacing;
                bed[r * ncols + c] = bed[r * ncols + c].max(top);
            }
        }
    }
    let mut asc =
        format!("ncols {ncols}\nnrows {nrows}\nxllcorner 0\nyllcorner 0\ncellsize {cell}\nnodata_value -9999\n");
    for r in (0..nrows).rev() {
        // ESRI grids start at the top (largest y = our z).
        let row: Vec<String> = (0..ncols)
            .map(|c| {
                let (x, z) = ((c as f32 + 0.5) * cell, (r as f32 + 0.5) * cell);
                format!("{:.3}", bed[r * ncols + c].max(terrain.height(x, z)))
            })
            .collect();
        asc.push_str(&row.join(" "));
        asc.push('\n');
    }
    std::fs::create_dir_all(out_dir).expect("output dir");
    for (name, body) in [("front.csv", &csv), ("profile.csv", &prof), ("release.txt", &release), ("bed.asc", &asc)] {
        std::fs::write(format!("{out_dir}/{name}"), body).expect("write");
    }
    println!("{release}");
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn"))
        .init();
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--pst3") {
        let num = |k: usize, default: f32| args.get(i + k).and_then(|s| s.parse().ok()).unwrap_or(default);
        return pst3(num(1, 15.0), num(2, 42.0), num(3, 0.0) as u8);
    }
    if let Some(i) = args.iter().position(|a| a == "--bench-render") {
        return bench_render(args.get(i + 1).is_some_and(|a| a == "flow"));
    }
    if let Some(i) = args.iter().position(|a| a == "--snowball3") {
        return snowball3(args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(15.0));
    }
    if let Some(i) = args.iter().position(|a| a == "--runout3") {
        let num = |k: usize, default: f32| args.get(i + k).and_then(|s| s.parse().ok()).unwrap_or(default);
        let out = args.get(i + 3).map_or("runout3", String::as_str);
        return runout3(num(1, 60.0), num(2, 40.0), out);
    }
    if let Some(i) = args.iter().position(|a| a == "--explosive3") {
        let arg = |k: usize, d: f32| args.get(i + k).and_then(|s| s.parse().ok()).unwrap_or(d);
        return explosive3(arg(1, 15.0), arg(2, 0.3), arg(3, 8.0));
    }
    if let Some(i) = args.iter().position(|a| a == "--crack3") {
        let num = |k: usize, default: f32| args.get(i + k).and_then(|s| s.parse().ok()).unwrap_or(default);
        return crack3(num(1, 15.0), num(2, 2.0));
    }
    if let Some(i) = args.iter().position(|a| a == "--flow3") {
        let num = |k: usize, d: f32| args.get(i + k).and_then(|v| v.parse().ok()).unwrap_or(d);
        return flow3(num(1, 1.0), num(2, 12.0));
    }
    if args.iter().any(|a| a == "--bench3-flow") {
        return bench3_flow();
    }
    if args.iter().any(|a| a == "--bench3") {
        return bench3();
    }
    if args.iter().any(|a| a == "--bench") {
        return bench();
    }
    if let Some(i) = args.iter().position(|a| a == "--profile") {
        let num = |k: usize, default: f32| args.get(i + k).and_then(|s| s.parse().ok()).unwrap_or(default);
        return profile(num(1, 12.0), num(2, 6.0));
    }
    if let Some(i) = args.iter().position(|a| a == "--diag") {
        return diag(args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(10.0));
    }
    if let Some(i) = args.iter().position(|a| a == "--pst") {
        let num = |k: usize, default: f32| args.get(i + k).and_then(|s| s.parse().ok()).unwrap_or(default);
        return pst(num(1, 6.0), num(2, 38.0));
    }
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
        event_loop.owned_display_handle(),
    )));
    let dim = if args.iter().any(|a| a == "--2d") { Dim::Two } else { Dim::Three };
    let mut app = App { instance, dim, state: None };
    event_loop.run_app(&mut app).expect("run app");
}
