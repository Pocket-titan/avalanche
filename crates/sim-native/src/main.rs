//! Native desktop runner: same `sim-core` as the web build, in a winit window.
//! Useful for a fast dev loop and GPU debuggers/profilers.
//!
//! Keys: Space = pause, R = reset, C = toggle colour mode, Esc = quit.
//! `--bench` runs a headless solver benchmark instead.
//! `--pst [weak_p0_kPa] [slope_deg]` runs a headless propagation-saw-test sweep.

use std::sync::Arc;
use std::time::Instant;

use sim_core::{ColorMode, CutSegment, GpuContext, Scene, SceneConfig, Simulator, Solver};
use sim_model::material_id;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

struct App {
    instance: wgpu::Instance,
    state: Option<State>,
}

struct State {
    window: Arc<Window>,
    sim: Simulator,
    last: Instant,
    title_timer: Instant,
    frames_since_title: u32,
    color_mode: ColorMode,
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
        let sim = pollster::block_on(Simulator::new(&self.instance, surface, size.width, size.height))
            .unwrap_or_else(|e| panic!("GPU init failed: {e}"));
        let now = Instant::now();
        self.state = Some(State {
            window,
            sim,
            last: now,
            title_timer: now,
            frames_since_title: 0,
            color_mode: ColorMode::Layers,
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
                    s.color_mode = if s.color_mode == ColorMode::Layers { ColorMode::Speed } else { ColorMode::Layers };
                    s.sim.set_color_mode(s.color_mode);
                }
                _ => {}
            },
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
    config.layers[material_id::WEAK as usize].material.p0 = weak_p0_kpa * 1e3;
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
        let seg = CutSegment::new(on_weak(x_start), on_weak(x_start + len * cos), radius, CutSegment::WEAK_ONLY);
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
    config.layers[material_id::WEAK as usize].material.p0 = weak_p0_kpa * 1e3;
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
    config.layers[material_id::WEAK as usize].material.p0 = weak_p0_kpa * 1e3;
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
    let seg = CutSegment::new(on_weak(x0), on_weak(x0 + 4.0 * cos), 0.2, CutSegment::WEAK_ONLY);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record_cut(&ctx.queue, &mut enc, &[seg]);
    ctx.queue.submit(Some(enc.finish()));
    println!("cut at x = {x0:.1}..{:.1} m, weak p0 = {weak_p0_kpa} kPa", x0 + 4.0 * cos);
    let initial = solver.read_particles(&ctx.device, &ctx.queue);
    let initial_n: Vec<usize> = (0..13)
        .map(|b| initial.iter().filter(|p| p.material == material_id::SLAB && (p.x[0] / 5.0) as usize == b).count())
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

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn"))
        .init();
    let args: Vec<String> = std::env::args().collect();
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
    let mut app = App { instance, state: None };
    event_loop.run_app(&mut app).expect("run app");
}
