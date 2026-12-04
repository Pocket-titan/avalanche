//! Native desktop runner: same `sim-core` as the web build, in a winit window.
//! Useful for a fast dev loop and GPU debuggers/profilers.
//!
//! Keys: Space = pause, R = reset, C = toggle colour mode, Esc = quit.
//! `--bench` runs a headless solver benchmark instead.

use std::sync::Arc;
use std::time::Instant;

use sim_core::{ColorMode, GpuContext, Scene, SceneConfig, Simulator, Solver};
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
        let surface = self
            .instance
            .create_surface(window.clone())
            .expect("create surface");
        let sim = pollster::block_on(Simulator::new(
            &self.instance,
            surface,
            size.width,
            size.height,
        ))
        .unwrap_or_else(|e| panic!("GPU init failed: {e}"));
        let now = Instant::now();
        self.state = Some(State {
            window,
            sim,
            last: now,
            title_timer: now,
            frames_since_title: 0,
            color_mode: ColorMode::Snow,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested
            | WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Named(NamedKey::Escape),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Named(NamedKey::Space),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                let p = s.sim.paused();
                s.sim.set_paused(!p);
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Character(c),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match c.as_str() {
                "r" => s.sim.reset(),
                "c" => {
                    s.color_mode = if s.color_mode == ColorMode::Snow {
                        ColorMode::Speed
                    } else {
                        ColorMode::Snow
                    };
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
        let scene = Scene::build(SceneConfig {
            dx,
            ..Default::default()
        });
        let (dt, grid) = (scene.dt, scene.grid);
        let solver = Solver::new(&ctx.device, scene);
        let run = |n: u32| {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            solver.record(&mut enc, n, None);
            ctx.queue.submit(Some(enc.finish()));
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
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

fn main() {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn"),
    )
    .init();
    if std::env::args().any(|a| a == "--bench") {
        return bench();
    }
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
        Box::new(event_loop.owned_display_handle()),
    ));
    let mut app = App {
        instance,
        state: None,
    };
    event_loop.run_app(&mut app).expect("run app");
}
