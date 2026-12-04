//! Native desktop runner: same `sim-core` as the web build, in a winit window.
//! Useful for a fast dev loop, GPU debuggers/profilers, and (later) headless benchmarks.

use std::sync::Arc;
use std::time::Instant;

use sim_core::Simulator;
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
        self.state = Some(State { window, sim, last: now, title_timer: now, frames_since_title: 0 });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested
            | WindowEvent::KeyboardInput {
                event: KeyEvent { logical_key: Key::Named(NamedKey::Escape), state: ElementState::Pressed, .. },
                ..
            } => event_loop.exit(),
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
                    let gpu = s.sim.stats().gpu_ms.map_or("n/a".into(), |ms| format!("{ms:.2} ms"));
                    s.window.set_title(&format!("Avalanche Simulator — {fps:.0} fps, GPU {gpu}"));
                    s.title_timer = now;
                    s.frames_since_title = 0;
                }
                s.window.request_redraw();
            }
            _ => {}
        }
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn"))
        .init();
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
        event_loop.owned_display_handle(),
    )));
    let mut app = App { instance, state: None };
    event_loop.run_app(&mut app).expect("run app");
}
