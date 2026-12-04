//! The GPU solver must match the f64 CPU reference solver.
//! Skips (passes with a note) when no GPU adapter is available, e.g. in CI.

use sim_core::{GpuContext, Scene, SceneConfig, Solver};
use sim_ref::RefSolver;

fn gpu() -> Option<GpuContext> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    match pollster::block_on(GpuContext::new(&instance, None)) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn run_gpu(ctx: &GpuContext, solver: &Solver, steps: u32) {
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    solver.record(&mut encoder, steps, None);
    ctx.queue.submit(Some(encoder.finish()));
}

#[test]
fn gpu_matches_cpu_reference() {
    let Some(ctx) = gpu() else { return };
    // Coarse grid keeps the CPU side fast; enough steps for the slab to start moving.
    let scene = Scene::build(SceneConfig {
        dx: 0.25,
        ..Default::default()
    });
    let steps = 300;

    let solver = Solver::new(&ctx.device, scene.clone());
    run_gpu(&ctx, &solver, steps);
    let gpu = solver.read_particles(&ctx.device, &ctx.queue);

    let mut cpu = RefSolver::new(&scene);
    for _ in 0..steps {
        cpu.step();
    }

    assert_eq!(gpu.len(), cpu.particles.len());
    let (mut max_dx, mut max_dv, mut mean_speed) = (0.0f64, 0.0f64, 0.0f64);
    for (g, c) in gpu.iter().zip(&cpu.particles) {
        let ex = ((g.x[0] as f64 - c.x[0]).powi(2) + (g.x[1] as f64 - c.x[1]).powi(2)).sqrt();
        let ev = ((g.v[0] as f64 - c.v[0]).powi(2) + (g.v[1] as f64 - c.v[1]).powi(2)).sqrt();
        max_dx = max_dx.max(ex);
        max_dv = max_dv.max(ev);
        mean_speed += (c.v[0].powi(2) + c.v[1].powi(2)).sqrt();
    }
    mean_speed /= gpu.len() as f64;
    eprintln!(
        "{} particles, {steps} steps ({:.3} s): max |dx| = {max_dx:.2e} m, max |dv| = {max_dv:.2e} m/s, mean speed {mean_speed:.3} m/s",
        gpu.len(),
        steps as f32 * scene.dt
    );
    assert!(mean_speed > 0.1, "slab should be moving");
    assert!(max_dx < 1e-3, "position mismatch {max_dx}");
    assert!(max_dv < 1e-2, "velocity mismatch {max_dv}");
}

#[test]
fn reset_restores_initial_state() {
    let Some(ctx) = gpu() else { return };
    let scene = Scene::build(SceneConfig {
        dx: 0.25,
        ..Default::default()
    });
    let solver = Solver::new(&ctx.device, scene.clone());
    run_gpu(&ctx, &solver, 50);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    solver.reset(&mut encoder);
    ctx.queue.submit(Some(encoder.finish()));
    let after = solver.read_particles(&ctx.device, &ctx.queue);
    assert_eq!(after, sim_core::initial_particles(&scene));
}
