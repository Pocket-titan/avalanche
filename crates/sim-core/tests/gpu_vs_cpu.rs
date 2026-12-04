//! The GPU solver must match the f64 CPU reference solver.
//! Skips (passes with a note) when no GPU adapter is available, e.g. in CI.

use sim_core::{CutSegment, GpuContext, Scene, SceneConfig, Solver};
use sim_model::material_id;
use sim_ref::{RefSolver, StepControls};

/// Layer indices of the Classic scenario (base, weak layer, slab) used by these tools.
const CLASSIC_WEAK: u32 = 1;
const CLASSIC_SLAB: u32 = 2;
/// Saw mask selecting the Classic weak layer.
const WEAK_MASK: u32 = 1 << CLASSIC_WEAK;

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

/// Run `steps` substeps on both solvers following the settling schedule from `t0`.
fn run_both(ctx: &GpuContext, gpu: &mut Solver, cpu: &mut RefSolver, t0: &mut f32, steps: u32, chunk: u32) {
    let cfg = gpu.scene.config;
    let dt = gpu.scene.dt;
    let mut done = 0;
    while done < steps {
        // One set of controls per submission (uniform writes apply at submit).
        let n = chunk.min(steps - done);
        let c = cfg.controls_at(*t0);
        gpu.set_controls(&ctx.queue, c);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        gpu.record(&mut enc, n, None);
        ctx.queue.submit(Some(enc.finish()));
        for _ in 0..n {
            cpu.step_with(StepControls::from_controls(c, dt as f64));
        }
        *t0 += n as f32 * dt;
        done += n;
    }
}

/// (max |dx|, max |dv|, fraction of particles whose plastic state differs noticeably).
/// Damage saturates at 1 and the granular switch is a threshold, so a per-particle
/// maximum is too strict: f32 vs f64 rounding can flip a particle right at the edge.
/// α is only compared on intact particles: in granular debris it merely records volume
/// change and does not feed back into the dynamics.
fn compare(gpu: &[sim_core::GpuParticle], cpu: &RefSolver) -> (f64, f64, f64) {
    assert_eq!(gpu.len(), cpu.particles.len());
    let (mut max_dx, mut max_dv, mut state_diff) = (0.0f64, 0.0f64, 0usize);
    for (g, c) in gpu.iter().zip(&cpu.particles) {
        assert_eq!(g.material, c.material);
        if g.material == material_id::DEAD {
            continue;
        }
        max_dx = max_dx.max(((g.x[0] as f64 - c.x[0]).powi(2) + (g.x[1] as f64 - c.x[1]).powi(2)).sqrt());
        max_dv = max_dv.max(((g.v[0] as f64 - c.v[0]).powi(2) + (g.v[1] as f64 - c.v[1]).powi(2)).sqrt());
        let intact = g.damage < 1.0 && c.damage < 1.0;
        if (intact && (g.alpha as f64 - c.alpha).abs() > 1e-3) || (g.damage as f64 - c.damage).abs() > 0.05 {
            state_diff += 1;
        }
    }
    (max_dx, max_dv, state_diff as f64 / gpu.len() as f64)
}

#[test]
fn gpu_matches_cpu_reference() {
    let Some(ctx) = gpu() else { return };
    // Coarse grid keeps the CPU side fast. A weak weak layer makes failure widespread,
    // so the plastic + damage + granular paths are all exercised.
    let mut config = SceneConfig { dx: 0.25, ..Default::default() };
    config.layers.set_weak_strength(6.0e3);
    let scene = Scene::build(config);
    let mut gpu = Solver::new(&ctx.device, scene.clone());
    let mut cpu = RefSolver::new(&scene);
    let mut t = 0.0;

    // 1. Settling (elastic, damped, gravity ramp).
    let settle_steps = (scene.config.settle_time / scene.dt).ceil() as u32;
    run_both(&ctx, &mut gpu, &mut cpu, &mut t, settle_steps, 64);
    let gp = gpu.read_particles(&ctx.device, &ctx.queue);
    let (dx, dv, _) = compare(&gp, &cpu);
    eprintln!("after settling ({settle_steps} steps): max |dx| = {dx:.2e} m, max |dv| = {dv:.2e} m/s");
    assert!(dx < 1e-3 && dv < 1e-2);

    // 2. Saw the weak layer over 4 m mid-slope, then run with plasticity.
    let x0 = 20.0;
    let a = [x0, scene.terrain.height(x0) + 0.35];
    let x1 = x0 + 4.0 * (1.0 / (1.0 + scene.terrain.slope_tan.powi(2))).sqrt();
    let b = [x1, scene.terrain.height(x1) + 0.35];
    let seg = CutSegment::new(a, b, 0.3, WEAK_MASK);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    gpu.record_cut(&ctx.queue, &mut enc, &[seg]);
    ctx.queue.submit(Some(enc.finish()));
    cpu.cut(a, b, 0.3, WEAK_MASK);

    let plastic_steps = 300;
    run_both(&ctx, &mut gpu, &mut cpu, &mut t, plastic_steps, 64);
    let particles = gpu.read_particles(&ctx.device, &ctx.queue);
    let dead = particles.iter().filter(|p| p.material == material_id::DEAD).count();
    let yielded =
        cpu.particles.iter().zip(&scene.particles).filter(|(c, p0)| (c.alpha - p0.alpha as f64).abs() > 1e-4).count();
    let (dx, dv, da) = compare(&particles, &cpu);
    eprintln!(
        "after cut ({dead} removed) + {plastic_steps} plastic steps ({yielded} particles yielded): \
         max |dx| = {dx:.2e} m, max |dv| = {dv:.2e} m/s, α/damage differ on {:.3}% of particles",
        100.0 * da
    );
    assert!(dead > 0, "cut removed nothing");
    let granular = cpu.particles.iter().filter(|p| p.damage >= 1.0).count();
    eprintln!("  {granular} particles fully damaged (granular)");
    assert!(yielded > 100 && granular > 10, "test should exercise plasticity and damage");
    assert!(dx < 2e-3, "position mismatch {dx}");
    assert!(dv < 5e-2, "velocity mismatch {dv}");
    assert!(da < 0.005, "plastic state differs on {:.2}% of particles", 100.0 * da);
}

#[test]
fn reset_restores_snapshot() {
    let Some(ctx) = gpu() else { return };
    let scene = Scene::build(SceneConfig { dx: 0.25, ..Default::default() });
    let mut solver = Solver::new(&ctx.device, scene.clone());
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record(&mut enc, 50, None);
    solver.reset(&mut enc);
    ctx.queue.submit(Some(enc.finish()));
    assert_eq!(solver.read_particles(&ctx.device, &ctx.queue), sim_core::initial_particles(&scene));
}

#[test]
fn stats_count_layers() {
    let Some(ctx) = gpu() else { return };
    let scene = Scene::build(SceneConfig { dx: 0.25, ..Default::default() });
    let mut solver = Solver::new(&ctx.device, scene.clone());
    let s = solver.read_stats_blocking(&ctx.device, &ctx.queue);
    let count = |m| scene.particles.iter().filter(|p| p.material == m).count() as u32;
    assert_eq!(s.slab_alive, count(CLASSIC_SLAB));
    assert_eq!(s.weak_alive, count(CLASSIC_WEAK));
    assert_eq!((s.slab_moving, s.removed, s.weak_failed), (0, 0, 0));
}
