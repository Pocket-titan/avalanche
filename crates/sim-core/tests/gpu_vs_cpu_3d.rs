//! The 3D GPU solver must match the f64 3D CPU reference.
//! Skips (passes with a note) when no GPU adapter is available.

use sim_core::{CutSegment3, GpuContext, Solver3};
use sim_model::material_id;
use sim_model::three::{Scene3, Scene3Config};
use sim_ref::StepControls;
use sim_ref::three::RefSolver3;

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

fn small_scene(weak_p0: f32) -> Scene3 {
    let mut config = Scene3Config {
        domain: [10.0, 10.0, 3.0],
        settle_time: 0.3, // short, to keep the CPU reference fast
        ..Default::default()
    };
    config.layers.set_weak_strength(weak_p0);
    Scene3::build(config)
}

fn run_both(ctx: &GpuContext, gpu: &mut Solver3, cpu: &mut RefSolver3, t: &mut f32, steps: u32) {
    let (cfg, dt) = (gpu.scene.config.clone(), gpu.scene.dt);
    let mut done = 0;
    while done < steps {
        let n = 32.min(steps - done);
        let c = cfg.controls_at(*t);
        gpu.set_controls(&ctx.queue, c);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        gpu.record(&mut enc, n, None);
        ctx.queue.submit(Some(enc.finish()));
        for _ in 0..n {
            cpu.step_with(StepControls::from_controls(c, dt as f64));
        }
        *t += n as f32 * dt;
        done += n;
    }
}

/// (max |dx|, max |dv|, fraction of particles whose plastic state differs).
fn compare(gpu: &[sim_core::GpuParticle3], cpu: &RefSolver3) -> (f64, f64, f64) {
    assert_eq!(gpu.len(), cpu.particles.len());
    let (mut dx, mut dv, mut diff) = (0.0f64, 0.0f64, 0usize);
    for (g, c) in gpu.iter().zip(&cpu.particles) {
        assert_eq!(g.material, c.material);
        if g.material == material_id::DEAD {
            continue;
        }
        let ex: f64 = (0..3).map(|a| (g.x[a] as f64 - c.x[a]).powi(2)).sum::<f64>().sqrt();
        let ev: f64 = (0..3).map(|a| (g.v[a] as f64 - c.v[a]).powi(2)).sum::<f64>().sqrt();
        dx = dx.max(ex);
        dv = dv.max(ev);
        let intact = g.damage < 1.0 && c.damage < 1.0;
        if (intact && (g.alpha as f64 - c.alpha).abs() > 1e-3) || (g.damage as f64 - c.damage).abs() > 0.05 {
            diff += 1;
        }
    }
    (dx, dv, diff as f64 / gpu.len() as f64)
}

#[test]
fn gpu3_matches_cpu3_reference() {
    let Some(ctx) = gpu() else { return };
    let scene = small_scene(6.0e3);
    let mut gpu = Solver3::new(&ctx.device, scene.clone());
    let mut cpu = RefSolver3::new(&scene);
    let mut t = 0.0;
    eprintln!("{} particles, grid {:?}", scene.particles.len(), scene.grid);

    let settle = (scene.config.settle_time / scene.dt).ceil() as u32;
    run_both(&ctx, &mut gpu, &mut cpu, &mut t, settle);
    let (dx, dv, _) = compare(&gpu.read_particles(&ctx.device, &ctx.queue), &cpu);
    eprintln!("after settling ({settle} steps): max |dx| = {dx:.2e} m, max |dv| = {dv:.2e} m/s");
    assert!(dx < 1e-3 && dv < 1e-2);

    // Saw through the weak layer across the slope.
    let tr = scene.terrain.clone();
    let x0 = 3.0;
    let ground = |x: f32, z: f32| [x, tr.height(x, z), z];
    let seg = CutSegment3::new(ground(x0, 0.0), ground(x0, 3.0), 0.6, f32::INFINITY, WEAK_MASK);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    gpu.record_cut(&ctx.queue, &mut enc, &[seg]);
    ctx.queue.submit(Some(enc.finish()));
    cpu_cut(&mut cpu, &scene, &seg);

    run_both(&ctx, &mut gpu, &mut cpu, &mut t, 200);
    let parts = gpu.read_particles(&ctx.device, &ctx.queue);
    let snowpack = &parts[..scene.spawn_start() as usize];
    let dead = snowpack.iter().filter(|p| p.material == material_id::DEAD).count();
    let yielded =
        cpu.particles.iter().zip(&scene.particles).filter(|(c, p)| (c.alpha - p.alpha as f64).abs() > 1e-4).count();
    let (dx, dv, diff) = compare(&parts, &cpu);
    eprintln!(
        "after cut ({dead} removed) + 200 plastic steps ({yielded} yielded): max |dx| = {dx:.2e} m, \
         max |dv| = {dv:.2e} m/s, plastic state differs on {:.3}%",
        100.0 * diff
    );
    assert!(dead > 0 && yielded > 0);
    assert!(dx < 2e-3 && dv < 5e-2 && diff < 0.005);
}

/// CPU mirror of cut3d.wgsl.
fn cpu_cut(cpu: &mut RefSolver3, scene: &Scene3, seg: &CutSegment3) {
    let t = &scene.terrain;
    let total = scene.config.total_thickness();
    for p in &mut cpu.particles {
        if p.material == material_id::DEAD || seg.material_mask & (1 << p.material) == 0 {
            continue;
        }
        let x = p.x.map(|c| c as f32);
        let d = t.sdf(x);
        let n = t.normal(x[0], x[2]);
        let g = [x[0] - d * n[0], x[1] - d * n[1], x[2] - d * n[2]];
        let ab = [seg.b[0] - seg.a[0], seg.b[1] - seg.a[1], seg.b[2] - seg.a[2]];
        let ap = [g[0] - seg.a[0], g[1] - seg.a[1], g[2] - seg.a[2]];
        let len2 = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).max(1e-12);
        let s = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len2).clamp(0.0, 1.0);
        let dist = (0..3).map(|a| (ap[a] - s * ab[a]).powi(2)).sum::<f32>().sqrt();
        if total - d <= seg.depth && dist <= seg.radius {
            p.material = material_id::DEAD;
        }
    }
}

#[test]
fn stats3_count_layers() {
    let Some(ctx) = gpu() else { return };
    let scene = small_scene(12.0e3);
    let mut solver = Solver3::new(&ctx.device, scene.clone());
    let s = solver.read_stats_blocking(&ctx.device, &ctx.queue);
    let count = |m| scene.particles.iter().filter(|p| p.material == m).count() as u32;
    assert_eq!((s.slab_alive, s.weak_alive), (count(CLASSIC_SLAB), count(CLASSIC_WEAK)));
}

#[test]
fn explosive_makes_a_crater_and_kicks_snow() {
    let Some(ctx) = gpu() else { return };
    let scene = small_scene(12.0e3);
    let solver = Solver3::new(&ctx.device, scene.clone());
    let t = scene.terrain.clone();
    let total = scene.config.total_thickness();
    let (x, z) = (4.0, 1.5);
    let n = t.normal(x, z);
    let surface = [x + n[0] * total, t.height(x, z) + n[1] * total, z + n[2] * total];
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record_impulse(&ctx.queue, &mut enc, sim_core::Impulse::explosive(surface, 1.0, 3.5, 12.0));
    ctx.queue.submit(Some(enc.finish()));
    let parts = solver.read_particles(&ctx.device, &ctx.queue);
    let snowpack = &parts[..scene.spawn_start() as usize];
    let dead = snowpack.iter().filter(|p| p.material == sim_model::material_id::DEAD).count();
    let kicked = parts.iter().filter(|p| p.v.iter().map(|c| c * c).sum::<f32>().sqrt() > 1.0).count();
    eprintln!("explosive: {dead} removed, {kicked} kicked > 1 m/s");
    assert!(dead > 100 && kicked > 100);
}

#[test]
fn gpu3_matches_cpu3_on_heightmap_terrain() {
    use sim_model::three::ElevationPatch;
    use std::sync::Arc;
    let Some(ctx) = gpu() else { return };
    // A 200 m × 60 m patch: 38° slope with a lateral spur and a runout, sampled every 5 m.
    let (nx, nz, spacing) = (41u32, 13u32, 5.0f32);
    let heights = (0..nz)
        .flat_map(|k| (0..nx).map(move |i| (i as f32 * spacing, k as f32 * spacing)))
        .map(|(x, z)| {
            let slope = 0.78 * (120.0 - x).max(0.0);
            slope + 6.0 * (-(z - 30.0).powi(2) / 200.0).exp() * (x / 200.0)
        })
        .collect();
    let patch = ElevationPatch { nx, nz, spacing, heights };
    let mut config = Scene3Config { domain: [10.0, 10.0, 3.0], settle_time: 0.3, ..Default::default() };
    let (hm, height) = patch.fit(config.domain[0], config.domain[2], 1.0, 4.0);
    config.domain[1] = height;
    config.heightmap = Some(Arc::new(hm));
    let scene = Scene3::build(config);
    assert!(scene.particles.len() > 1000, "{} particles", scene.particles.len());
    let mut gpu = Solver3::new(&ctx.device, scene.clone());
    let mut cpu = RefSolver3::new(&scene);
    let mut t = 0.0;
    let steps = (scene.config.settle_time / scene.dt).ceil() as u32 + 100;
    run_both(&ctx, &mut gpu, &mut cpu, &mut t, steps);
    let (dx, dv, _) = compare(&gpu.read_particles(&ctx.device, &ctx.queue), &cpu);
    eprintln!(
        "heightmap terrain, {} particles, {steps} steps: max |dx| = {dx:.2e} m, max |dv| = {dv:.2e} m/s",
        scene.particles.len()
    );
    assert!(dx < 2e-3 && dv < 5e-2);
}

#[test]
fn snowball_falls_lands_and_rolls_downhill() {
    let Some(ctx) = gpu() else { return };
    let scene = small_scene(12.0e3);
    let mut solver = Solver3::new(&ctx.device, scene.clone());
    let t = scene.terrain.clone();
    let total = scene.config.total_thickness();
    let (x, z, r) = (3.0, 1.5, 0.5);
    let top = t.height(x, z) + total;
    let center = [x, top + r + 0.5, z];
    let alive = |parts: &[sim_core::GpuParticle3]| parts.iter().filter(|p| p.material != material_id::DEAD).count();
    let before = alive(&solver.read_particles(&ctx.device, &ctx.queue));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    assert!(solver.record_snowball(&ctx.queue, &mut enc, center, r, [0.0; 3], [0.0; 3]));
    ctx.queue.submit(Some(enc.finish()));
    let spawned = solver.read_particles(&ctx.device, &ctx.queue);
    let start = scene.spawn_start() as usize;
    let ball_id = scene.snowball_material();
    let ball: Vec<_> = spawned[start..].iter().filter(|p| p.material == ball_id).collect();
    assert_eq!(alive(&spawned) - before, ball.len());
    assert!(ball.len() > 1000, "{} particles", ball.len());
    let mean = |ps: &[&sim_core::GpuParticle3], a: usize| ps.iter().map(|p| p.x[a]).sum::<f32>() / ps.len() as f32;
    let (x0, y0) = (mean(&ball, 0), mean(&ball, 1));

    // 1 s with full gravity and plasticity: it should drop onto the slope and roll downhill (+x).
    solver.set_controls(&ctx.queue, sim_model::Controls { gravity_scale: 1.0, damping_rate: 0.0, plastic: true });
    let steps = (1.0 / scene.dt) as u32;
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    solver.record(&mut enc, steps, None);
    ctx.queue.submit(Some(enc.finish()));
    let after = solver.read_particles(&ctx.device, &ctx.queue);
    let ball: Vec<_> = after[start..].iter().filter(|p| p.material == ball_id).collect();
    let (x1, y1) = (mean(&ball, 0), mean(&ball, 1));
    let finite = after.iter().all(|p| p.x.iter().chain(&p.v).all(|c| c.is_finite()));
    eprintln!("snowball: {} particles, x {x0:.2} -> {x1:.2}, y {y0:.2} -> {y1:.2} m (snow top {top:.2} m)", ball.len());
    assert!(finite);
    assert!(x1 > x0 + 0.3, "ball should roll downhill");
    assert!(y1 < y0 - 0.3, "ball should descend");
    assert!(y1 > t.height(x1, z) + total - 0.6, "ball should ride on the snow, not sink through it");
}
