//! 3D rendering: orthographic orbit camera, terrain, soil walls and snow particles.

use sim_model::three::Terrain3;

use crate::shader;
use crate::solver3::{GpuTerrain3, Solver3};

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Terrain mesh cell size (m).
const TERRAIN_STEP: f32 = 0.5;

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-12);
    scale(a, 1.0 / l)
}

/// Orthographic orbit camera looking at `target`.
#[derive(Debug, Clone, Copy)]
pub struct Camera3 {
    /// Rotation around the vertical axis (radians).
    pub yaw: f32,
    /// Elevation above the horizon (radians).
    pub pitch: f32,
    /// Half of the visible height (m).
    pub half_height: f32,
    pub target: [f32; 3],
    /// Bounding radius of the scene, for the depth range (m).
    pub radius: f32,
}

impl Camera3 {
    /// Isometric-style view of the whole domain.
    pub fn fit(domain: [f32; 3]) -> Self {
        let radius = 0.5 * (domain[0] * domain[0] + domain[1] * domain[1] + domain[2] * domain[2]).sqrt();
        // From the runout side, looking up at the slope face.
        Self {
            yaw: 2.35,
            pitch: 0.5,
            half_height: 0.95 * radius,
            target: [0.5 * domain[0], 0.4 * domain[1], 0.5 * domain[2]],
            radius,
        }
    }

    /// Unit vector from the target towards the eye.
    pub fn eye_dir(&self) -> [f32; 3] {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        [-cp * cy, sp, cp * sy]
    }

    /// (right, up, eye) unit basis.
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let eye = self.eye_dir();
        let right = normalize(cross([0.0, 1.0, 0.0], eye));
        let up = cross(eye, right);
        (right, up, eye)
    }

    pub fn orbit(&mut self, d_yaw: f32, d_pitch: f32) {
        self.yaw += d_yaw;
        self.pitch = (self.pitch + d_pitch).clamp(0.05, 1.5);
    }

    pub fn zoom(&mut self, factor: f32) {
        self.half_height = (self.half_height * factor).clamp(1.0, 4.0 * self.radius);
    }

    /// Ray (origin, direction) through a pixel (origin top-left).
    pub fn ray(&self, px: [f32; 2], width: u32, height: u32) -> ([f32; 3], [f32; 3]) {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let nx = 2.0 * px[0] / width.max(1) as f32 - 1.0;
        let ny = 1.0 - 2.0 * px[1] / height.max(1) as f32;
        let (right, up, eye) = self.basis();
        let on_plane =
            add(self.target, add(scale(right, nx * self.half_height * aspect), scale(up, ny * self.half_height)));
        (add(on_plane, scale(eye, 2.0 * self.radius)), scale(eye, -1.0))
    }

    /// Intersect a pixel's ray with the (undeformed) snow surface: the level set
    /// `terrain_sdf = snow_thickness`, inside the domain footprint.
    pub fn pick(
        &self,
        px: [f32; 2],
        size: [u32; 2],
        terrain: &Terrain3,
        snow: f32,
        domain: [f32; 3],
    ) -> Option<[f32; 3]> {
        let (o, d) = self.ray(px, size[0], size[1]);
        let inside = |p: [f32; 3]| p[0] >= 0.0 && p[0] <= domain[0] && p[2] >= 0.0 && p[2] <= domain[2];
        let mut t = 0.0;
        let max_t = 4.0 * self.radius;
        while t < max_t {
            let p = add(o, scale(d, t));
            let f = terrain.sdf(p) - snow;
            if inside(p) && f < 0.01 {
                return Some(p);
            }
            if p[1] < -1.0 {
                return None;
            }
            // Sphere-trace (sdf is approximate, so step conservatively), but keep moving
            // while outside the footprint where the surface doesn't count.
            t += if inside(p) { (0.6 * f).max(0.01) } else { 0.25 };
        }
        None
    }
}

/// Must match `View3` in render3d.wgsl (192 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniforms3 {
    target: [f32; 3],
    point_size: f32,
    right_s: [f32; 3],
    color_mode: u32,
    up_s: [f32; 3],
    terrain_step: f32,
    depth_s: [f32; 3],
    _pad0: f32,
    right: [f32; 3],
    _pad1: f32,
    up: [f32; 3],
    _pad2: f32,
    eye: [f32; 3],
    _pad3: f32,
    light: [f32; 3],
    _pad4: f32,
    terrain: GpuTerrain3,
    domain: [f32; 3],
    _pad5: f32,
}

const _: () = assert!(size_of::<ViewUniforms3>() == 192);

pub struct Renderer3 {
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    sky: wgpu::RenderPipeline,
    terrain: wgpu::RenderPipeline,
    walls: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
    depth: Option<(wgpu::TextureView, [u32; 2])>,
    pub color_mode: crate::ColorMode,
}

fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

impl Renderer3 {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, solver: &Solver3) -> Self {
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view3 uniforms"),
            size: size_of::<ViewUniforms3>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render3"),
            entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, ro), entry(2, ro)],
        });
        let bind_group = Self::make_bind_group(device, &layout, &uniforms, solver);
        let module = shader::module3(device, "render3d.wgsl", include_str!("../shaders/render3d.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render3"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |label: &str, vs: &str, fs: &str, depth_write: bool, compare: wgpu::CompareFunction| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(compare),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction::{Always, Less};
        Self {
            sky: pipeline("sky3", "sky_vs", "sky_fs", false, Always),
            terrain: pipeline("terrain3", "terrain_vs", "color_fs", true, Less),
            walls: pipeline("walls3", "wall_vs", "wall_fs", true, Less),
            particles: pipeline("particles3", "pt_vs", "pt_fs", true, Less),
            uniforms,
            bind_group,
            depth: None,
            color_mode: crate::ColorMode::default(),
        }
    }

    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        solver: &Solver3,
    ) -> wgpu::BindGroup {
        crate::solver::bind(device, layout, &[uniforms, &solver.particles, &solver.materials])
    }

    fn depth_view(&mut self, device: &wgpu::Device, size: [u32; 2]) -> wgpu::TextureView {
        if self.depth.as_ref().is_none_or(|(_, s)| *s != size) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("depth3"),
                size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.depth = Some((tex.create_view(&Default::default()), size));
        }
        self.depth.as_ref().unwrap().0.clone()
    }

    pub fn prepare(&self, queue: &wgpu::Queue, size: [u32; 2], cam: &Camera3, solver: &Solver3) {
        let scene = &solver.scene;
        let aspect = size[0].max(1) as f32 / size[1].max(1) as f32;
        let (right, up, eye) = cam.basis();
        let u = ViewUniforms3 {
            target: cam.target,
            point_size: 1.6 * scene.config.dx / scene.config.ppc_axis as f32,
            right_s: scale(right, 1.0 / (cam.half_height * aspect)),
            color_mode: self.color_mode as u32,
            up_s: scale(up, 1.0 / cam.half_height),
            terrain_step: TERRAIN_STEP,
            depth_s: scale(eye, 1.0 / (4.0 * cam.radius)),
            _pad0: 0.0,
            right,
            _pad1: 0.0,
            up,
            _pad2: 0.0,
            eye,
            _pad3: 0.0,
            light: normalize([-0.4, 0.8, 0.45]),
            _pad4: 0.0,
            terrain: scene.terrain.into(),
            domain: scene.config.domain,
            _pad5: 0.0,
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&u));
    }

    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: [u32; 2],
        solver: &Solver3,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let depth = self.depth_view(device, size);
        let domain = solver.scene.config.domain;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene3"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes,
            occlusion_query_set: None,
            ..Default::default()
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.sky);
        pass.draw(0..3, 0..1);
        let nx = (domain[0] / TERRAIN_STEP).ceil() as u32;
        let nz = (domain[2] / TERRAIN_STEP).ceil() as u32;
        pass.set_pipeline(&self.terrain);
        pass.draw(0..nx * nz * 6, 0..1);
        let segs = (domain[0].max(domain[2]) / TERRAIN_STEP).ceil() as u32;
        pass.set_pipeline(&self.walls);
        pass.draw(0..4 * segs * 6, 0..1);
        if solver.num_particles > 0 {
            pass.set_pipeline(&self.particles);
            pass.draw(0..6, 0..solver.num_particles);
        }
    }
}
