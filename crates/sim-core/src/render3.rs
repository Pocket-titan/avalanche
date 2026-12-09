//! 3D rendering: orthographic orbit camera, terrain, soil walls and snow particles.

use sim_model::three::Terrain3;

use crate::shader;
use crate::solver3::{GpuTerrain3, Solver3};

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Terrain mesh cell size (m).
const TERRAIN_STEP: f32 = 0.5;

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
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

    /// Rotate by whole quarter turns, snapped to the nearest isometric angle.
    pub fn rotate_quarter(&mut self, turns: i32) {
        let q = std::f32::consts::FRAC_PI_2;
        let offset = Self::fit([1.0; 3]).yaw.rem_euclid(q);
        let snapped = ((self.yaw - offset) / q).round() * q + offset;
        self.yaw = snapped + turns as f32 * q;
    }

    /// Visible half-height (m) on a screen of the given aspect: `half_height` on landscape
    /// screens; taller on portrait ones so the visible half-width stays at least `half_height`
    /// (the whole box fits on a phone held upright).
    pub fn view_half_height(&self, aspect: f32) -> f32 {
        self.half_height * (1.0 / aspect.max(1e-3)).max(1.0)
    }

    pub fn zoom(&mut self, factor: f32) {
        self.half_height = (self.half_height * factor).clamp(1.0, 4.0 * self.radius);
    }

    /// Project a world point to pixel coordinates (origin top-left).
    pub fn project(&self, p: [f32; 3], width: u32, height: u32) -> [f32; 2] {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let (right, up, _) = self.basis();
        let d = sub(p, self.target);
        let hh = self.view_half_height(aspect);
        let nx = (d[0] * right[0] + d[1] * right[1] + d[2] * right[2]) / (hh * aspect);
        let ny = (d[0] * up[0] + d[1] * up[1] + d[2] * up[2]) / hh;
        [(nx * 0.5 + 0.5) * width as f32, (0.5 - ny * 0.5) * height as f32]
    }

    /// Ray (origin, direction) through a pixel (origin top-left).
    pub fn ray(&self, px: [f32; 2], width: u32, height: u32) -> ([f32; 3], [f32; 3]) {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let nx = 2.0 * px[0] / width.max(1) as f32 - 1.0;
        let ny = 1.0 - 2.0 * px[1] / height.max(1) as f32;
        let (right, up, eye) = self.basis();
        let hh = self.view_half_height(aspect);
        let on_plane = add(self.target, add(scale(right, nx * hh * aspect), scale(up, ny * hh)));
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

/// Must match `View3` in render3d.wgsl (256 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniforms3 {
    look_at: [f32; 3],
    point_size: f32,
    right_s: [f32; 3],
    color_mode: u32,
    up_s: [f32; 3],
    terrain_step: f32,
    depth_s: [f32; 3],
    snow_scale: f32,
    right: [f32; 3],
    half_w: f32,
    up: [f32; 3],
    half_h: f32,
    eye: [f32; 3],
    radius: f32,
    light: [f32; 3],
    px_per_m: f32,
    light_right_s: [f32; 3],
    blur_world: f32,
    light_up_s: [f32; 3],
    depth_sigma: f32,
    light_depth_s: [f32; 3],
    _pad0: f32,
    light_center: [f32; 3],
    res_x: f32,
    terrain: GpuTerrain3,
    domain: [f32; 3],
    res_y: f32,
    /// Sunlight colour × intensity (linear RGB).
    sun: [f32; 3],
    /// Weight of the new frame in the temporal blend (1 = ignore history).
    taa_alpha: f32,
    /// Last frame's (unjittered) camera, for reprojecting the history.
    prev_look_at: [f32; 3],
    frame: u32,
    prev_right_s: [f32; 3],
    /// Sub-pixel camera offset this frame (NDC).
    jitter_x: f32,
    prev_up_s: [f32; 3],
    jitter_y: f32,
}

const _: () = assert!(size_of::<ViewUniforms3>() == 320);

/// Weight of each new frame in the temporal anti-aliasing blend: ~20 frames to converge.
const TAA_ALPHA: f32 = 0.1;

/// Halton(2, 3) sub-pixel offsets in (−0.5, 0.5) pixels, 8 per cycle.
fn halton_jitter(i: u32) -> [f32; 2] {
    let h = |mut i: u32, b: u32| {
        let (mut f, mut r) = (1.0f32, 0.0f32);
        while i > 0 {
            f /= b as f32;
            r += f * (i % b) as f32;
            i /= b;
        }
        r
    };
    let k = i % 8 + 1;
    [h(k, 2) - 0.5, h(k, 3) - 0.5]
}

const SHADOW_SIZE: u32 = 2048;
/// Words before the lists in the visible-particle buffer: two DrawIndirectArgs.
const VISIBLE_HEADER: u32 = 8;
/// Pixel count the snow-surface textures aim for. On a large canvas half resolution looks the same
/// as full at a quarter of the cost (the smoothed surface has no fine detail), but on a small one
/// (phones) half resolution leaves too few pixels per particle and the snow turns into a soft blob.
const SNOW_PIXELS: f32 = 600_000.0;

/// Size of the snow-surface textures: between half and full canvas resolution.
fn snow_size(size: [u32; 2]) -> [u32; 2] {
    let pixels = (size[0].max(1) * size[1].max(1)) as f32;
    let scale = (SNOW_PIXELS / pixels).sqrt().clamp(0.5, 1.0);
    size.map(|s| ((s as f32 * scale).ceil() as u32).max(1))
}
const EYE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Clear value of the eye-depth targets: "no snow here" (matches NO_SNOW in the shader).
const NO_SNOW: f64 = -1.0e9;

/// Size-dependent render targets and the bind groups that read them.
struct Targets {
    size: [u32; 2],
    depth: wgpu::TextureView,
    /// Terrain depth at snow-texture resolution, for depth-testing particles there.
    depth_snow: wgpu::TextureView,
    eye_raw: wgpu::TextureView,
    albedo: wgpu::TextureView,
    eye_tmp: wgpu::TextureView,
    eye_smooth: wgpu::TextureView,
    /// A pass must not read a texture it renders to, so each screen pass gets its own group.
    group_blur_h: wgpu::BindGroup,
    group_blur_v: wgpu::BindGroup,
    group_composite: wgpu::BindGroup,
    /// This frame's image before temporal anti-aliasing (screen size, output format).
    color: wgpu::TextureView,
    /// Accumulated images, ping-ponged: TAA reads one and writes the other.
    history: [wgpu::TextureView; 2],
    /// TAA bind groups: [i] reads history[i] (and writes history[1 - i]).
    group_taa: [wgpu::BindGroup; 2],
    /// Spray volume (premultiplied) at snow-texture resolution, blended in by the TAA pass.
    spray: wgpu::TextureView,
}

/// Spray volume texture format: premultiplied linear colour + coverage.
const SPRAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub struct Renderer3 {
    uniforms: wgpu::Buffer,
    group0: wgpu::BindGroup,
    group_shadow: wgpu::BindGroup,
    screen_layout: wgpu::BindGroupLayout,
    shadow_view: wgpu::TextureView,
    shadow_terrain: wgpu::RenderPipeline,
    shadow_walls: wgpu::RenderPipeline,
    shadow_particles: wgpu::RenderPipeline,
    cull: wgpu::ComputePipeline,
    cull_group: wgpu::BindGroup,
    cull_group0: wgpu::BindGroup,
    visible: wgpu::Buffer,
    spray: wgpu::Buffer,
    spray_bounds: wgpu::Buffer,
    volume: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    terrain: wgpu::RenderPipeline,
    walls: wgpu::RenderPipeline,
    terrain_depth: wgpu::RenderPipeline,
    walls_depth: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
    blur_h: wgpu::RenderPipeline,
    blur_v: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    targets: Option<Targets>,
    pub color_mode: crate::ColorMode,
    time: f32,
    format: wgpu::TextureFormat,
    taa_layout: wgpu::BindGroupLayout,
    taa: wgpu::RenderPipeline,
    taa_sampler: wgpu::Sampler,
    /// Which history texture holds the latest image.
    taa_index: usize,
    /// False until the history holds a frame of the current size.
    taa_valid: bool,
    frame_index: u32,
    /// Last frame's camera (look_at, right_s, up_s), unjittered.
    prev_view: Option<([f32; 3], [f32; 3], [f32; 3])>,
    /// Sun azimuth (degrees; 0 = from the downslope end (+x), 90 = from the +z side).
    pub sun_azimuth: f32,
    /// Sun elevation above the horizon (degrees).
    pub sun_elevation: f32,
    /// Sunlight brightness multiplier (1 = default).
    pub sun_intensity: f32,
}

fn buffer_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn render_texture(
    device: &wgpu::Device,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            // COPY_SRC: the TAA history is copied to the screen to re-present it (see `present_last`).
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn color<'a>(
    view: &'a wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> Option<wgpu::RenderPassColorAttachment<'a>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
    })
}

fn depth<'a>(
    view: &'a wgpu::TextureView,
    load: wgpu::LoadOp<f32>,
) -> Option<wgpu::RenderPassDepthStencilAttachment<'a>> {
    Some(wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }),
        stencil_ops: None,
    })
}

struct PipelineSpec<'a> {
    label: &'a str,
    vs: &'a str,
    fs: Option<&'a str>,
    targets: &'a [Option<wgpu::ColorTargetState>],
    depth: Option<(wgpu::TextureFormat, bool, wgpu::CompareFunction)>,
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
        let layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render3 view"),
            entries: &[
                buffer_entry(0, wgpu::BufferBindingType::Uniform),
                buffer_entry(1, ro),
                buffer_entry(2, ro),
                buffer_entry(3, ro),
                buffer_entry(4, ro),
                buffer_entry(5, ro),
                buffer_entry(6, ro),
                buffer_entry(15, ro),
            ],
        });

        // Visible-particle lists: two indirect draw commands (snow, shadow), then the snow list
        // and the shadow list (n entries each). Filled by the `cull` compute pass every frame.
        let n = solver.num_particles.max(1) as u64;
        let visible = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visible particles"),
            size: (VISIBLE_HEADER as u64 + 2 * n) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Spray density grid (one u32 per sim grid cell) and its bounds; see render3d.wgsl.
        // Cells, then one flag per 4×4×4-cell block (empty-space skipping).
        let cells: u64 = solver.scene.grid.iter().map(|&g| g as u64).product::<u64>()
            + solver.scene.grid.iter().map(|&g| g.div_ceil(4) as u64).product::<u64>();
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let spray = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spray density"),
            size: cells.max(1) * 4,
            usage: storage,
            mapped_at_creation: false,
        });
        let spray_bounds = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spray bounds"),
            size: 32,
            usage: storage,
            mapped_at_creation: false,
        });
        let group0 = crate::solver::bind_at(
            device,
            &layout0,
            &[
                (0, &uniforms),
                (1, &solver.particles),
                (2, &solver.materials),
                (3, &solver.occupancy),
                (4, &visible),
                (5, &spray),
                (6, &spray_bounds),
                (15, &solver.heightmap),
            ],
        );
        let rw = |b| wgpu::BindGroupLayoutEntry {
            visibility: wgpu::ShaderStages::COMPUTE,
            ..buffer_entry(b, wgpu::BufferBindingType::Storage { read_only: false })
        };
        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render3 cull"),
            entries: &[rw(5), rw(6), rw(7)],
        });
        let cull_group =
            crate::solver::bind_at(device, &cull_layout, &[(5, &visible), (6, &spray), (7, &spray_bounds)]);
        // The cull pass writes `visible`, so its group 0 leaves out the read-only binding.
        let cull_layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render3 cull view"),
            entries: &[
                buffer_entry(0, wgpu::BufferBindingType::Uniform),
                buffer_entry(1, ro),
                buffer_entry(2, ro),
                buffer_entry(3, ro),
                buffer_entry(15, ro),
            ],
        });
        let cull_group0 = crate::solver::bind_at(
            device,
            &cull_layout0,
            &[
                (0, &uniforms),
                (1, &solver.particles),
                (2, &solver.materials),
                (3, &solver.occupancy),
                (15, &solver.heightmap),
            ],
        );

        let shadow_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("shadow map"),
                size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let layout_shadow = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render3 shadow"),
            entries: &[
                texture_entry(0, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let group_shadow = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render3 shadow"),
            layout: &layout_shadow,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
            ],
        });
        let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
        let screen_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render3 screen"),
            entries: &[
                texture_entry(0, unfilterable),
                texture_entry(1, unfilterable),
                texture_entry(2, unfilterable),
                texture_entry(3, unfilterable),
            ],
        });

        let module = shader::module3(device, "render3d.wgsl", include_str!("../shaders/render3d.wgsl"));
        let make_layout = |groups: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("render3"),
                bind_group_layouts: groups,
                immediate_size: 0,
            })
        };
        let layout_shadow_pass = make_layout(&[Some(&layout0)]);
        let cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cull3"),
            layout: Some(&make_layout(&[Some(&cull_layout0), Some(&cull_layout)])),
            module: &module,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let filterable = wgpu::TextureSampleType::Float { filterable: true };
        let taa_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render3 taa"),
            entries: &[
                texture_entry(0, filterable),
                texture_entry(1, filterable),
                texture_entry(2, wgpu::TextureSampleType::Depth),
                texture_entry(3, unfilterable),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_entry(5, filterable),
            ],
        });
        let taa_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("taa history"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let layout_taa = make_layout(&[Some(&layout0), None, None, Some(&taa_layout)]);
        let layout_main = make_layout(&[Some(&layout0), Some(&layout_shadow)]);
        let layout_screen = make_layout(&[Some(&layout0), Some(&layout_shadow), Some(&screen_layout)]);

        let build = |layout: &wgpu::PipelineLayout, spec: PipelineSpec| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(spec.label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(spec.vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: spec.depth.map(|(format, write, compare)| wgpu::DepthStencilState {
                    format,
                    depth_write_enabled: Some(write),
                    depth_compare: Some(compare),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: spec.fs.map(|fs| wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: spec.targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction::{Always, Less};
        let screen = [Some(wgpu::ColorTargetState::from(format))];
        let eye = [Some(wgpu::ColorTargetState::from(EYE_DEPTH_FORMAT))];
        let shadow_depth = Some((DEPTH_FORMAT, true, Less));
        let main_depth = Some((DEPTH_FORMAT, true, Less));
        let particle_targets =
            [Some(wgpu::ColorTargetState::from(EYE_DEPTH_FORMAT)), Some(wgpu::ColorTargetState::from(ALBEDO_FORMAT))];

        let shadow = |label, vs| {
            build(&layout_shadow_pass, PipelineSpec { label, vs, fs: None, targets: &[], depth: shadow_depth })
        };
        Self {
            shadow_terrain: shadow("shadow terrain", "shadow_terrain_vs"),
            shadow_walls: shadow("shadow walls", "shadow_wall_vs"),
            shadow_particles: shadow("shadow particles", "shadow_particle_vs"),
            cull,
            cull_group,
            cull_group0,
            visible,
            spray,
            spray_bounds,
            sky: build(
                &layout_main,
                PipelineSpec {
                    label: "sky3",
                    vs: "fullscreen_vs",
                    fs: Some("sky_fs"),
                    targets: &screen,
                    depth: Some((DEPTH_FORMAT, false, Always)),
                },
            ),
            terrain: build(
                &layout_screen,
                PipelineSpec {
                    label: "terrain3",
                    vs: "terrain_vs",
                    fs: Some("terrain_fs"),
                    targets: &screen,
                    depth: main_depth,
                },
            ),
            walls: build(
                &layout_screen,
                PipelineSpec {
                    label: "walls3",
                    vs: "wall_vs",
                    fs: Some("wall_fs"),
                    targets: &screen,
                    depth: main_depth,
                },
            ),
            terrain_depth: build(
                &layout_main,
                PipelineSpec { label: "terrain3 depth", vs: "terrain_vs", fs: None, targets: &[], depth: main_depth },
            ),
            walls_depth: build(
                &layout_main,
                PipelineSpec { label: "walls3 depth", vs: "wall_vs", fs: None, targets: &[], depth: main_depth },
            ),
            particles: build(
                &layout_main,
                PipelineSpec {
                    label: "particles3",
                    vs: "pt_vs",
                    fs: Some("pt_fs"),
                    targets: &particle_targets,
                    depth: main_depth,
                },
            ),
            blur_h: build(
                &layout_screen,
                PipelineSpec {
                    label: "blur h",
                    vs: "fullscreen_vs",
                    fs: Some("blur_h_fs"),
                    targets: &eye,
                    depth: None,
                },
            ),
            blur_v: build(
                &layout_screen,
                PipelineSpec {
                    label: "blur v",
                    vs: "fullscreen_vs",
                    fs: Some("blur_v_fs"),
                    targets: &eye,
                    depth: None,
                },
            ),
            volume: build(
                &layout_screen,
                PipelineSpec {
                    label: "volume",
                    vs: "fullscreen_vs",
                    fs: Some("volume_fs"),
                    targets: &[Some(wgpu::ColorTargetState::from(SPRAY_FORMAT))],
                    depth: None,
                },
            ),
            taa: build(
                &layout_taa,
                PipelineSpec {
                    label: "taa",
                    vs: "fullscreen_vs",
                    fs: Some("taa_fs"),
                    targets: &[Some(wgpu::ColorTargetState::from(format)), Some(wgpu::ColorTargetState::from(format))],
                    depth: None,
                },
            ),
            composite: build(
                &layout_screen,
                PipelineSpec {
                    label: "composite",
                    vs: "fullscreen_vs",
                    fs: Some("composite_fs"),
                    // Coverage → alpha: soft snow silhouettes from the half-resolution mask.
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    depth: None,
                },
            ),
            uniforms,
            group0,
            group_shadow,
            screen_layout,
            shadow_view,
            targets: None,
            color_mode: crate::ColorMode::default(),
            time: 0.0,
            format,
            taa_layout,
            taa_sampler,
            taa_index: 0,
            taa_valid: false,
            frame_index: 0,
            prev_view: None,
            // Default: a low, warm late-afternoon sun from the other side (chosen by eye).
            sun_azimuth: -65.0,
            sun_elevation: 17.0,
            sun_intensity: 0.8,
        }
    }

    fn targets(&mut self, device: &wgpu::Device, size: [u32; 2]) -> &Targets {
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            let depth = render_texture(device, "depth3", size, DEPTH_FORMAT);
            let ss = snow_size(size);
            let depth_snow = render_texture(device, "depth3 snow", ss, DEPTH_FORMAT);
            let eye_raw = render_texture(device, "eye depth raw", ss, EYE_DEPTH_FORMAT);
            let albedo = render_texture(device, "albedo", ss, ALBEDO_FORMAT);
            let eye_tmp = render_texture(device, "eye depth tmp", ss, EYE_DEPTH_FORMAT);
            let eye_smooth = render_texture(device, "eye depth smooth", ss, EYE_DEPTH_FORMAT);
            // Binding order: raw, smooth, albedo, blur input.
            let group = |views: [&wgpu::TextureView; 4]| {
                let entries: Vec<_> = views
                    .iter()
                    .enumerate()
                    .map(|(i, v)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: wgpu::BindingResource::TextureView(v),
                    })
                    .collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("render3 screen"),
                    layout: &self.screen_layout,
                    entries: &entries,
                })
            };
            let group_blur_h = group([&eye_raw, &eye_smooth, &albedo, &eye_raw]); // renders to tmp
            let group_blur_v = group([&eye_raw, &eye_tmp, &albedo, &eye_tmp]); // renders to smooth
            let group_composite = group([&eye_raw, &eye_smooth, &albedo, &eye_tmp]);
            let color = render_texture(device, "frame color", size, self.format);
            let spray = render_texture(device, "spray volume", ss, SPRAY_FORMAT);
            let history = [0, 1].map(|_| render_texture(device, "taa history", size, self.format));
            let group_taa = [0, 1].map(|i| {
                let tex = |b, v| wgpu::BindGroupEntry { binding: b, resource: wgpu::BindingResource::TextureView(v) };
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("render3 taa"),
                    layout: &self.taa_layout,
                    entries: &[
                        tex(0, &color),
                        tex(1, &history[i]),
                        tex(2, &depth),
                        tex(3, &eye_smooth),
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.taa_sampler),
                        },
                        tex(5, &spray),
                    ],
                })
            });
            self.taa_valid = false;
            self.targets = Some(Targets {
                size,
                depth,
                depth_snow,
                eye_raw,
                albedo,
                eye_tmp,
                eye_smooth,
                group_blur_h,
                group_blur_v,
                group_composite,
                color,
                history,
                group_taa,
                spray,
            });
        }
        self.targets.as_ref().unwrap()
    }

    /// Unit vector towards the sun.
    pub fn sun_direction(&self) -> [f32; 3] {
        let (az, el) = (self.sun_azimuth.to_radians(), self.sun_elevation.clamp(2.0, 90.0).to_radians());
        [el.cos() * az.cos(), el.sin(), el.cos() * az.sin()]
    }

    /// Sunlight colour and brightness (linear RGB) for the current elevation and intensity. A low
    /// sun shines through more air, which scatters blue away: warm golden light near the horizon,
    /// dimmer too, and near-white light from high up.
    pub fn sun_light(&self) -> [f32; 3] {
        // (elevation °, colour, brightness)
        const TABLE: [(f32, [f32; 3], f32); 5] = [
            (2.0, [1.0, 0.48, 0.25], 0.55),
            (8.0, [1.0, 0.66, 0.42], 0.75),
            (18.0, [1.0, 0.82, 0.64], 0.92),
            (35.0, [1.0, 0.92, 0.82], 1.0),
            (60.0, [1.0, 0.96, 0.90], 1.0),
        ];
        let el = self.sun_elevation.clamp(TABLE[0].0, TABLE[4].0);
        let i = TABLE.windows(2).position(|w| el <= w[1].0).unwrap_or(3);
        let (a, b) = (TABLE[i], TABLE[i + 1]);
        let t = (el - a.0) / (b.0 - a.0);
        let k = (a.2 + (b.2 - a.2) * t) * self.sun_intensity;
        [0, 1, 2].map(|c| (a.1[c] + (b.1[c] - a.1[c]) * t) * k)
    }

    /// Upload per-frame uniforms.
    pub fn prepare(&mut self, queue: &wgpu::Queue, size: [u32; 2], cam: &Camera3, solver: &Solver3, dt: f32) {
        self.time += dt;
        // Spray bounds start empty: count 0, min cell = max u32, max cell = 0 (filled by `cull`).
        let m = u32::MAX;
        queue.write_buffer(&self.spray_bounds, 0, bytemuck::cast_slice(&[0u32, m, m, m, 0, 0, 0, 0]));
        let scene = &solver.scene;
        let aspect = size[0].max(1) as f32 / size[1].max(1) as f32;
        let (right, up, eye) = cam.basis();
        let spacing = scene.config.dx / scene.config.ppc_axis as f32;
        let half_h = cam.view_half_height(aspect);
        let half_w = half_h * aspect;
        let light = self.sun_direction();
        let lr = normalize(cross([0.0, 1.0, 0.0], light));
        let lu = cross(light, lr);
        let d = scene.config.domain;
        let light_r = 0.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        // Temporal anti-aliasing: a new sub-pixel camera offset each frame; history from last
        // frame's camera. No usable history after a resize or on the first frame.
        self.frame_index = self.frame_index.wrapping_add(1);
        let j = halton_jitter(self.frame_index);
        let (right_s, up_s) = (scale(right, 1.0 / half_w), scale(up, 1.0 / half_h));
        let fresh = !self.taa_valid || self.targets.as_ref().is_none_or(|t| t.size != size);
        let prev = self.prev_view.unwrap_or((cam.target, right_s, up_s));
        self.prev_view = Some((cam.target, right_s, up_s));
        let u = ViewUniforms3 {
            look_at: cam.target,
            // Generous overlap so the smoothed surface has no holes.
            point_size: 2.0 * spacing,
            right_s: scale(right, 1.0 / half_w),
            color_mode: self.color_mode as u32,
            up_s: scale(up, 1.0 / half_h),
            terrain_step: TERRAIN_STEP,
            depth_s: scale(eye, 1.0 / (4.0 * cam.radius)),
            snow_scale: snow_size(size)[0] as f32 / size[0].max(1) as f32,
            right,
            half_w,
            up,
            half_h,
            eye,
            radius: cam.radius,
            light,
            px_per_m: snow_size(size)[1] as f32 / (2.0 * half_h),
            light_right_s: scale(lr, 1.0 / light_r),
            blur_world: 2.6 * spacing,
            light_up_s: scale(lu, 1.0 / light_r),
            // Smooths particle-scale bumps but stops at fracture steps (crown, block edges).
            depth_sigma: 0.2,
            light_depth_s: scale(light, 1.0 / (2.0 * light_r)),
            _pad0: 0.0,
            light_center: [0.5 * d[0], 0.5 * d[1], 0.5 * d[2]],
            res_x: snow_size(size)[0] as f32,
            terrain: (&scene.terrain).into(),
            domain: d,
            res_y: snow_size(size)[1] as f32,
            sun: self.sun_light(),
            taa_alpha: if fresh { 1.0 } else { TAA_ALPHA },
            prev_look_at: prev.0,
            frame: self.frame_index,
            prev_right_s: prev.1,
            jitter_x: 2.0 * j[0] / size[0].max(1) as f32,
            prev_up_s: prev.2,
            jitter_y: 2.0 * j[1] / size[1].max(1) as f32,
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
        mut timer: Option<&mut crate::GpuTimer>,
    ) {
        let domain = solver.scene.config.domain;
        let nx = (domain[0] / TERRAIN_STEP).ceil() as u32;
        let nz = (domain[2] / TERRAIN_STEP).ceil() as u32;
        let terrain_verts = nx * nz * 6;
        let wall_verts = 4 * (domain[0].max(domain[2]) / TERRAIN_STEP).ceil() as u32 * 6;
        let n = solver.active_particles(); // the unused snowball reserve is all DEAD
        self.targets(device, size);
        let t = self.targets.as_ref().unwrap();
        // One GPU timestamp pair per pass.
        macro_rules! ts {
            ($label:expr) => {
                timer.as_deref_mut().and_then(|t| t.render_pass($label))
            };
        }
        let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
        let no_snow = wgpu::LoadOp::Clear(wgpu::Color { r: NO_SNOW, g: 0.0, b: 0.0, a: 0.0 });

        // 0. Particles per cell, then the lists of particles that aren't buried (from the eye
        //    and from the sun) with their indirect draw commands.
        solver.record_occupancy(encoder);
        if n > 0 {
            encoder.clear_buffer(&self.visible, 0, Some(VISIBLE_HEADER as u64 * 4));
            encoder.clear_buffer(&self.spray, 0, None);
            let mut pass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cull3"), timestamp_writes: None });
            pass.set_pipeline(&self.cull);
            pass.set_bind_group(0, &self.cull_group0, &[]);
            pass.set_bind_group(1, &self.cull_group, &[]);
            pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
        }
        // 1. Shadow map from the sun.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow3"),
                color_attachments: &[],
                depth_stencil_attachment: depth(&self.shadow_view, wgpu::LoadOp::Clear(1.0)),
                timestamp_writes: ts!("shadow"),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group0, &[]);
            pass.set_pipeline(&self.shadow_terrain);
            pass.draw(0..terrain_verts, 0..1);
            pass.set_pipeline(&self.shadow_walls);
            pass.draw(0..wall_verts, 0..1);
            if n > 0 {
                pass.set_pipeline(&self.shadow_particles);
                pass.draw_indirect(&self.visible, 16);
            }
        }
        // 3a. Terrain depth at snow-texture resolution (particles are depth-tested against it).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("snow depth prep"),
                color_attachments: &[],
                depth_stencil_attachment: depth(&t.depth_snow, wgpu::LoadOp::Clear(1.0)),
                timestamp_writes: None,
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group0, &[]);
            pass.set_bind_group(1, &self.group_shadow, &[]);
            pass.set_pipeline(&self.terrain_depth);
            pass.draw(0..terrain_verts, 0..1);
            pass.set_pipeline(&self.walls_depth);
            pass.draw(0..wall_verts, 0..1);
        }
        // 3b. Particles → eye depth + albedo.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles3"),
                color_attachments: &[color(&t.eye_raw, no_snow), color(&t.albedo, clear)],
                depth_stencil_attachment: depth(&t.depth_snow, wgpu::LoadOp::Load),
                timestamp_writes: ts!("particles"),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group0, &[]);
            pass.set_bind_group(1, &self.group_shadow, &[]);
            if n > 0 {
                pass.set_pipeline(&self.particles);
                pass.draw_indirect(&self.visible, 0);
            }
        }
        // 4–5. Bilateral blur (two separable passes).
        for (label, pipeline, group, view, load) in [
            ("blur", &self.blur_h, &t.group_blur_h, &t.eye_tmp, no_snow),
            ("blur", &self.blur_v, &t.group_blur_v, &t.eye_smooth, no_snow),
        ] {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screen3"),
                color_attachments: &[color(view, load)],
                depth_stencil_attachment: None,
                timestamp_writes: ts!(label),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group0, &[]);
            pass.set_bind_group(1, &self.group_shadow, &[]);
            pass.set_bind_group(2, group, &[]);
            pass.set_pipeline(pipeline);
            pass.draw(0..3, 0..1);
        }
        // 6. Sky, terrain, walls — after the snow passes, so ground hidden under snow skips shading.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene3"),
                color_attachments: &[color(&t.color, clear)],
                depth_stencil_attachment: depth(&t.depth, wgpu::LoadOp::Clear(1.0)),
                timestamp_writes: ts!("scene"),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group0, &[]);
            pass.set_bind_group(1, &self.group_shadow, &[]);
            pass.set_bind_group(2, &t.group_composite, &[]);
            pass.set_pipeline(&self.sky);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.terrain);
            pass.draw(0..terrain_verts, 0..1);
            pass.set_pipeline(&self.walls);
            pass.draw(0..wall_verts, 0..1);
        }
        // 7. Composite the snow surface over the scene.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite3"),
                color_attachments: &[color(&t.color, wgpu::LoadOp::Load)],
                depth_stencil_attachment: None,
                timestamp_writes: ts!("composite"),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group0, &[]);
            pass.set_bind_group(1, &self.group_shadow, &[]);
            pass.set_bind_group(2, &t.group_composite, &[]);
            pass.set_pipeline(&self.composite);
            pass.draw(0..3, 0..1);
        }
        // 7b. Spray: flying loose snow as a translucent volume, at snow-texture resolution
        //     (returns at once per pixel when there is none). The TAA pass blends it in.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("volume3"),
                color_attachments: &[color(&t.spray, clear)],
                depth_stencil_attachment: None,
                timestamp_writes: ts!("spray"),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group0, &[]);
            pass.set_bind_group(1, &self.group_shadow, &[]);
            pass.set_bind_group(2, &t.group_composite, &[]);
            pass.set_pipeline(&self.volume);
            pass.draw(0..3, 0..1);
        }
        // 8. Temporal anti-aliasing: blend into the reprojected history, write screen + history.
        {
            let read = self.taa_index;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("taa3"),
                color_attachments: &[color(target, clear), color(&t.history[1 - read], clear)],
                depth_stencil_attachment: None,
                timestamp_writes: ts!("taa"),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group0, &[]);
            pass.set_bind_group(3, &t.group_taa[read], &[]);
            pass.set_pipeline(&self.taa);
            pass.draw(0..3, 0..1);
        }
        self.taa_index = 1 - self.taa_index;
        self.taa_valid = true;
    }

    /// Copy the last finished image (the latest TAA history, identical to what was presented) to
    /// `target`. Used to re-present an unchanged frame instead of skipping it: some browsers
    /// (Firefox) cycle through several canvas buffers, so a skipped frame can show an older one.
    /// Check `has_last_image` first: on the web an acquired but undrawn canvas texture shows blank.
    pub fn present_last(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::Texture) {
        let Some(t) = self.targets.as_ref() else { return };
        let src = t.history[self.taa_index].texture();
        encoder.copy_texture_to_texture(src.as_image_copy(), target.as_image_copy(), target.size());
    }

    /// There is a finished image of this size and format to re-present.
    pub fn has_last_image(&self, size: [u32; 2], format: wgpu::TextureFormat) -> bool {
        self.taa_valid && format == self.format && self.targets.as_ref().is_some_and(|t| t.size == size)
    }
}
