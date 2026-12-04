//! Rendering: background (sky + terrain) and particle sprites.

use crate::shader;
use crate::solver::{GpuTerrain, Solver};

/// Must match `View` in render.wgsl (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniforms {
    origin: [f32; 2],
    extent: [f32; 2],
    resolution: [f32; 2],
    point_size: f32,
    color_mode: u32,
    terrain: GpuTerrain,
    domain: [f32; 2],
    _pad: [f32; 2],
}

const _: () = assert!(size_of::<ViewUniforms>() == 64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMode {
    #[default]
    Snow = 0,
    Speed = 1,
}

/// Orthographic 2D camera that fits the simulation domain into the viewport.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub origin: [f32; 2],
    pub extent: [f32; 2],
}

impl Camera {
    pub fn fit(domain: [f32; 2], width: u32, height: u32) -> Self {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let margin = 1.04;
        let (w, h) = (domain[0] * margin, domain[1] * margin);
        let extent = if w / h > aspect {
            [w, w / aspect]
        } else {
            [h * aspect, h]
        };
        let origin = [0.5 * (domain[0] - extent[0]), 0.5 * (domain[1] - extent[1])];
        Self { origin, extent }
    }

    /// Convert a pixel position (origin top-left) to world coordinates.
    pub fn screen_to_world(&self, px: [f32; 2], width: u32, height: u32) -> [f32; 2] {
        let u = px[0] / width.max(1) as f32;
        let v = 1.0 - px[1] / height.max(1) as f32;
        [
            self.origin[0] + u * self.extent[0],
            self.origin[1] + v * self.extent[1],
        ]
    }
}

pub struct Renderer {
    layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    background: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
    pub color_mode: ColorMode,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, solver: &Solver) -> Self {
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view uniforms"),
            size: size_of::<ViewUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bind_group = Self::make_bind_group(device, &layout, &uniforms, solver);

        let module = shader::module(
            device,
            "render.wgsl",
            include_str!("../shaders/render.wgsl"),
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |label: &str, vs: &str, fs: &str| {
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
                depth_stencil: None,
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

        Self {
            background: pipeline("background", "bg_vs", "bg_fs"),
            particles: pipeline("particles", "pt_vs", "pt_fs"),
            layout,
            uniforms,
            bind_group,
            color_mode: ColorMode::default(),
        }
    }

    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        solver: &Solver,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: solver.particles.as_entire_binding(),
                },
            ],
        })
    }

    /// Point the renderer at a (re)built solver's particle buffer.
    pub fn bind_solver(&mut self, device: &wgpu::Device, solver: &Solver) {
        self.bind_group = Self::make_bind_group(device, &self.layout, &self.uniforms, solver);
    }

    /// Upload the view uniforms for this frame.
    pub fn prepare(&self, queue: &wgpu::Queue, size: [u32; 2], camera: &Camera, solver: &Solver) {
        let scene = &solver.scene;
        let view = ViewUniforms {
            origin: camera.origin,
            extent: camera.extent,
            resolution: [size[0] as f32, size[1] as f32],
            // Slightly larger than the particle spacing so the slab reads as solid.
            point_size: 1.5 * scene.config.dx / scene.config.ppc_axis as f32,
            color_mode: self.color_mode as u32,
            terrain: scene.terrain.into(),
            domain: scene.config.domain,
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&view));
    }

    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        solver: &Solver,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes,
            occlusion_query_set: None,
            ..Default::default()
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.background);
        pass.draw(0..3, 0..1);
        if solver.num_particles > 0 {
            pass.set_pipeline(&self.particles);
            pass.draw(0..6, 0..solver.num_particles);
        }
    }
}
