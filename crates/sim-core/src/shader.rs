//! Shader module creation with the shared WGSL preludes.

const MATERIAL: &str = include_str!("../shaders/material.wgsl");
const COMMON_2D: &str = include_str!("../shaders/common.wgsl");
const COMMON_3D: &str = include_str!("../shaders/common3d.wgsl");

/// A 2D shader module: material + 2D prelude + `source`.
pub fn module(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    create(device, label, &format!("{MATERIAL}\n{COMMON_2D}\n{source}"))
}

/// A 3D shader module: material + 3D prelude + `source`.
pub fn module3(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    create(device, label, &format!("{MATERIAL}\n{COMMON_3D}\n{source}"))
}

fn create(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}
