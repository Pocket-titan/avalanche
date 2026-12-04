//! Non-blocking GPU→CPU readback of a small buffer, once per frame.
//!
//! A ring of mappable buffers: each frame copies into a free slot and maps it
//! asynchronously; finished slots are harvested at the start of a later frame.
//! The CPU never waits on the GPU; results arrive a few frames late.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const RING: usize = 3;
const FREE: u8 = 0;
const PENDING: u8 = 1;
const MAPPED: u8 = 2;

struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
}

pub struct ReadbackRing {
    slots: Vec<Slot>,
    size: u64,
    current: Option<usize>,
    latest: Option<Vec<u8>>,
}

impl ReadbackRing {
    pub fn new(device: &wgpu::Device, size: u64, label: &str) -> Self {
        let slots = (0..RING)
            .map(|_| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(FREE)),
            })
            .collect();
        Self { slots, size, current: None, latest: None }
    }

    /// Harvest finished readbacks. Call at the start of a frame.
    pub fn harvest(&mut self) {
        for slot in &self.slots {
            if slot.state.load(Ordering::Acquire) == MAPPED {
                if let Ok(data) = slot.buffer.get_mapped_range(..) {
                    self.latest = Some(data.to_vec());
                }
                slot.buffer.unmap();
                slot.state.store(FREE, Ordering::Release);
            }
        }
    }

    /// Record a copy from `src` into a free slot (skipped if none is free).
    pub fn copy_from(&mut self, encoder: &mut wgpu::CommandEncoder, src: &wgpu::Buffer) {
        self.current = self.slots.iter().position(|s| s.state.load(Ordering::Acquire) == FREE);
        if let Some(i) = self.current {
            encoder.copy_buffer_to_buffer(src, 0, &self.slots[i].buffer, 0, self.size);
        }
    }

    /// Start mapping the slot copied this frame. Call after `queue.submit`.
    pub fn after_submit(&mut self) {
        let Some(i) = self.current.take() else { return };
        let slot = &self.slots[i];
        slot.state.store(PENDING, Ordering::Release);
        let state = slot.state.clone();
        slot.buffer.map_async(wgpu::MapMode::Read, .., move |res| {
            state.store(if res.is_ok() { MAPPED } else { FREE }, Ordering::Release);
        });
    }

    /// Most recent completed readback.
    pub fn latest(&self) -> Option<&[u8]> {
        self.latest.as_deref()
    }

    /// Forget the latest result (e.g. after a scene rebuild).
    pub fn clear(&mut self) {
        self.latest = None;
    }
}
