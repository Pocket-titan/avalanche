//! Non-blocking GPU pass timing using timestamp queries.
//!
//! Each timed pass gets a begin/end query pair. After submission the results are
//! copied to one of a small ring of readback buffers and mapped asynchronously, so
//! the CPU never waits on the GPU. Results arrive a few frames late.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const RING: usize = 3;
const FREE: u8 = 0;
const PENDING: u8 = 1;
const MAPPED: u8 = 2;

struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    /// Labels of the passes recorded into this slot, in query-pair order.
    labels: Vec<&'static str>,
    /// Bytes mapped by the last `map_async`.
    len: u64,
}

pub struct GpuTimer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    slots: Vec<Slot>,
    max_passes: u32,
    /// Passes recorded in the current frame.
    used: u32,
    /// Slot the current frame's results are copied into (if one was free).
    current: Option<usize>,
    period_ns: f32,
    /// Most recent result: total GPU time across timed passes, in ms.
    last_ms: Option<f32>,
    /// Most recent per-pass times (label, ms).
    last_passes: Vec<(&'static str, f32)>,
    /// Labels of the passes recorded so far this frame.
    labels: Vec<&'static str>,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, max_passes: u32) -> Self {
        let count = max_passes * 2;
        let size = count as u64 * 8;
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gpu timer"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu timer resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = (0..RING)
            .map(|_| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu timer readback"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(FREE)),
                labels: Vec::new(),
                len: 0,
            })
            .collect();
        Self {
            query_set,
            resolve,
            slots,
            max_passes,
            used: 0,
            current: None,
            period_ns: queue.get_timestamp_period(),
            last_ms: None,
            last_passes: Vec::new(),
            labels: Vec::new(),
        }
    }

    /// Start a new frame: harvest finished readbacks and pick a slot.
    pub fn begin_frame(&mut self) {
        for slot in &self.slots {
            if slot.state.load(Ordering::Acquire) == MAPPED {
                if let Ok(data) = slot.buffer.get_mapped_range(..slot.len) {
                    let ticks: &[u64] = bytemuck::cast_slice(&data);
                    self.last_ms = Some(total_ms(ticks, self.period_ns));
                    self.last_passes = slot
                        .labels
                        .iter()
                        .zip(ticks.as_chunks::<2>().0)
                        .map(|(&l, p)| (l, total_ms(p, self.period_ns)))
                        .collect();
                }
                slot.buffer.unmap();
                slot.state.store(FREE, Ordering::Release);
            }
        }
        self.used = 0;
        self.labels.clear();
        self.current = self.slots.iter().position(|s| s.state.load(Ordering::Acquire) == FREE);
    }

    /// Timestamp writes for a compute pass (None if timing is unavailable this frame).
    pub fn compute_pass(&mut self, label: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (b, e) = self.next_pair(label)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(b),
            end_of_pass_write_index: Some(e),
        })
    }

    /// Timestamp writes for a render pass (None if timing is unavailable this frame).
    pub fn render_pass(&mut self, label: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (b, e) = self.next_pair(label)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(b),
            end_of_pass_write_index: Some(e),
        })
    }

    fn next_pair(&mut self, label: &'static str) -> Option<(u32, u32)> {
        if self.current.is_none() || self.used >= self.max_passes {
            return None;
        }
        self.labels.push(label);
        let i = self.used;
        self.used += 1;
        Some((i * 2, i * 2 + 1))
    }

    /// Record the resolve + copy. Call once, after all timed passes.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(slot) = self.current else { return };
        if self.used == 0 {
            return;
        }
        let n = self.used * 2;
        encoder.resolve_query_set(&self.query_set, 0..n, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.slots[slot].buffer, 0, n as u64 * 8);
    }

    /// Start the async readback. Call after `queue.submit`.
    pub fn after_submit(&mut self) {
        let Some(i) = self.current.take() else { return };
        if self.used == 0 {
            return;
        }
        let slot = &mut self.slots[i];
        slot.len = self.used as u64 * 16;
        slot.labels = std::mem::take(&mut self.labels);
        slot.state.store(PENDING, Ordering::Release);
        let state = slot.state.clone();
        slot.buffer.slice(..slot.len).map_async(wgpu::MapMode::Read, move |res| {
            state.store(if res.is_ok() { MAPPED } else { FREE }, Ordering::Release);
        });
    }

    pub fn last_ms(&self) -> Option<f32> {
        self.last_ms
    }

    /// Per-pass GPU times of the most recent measured frame.
    pub fn last_passes(&self) -> &[(&'static str, f32)] {
        &self.last_passes
    }

    /// Summed time of passes with this label (e.g. "sim").
    pub fn pass_ms(&self, label: &str) -> Option<f32> {
        let v: Vec<f32> = self.last_passes.iter().filter(|(l, _)| *l == label).map(|(_, ms)| *ms).collect();
        (!v.is_empty()).then(|| v.iter().sum())
    }
}

/// Sum of (end - begin) over all non-empty query pairs.
fn total_ms(ticks: &[u64], period_ns: f32) -> f32 {
    let total: u64 = ticks
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|&&[begin, end]| begin != 0 && end >= begin)
        .map(|&[begin, end]| end - begin)
        .sum();
    total as f32 * period_ns / 1.0e6
}

#[cfg(test)]
mod tests {
    use super::total_ms;

    #[test]
    fn sums_pairs_and_skips_empty() {
        let ticks = [100, 1_100, 2_000, 2_500, 0, 0];
        assert!((total_ms(&ticks, 1.0) - 0.0015).abs() < 1e-9);
    }
}
