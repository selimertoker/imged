//! Photo stitching's warp as a compute shader (stitch.wgsl), for
//! imged-core's accelerator hook (see `imged_core::accel::StitchWarp`).
//!
//! The layers are read from the store's textures (uploaded only if they
//! aren't there yet, so in the GUI they usually are), and the result comes
//! back in the requested depth, in horizontal bands that fit the device's
//! buffer limits.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use imged_core::accel::{GridField, StitchWarp};
use imged_core::{Buffer, Depth, Pixels};

use crate::store::{key_of, Store};

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    rect: [i32; 4],
    sizes: [i32; 4],
    flags: [u32; 4],
    h0: [f32; 4],
    h1: [f32; 4],
    h2: [f32; 4],
    field: [f32; 4],
    flow: [f32; 4],
    grids: [i32; 4],
    qm01: [f32; 4],
    qm23: [f32; 4],
    qf01: [f32; 4],
    qf23: [f32; 4],
}

pub struct StitchPipe {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    limits: wgpu::Limits,
    /// Largest output band in bytes (lowered by the tests to check banding).
    band_cap: AtomicU64,
    lock: Mutex<()>,
}

fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

/// Bytes per output pixel for a depth.
fn pixel_bytes(d: Depth) -> u64 {
    match d {
        Depth::U8 => 4,
        Depth::U16 => 8,
        Depth::F32 => 16,
    }
}

fn quad(q: Option<[[f32; 2]; 4]>) -> ([f32; 4], [f32; 4]) {
    let q = q.unwrap_or_default();
    ([q[0][0], q[0][1], q[1][0], q[1][1]], [q[2][0], q[2][1], q[3][0], q[3][1]])
}

fn grid_data<'a>(g: Option<&GridField<'a>>) -> &'a [u8] {
    match g {
        Some(g) if !g.d.is_empty() => bytemuck::cast_slice(g.d),
        _ => &[0u8; 8],
    }
}

impl StitchPipe {
    /// `textures`: the store's layout for a layer texture (`textureLoad`).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, textures: &wgpu::BindGroupLayout) -> Option<StitchPipe> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 3 || limits.max_compute_invocations_per_workgroup < 256 {
            return None;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("imged stitch"),
            source: wgpu::ShaderSource::Wgsl(include_str!("stitch.wgsl").into()),
        });
        use wgpu::BufferBindingType as B;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged stitch"),
            entries: &[
                entry(0, B::Uniform),
                entry(1, B::Storage { read_only: true }),
                entry(2, B::Storage { read_only: true }),
                entry(3, B::Storage { read_only: false }),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("imged stitch"),
            bind_group_layouts: &[Some(textures), Some(textures), Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("imged stitch warp"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("warp"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(StitchPipe { device: device.clone(), queue: queue.clone(), layout, pipeline, limits, band_cap: AtomicU64::new(256 << 20), lock: Mutex::new(()) })
    }

    fn init_buffer(&self, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (data.len() as u64).max(16).next_multiple_of(4);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut padded = data.to_vec();
        padded.resize(size as usize, 0);
        self.queue.write_buffer(&b, 0, &padded);
        b
    }

    /// The bind groups of the layers' textures (uploading what isn't there
    /// yet): moving, fixed (the moving one again without a fixed layer).
    /// Only this needs the store; the warp itself runs without holding it,
    /// so the GUI's renderer isn't blocked meanwhile.
    pub fn textures(store: &mut Store, job: &StitchWarp) -> Option<(wgpu::BindGroup, wgpu::BindGroup)> {
        if !store.upload(job.moving.pixels, job.moving.pending) {
            return None;
        }
        if let Some(f) = job.fixed {
            if !store.upload(f.pixels, f.pending) {
                return None;
            }
        }
        let moving = store.get(key_of(job.moving.pixels))?.bind.clone();
        let fixed = match job.fixed {
            Some(f) => store.get(key_of(f.pixels))?.bind.clone(),
            None => moving.clone(),
        };
        Some((moving, fixed))
    }

    /// See `imged_core::accel::Accelerator::stitch_warp`; `textures` from [`StitchPipe::textures`].
    pub fn run(&self, textures: (wgpu::BindGroup, wgpu::BindGroup), job: &StitchWarp) -> Option<Pixels> {
        use wgpu::BufferUsages as BU;
        let r = job.rect;
        if r.w == 0 || r.h == 0 {
            return None;
        }
        let (moving, fixed) = textures;
        let field_bytes = grid_data(Some(&job.field));
        let flow_bytes = grid_data(job.flow.as_ref());
        let fits = |b: u64| b <= self.limits.max_storage_buffer_binding_size && b <= self.limits.max_buffer_size;
        if !fits(field_bytes.len() as u64) || !fits(flow_bytes.len() as u64) {
            return None;
        }
        // Output in bands of rows that fit a buffer (at most 256 MB each).
        let row = r.w as u64 * pixel_bytes(job.depth);
        let cap = self.limits.max_storage_buffer_binding_size.min(self.limits.max_buffer_size).min(self.band_cap.load(Ordering::Relaxed));
        let max_groups = self.limits.max_compute_workgroups_per_dimension as u64;
        let band = (cap / row).min(max_groups * 16).min(r.h as u64) as u32;
        if band == 0 || (r.w as u64).div_ceil(16) > max_groups {
            return None;
        }

        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let h = &job.hinv;
        let (qm01, qm23) = quad(job.quad_moving);
        let (qf01, qf23) = quad(job.quad_fixed);
        let flow = job.flow.as_ref();
        let (fw, fh) = job.fixed.map_or((0, 0), |f| (f.pixels.width() as i32, f.pixels.height() as i32));
        let base = Uniforms {
            rect: [r.x, r.y, r.w as i32, 0],
            sizes: [job.moving.pixels.width() as i32, job.moving.pixels.height() as i32, fw, fh],
            flags: [
                match job.depth {
                    Depth::U8 => 0,
                    Depth::U16 => 1,
                    Depth::F32 => 2,
                },
                job.fixed.is_some() as u32,
                flow.is_some_and(|f| !f.d.is_empty()) as u32,
                job.quad_moving.is_some() as u32 | (job.quad_fixed.is_some() as u32) << 1,
            ],
            h0: [h[0] as f32, h[1] as f32, h[2] as f32, 0.0],
            h1: [h[3] as f32, h[4] as f32, h[5] as f32, 0.0],
            h2: [h[6] as f32, h[7] as f32, h[8] as f32, 0.0],
            field: [job.field.origin[0], job.field.origin[1], job.field.cell, 0.0],
            flow: flow.map_or([0.0; 4], |f| [f.origin[0], f.origin[1], f.cell, 0.0]),
            grids: [
                job.field.w as i32 * (!job.field.d.is_empty()) as i32,
                job.field.h as i32,
                flow.map_or(0, |f| f.w as i32 * (!f.d.is_empty()) as i32),
                flow.map_or(0, |f| f.h as i32),
            ],
            qm01,
            qm23,
            qf01,
            qf23,
        };
        let field_buf = self.init_buffer(field_bytes, BU::STORAGE);
        let flow_buf = self.init_buffer(flow_bytes, BU::STORAGE);
        let out_size = (band as u64 * row).next_multiple_of(4);
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: out_size.max(16), usage: BU::STORAGE | BU::COPY_SRC, mapped_at_creation: false });
        let read = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: out_size.max(16), usage: BU::MAP_READ | BU::COPY_DST, mapped_at_creation: false });

        let mut bytes: Vec<u8> = Vec::with_capacity((row * r.h as u64) as usize);
        let mut y = 0u32;
        while y < r.h {
            let bh = band.min(r.h - y);
            let mut u = base;
            u.rect[1] = r.y + y as i32;
            u.rect[3] = bh as i32;
            let ubuf = self.init_buffer(bytemuck::bytes_of(&u), BU::UNIFORM);
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: field_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: flow_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: dst.as_entire_binding() },
                ],
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut p = enc.begin_compute_pass(&Default::default());
                p.set_pipeline(&self.pipeline);
                p.set_bind_group(0, &moving, &[]);
                p.set_bind_group(1, &fixed, &[]);
                p.set_bind_group(2, &bind, &[]);
                p.dispatch_workgroups(r.w.div_ceil(16), bh.div_ceil(16), 1);
            }
            let n = (bh as u64 * row).next_multiple_of(4);
            enc.copy_buffer_to_buffer(&dst, 0, &read, 0, n);
            self.queue.submit([enc.finish()]);
            let slice = read.slice(..n);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).ok()?;
            bytes.extend_from_slice(&slice.get_mapped_range().ok()?[..(bh as u64 * row) as usize]);
            read.unmap();
            y += bh;
        }
        let (width, height) = (r.w, r.h);
        Some(match job.depth {
            Depth::U8 => Pixels::U8(Buffer { width, height, data: bytes }),
            Depth::U16 => Pixels::U16(Buffer { width, height, data: bytemuck::pod_collect_to_vec(&bytes) }),
            Depth::F32 => Pixels::F32(Buffer { width, height, data: bytemuck::pod_collect_to_vec(&bytes) }),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use imged_core::accel::{Source, StitchWarp};
    use imged_core::ops::stitch::{render_cpu, Field, Homography, Mapping};
    use imged_core::{Buffer, Channel, Depth, Pixels, Rect};

    fn photo<T: Channel>(w: u32, h: u32, seed: u32) -> Arc<Pixels> {
        Arc::new(Pixels::from_buffer(Buffer::<T>::from_fn(w, h, |x, y| {
            let v = ((x * 7 + y * 13 + seed) % 23) as f32 / 22.0;
            let a = if (x / 9 + y / 7) % 5 == 0 { 0.4 } else { 1.0 };
            [v, ((x ^ y) % 17) as f32 / 16.0, (y % 11) as f32 / 10.0, a]
        })))
    }

    fn field(w: usize, h: usize, cell: f32, origin: [f32; 2], amp: f32) -> Field {
        Field {
            origin,
            cell,
            w,
            h,
            d: (0..w * h).map(|i| [amp * ((i % w) as f32 * 0.7).sin(), amp * ((i / w) as f32 * 0.5).cos()]).collect(),
        }
    }

    /// The GPU warp matches `render_cpu` for every depth, with and without
    /// the fixed layer, fields, flow and quads, and across output bands.
    #[test]
    fn gpu_stitch_warp_matches_cpu() {
        let Some(gpu) = crate::Gpu::headless() else {
            eprintln!("no GPU adapter: skipped");
            return;
        };
        if gpu.stitch.is_none() {
            eprintln!("no compute shaders: skipped");
            return;
        }
        let a = 0.2f64;
        let h = Homography([1.1 * a.cos(), -1.1 * a.sin(), 40.0, 1.1 * a.sin(), 1.1 * a.cos(), -25.0, 2e-4, -1e-4, 1.0]);
        let map = Mapping {
            hinv: h.inverse().unwrap(),
            field: field(12, 10, 24.0, [-40.0, -30.0], 3.0),
            flow: Some(field(30, 20, 2.0, [60.0, 40.0], 1.5)),
            quad_fixed: Some([[5.0, 5.0], [290.0, 12.0], [280.0, 200.0], [10.0, 190.0]]),
            quad_moving: Some([[0.0, 0.0], [250.0, 0.0], [250.0, 180.0], [0.0, 180.0]]),
        };
        let plain = Mapping { flow: None, quad_fixed: None, quad_moving: None, ..map.clone() };
        let rect = Rect::new(-37, -21, 341, 263);
        for depth in [Depth::U8, Depth::U16, Depth::F32] {
            let (fixed, moving) = match depth {
                Depth::U8 => (photo::<u8>(300, 210, 1), photo::<u8>(260, 190, 5)),
                Depth::U16 => (photo::<u16>(300, 210, 1), photo::<u16>(260, 190, 5)),
                Depth::F32 => (photo::<f32>(300, 210, 1), photo::<f32>(260, 190, 5)),
            };
            for (m, with_fixed, cap) in [(&map, true, 1u64 << 28), (&map, false, 60_000), (&plain, true, 50_000)] {
                gpu.stitch.as_ref().unwrap().band_cap.store(cap, std::sync::atomic::Ordering::Relaxed);
                let job = StitchWarp {
                    moving: src(&moving),
                    fixed: with_fixed.then(|| src(&fixed)),
                    hinv: m.hinv.0,
                    field: m.field.grid(),
                    flow: m.flow.as_ref().map(Field::grid),
                    quad_moving: m.quad_moving,
                    quad_fixed: m.quad_fixed,
                    rect,
                    depth,
                };
                let got = gpu.stitch_warp(&job).expect("GPU warp");
                let want = render_cpu(with_fixed.then_some(&*fixed), &moving, m, rect, depth);
                assert_eq!((got.width(), got.height(), got.depth()), (want.width(), want.height(), want.depth()));
                // Count pixels off by more than a couple of 8-bit levels: only a
                // handful may differ (f32 vs f64 math right at a quad edge or a
                // pixel boundary).
                let mut bad = 0;
                let mut worst = 0.0f32;
                for y in 0..rect.h {
                    for x in 0..rect.w {
                        let (p, q) = (got.get(x, y), want.get(x, y));
                        let d = (0..4).map(|c| (p[c] - q[c]).abs()).fold(0.0, f32::max);
                        worst = worst.max(d);
                        if d > 2.5 / 255.0 {
                            bad += 1;
                        }
                    }
                }
                assert!(bad <= (rect.w * rect.h) as usize / 2000, "{depth:?} fixed={with_fixed} cap={cap}: {bad} pixels differ (worst {worst})");
            }
        }
    }

    fn src(p: &Arc<Pixels>) -> Source<'_> {
        Source { pixels: p, pending: None }
    }
}
