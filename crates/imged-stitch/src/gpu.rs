//! Stitching on the GPU (stitch.wgsl): the warp and final render
//! ([`StitchWarp`]) and the overlap analysis ([`StitchAnalyze`]). Each has a
//! CPU version it must match ([`crate::render_cpu`], [`crate::analyze_cpu`]),
//! which runs when there is no GPU, or when the photos are too large for it.
//!
//! The photos are uploaded once, as textures (imged-gpu's store). Results
//! come back in horizontal bands that fit the device's buffer limits, so
//! full-size data only crosses to the CPU once, as the finished image.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use imged_core::{Buffer, Depth, Pixels, Rect};
use imged_gpu::{key_of, wgpu, Gpu, Store};

/// A smooth displacement on a grid: node (i, j) at `origin + (i, j)·cell`,
/// sampled bilinearly, clamped to the edge nodes (see [`crate::Field`]).
#[derive(Clone, Copy)]
pub struct GridField<'a> {
    pub origin: [f32; 2],
    pub cell: f32,
    pub w: u32,
    pub h: u32,
    pub d: &'a [[f32; 2]],
}

/// Renders `rect` (fixed-photo coordinates, pixel centers at integers) of
/// the moving photo warped onto the fixed one, as photo stitching does:
/// for a fixed-photo point p, `p += flow(p)`, `m = hinv(p − field(p))`, and
/// the moving photo is sampled bilinearly (premultiplied) at m, transparent
/// when m is behind the horizon (w ≤ 1e-9) or outside `quad_moving`. With
/// `fixed`, its pixel (transparent outside `quad_fixed`) is drawn over that
/// ("over", straight alpha), except where `blend` applies. The result is
/// straight alpha in `depth`.
/// See [`crate::render_cpu`] for the reference.
pub struct StitchWarp<'a> {
    /// Blend the overlap instead of drawing the fixed photo over it.
    pub blend: Option<StitchBlend<'a>>,
    pub moving: &'a Arc<Pixels>,
    pub fixed: Option<&'a Arc<Pixels>>,
    pub hinv: [f64; 9],
    pub field: GridField<'a>,
    pub flow: Option<GridField<'a>>,
    pub quad_moving: Option<[[f32; 2]; 4]>,
    pub quad_fixed: Option<[[f32; 2]; 4]>,
    pub rect: Rect,
    pub depth: Depth,
}

/// A small 4-channel image on a grid: node (i, j) at `origin + (i, j)·cell`,
/// sampled bilinearly, clamped to the edge nodes.
#[derive(Clone, Copy)]
pub struct GridImage<'a> {
    pub origin: [f32; 2],
    pub cell: f32,
    pub w: u32,
    pub h: u32,
    pub d: &'a [[f32; 4]],
}

/// The overlap blend of [`StitchWarp`]: inside `rect`, where the fixed pixel
/// a and the warped moving pixel b are both opaque (alpha ≥ 0.99), the
/// output is, per channel, with `[wa, c, s, _] = weights(p)`,
/// `wr = s + (1 − c)·wa`, backgrounds `ba = max(bg_fixed(p), 1e-3)` and
/// `bb = max(bg_moving(p), 1e-3)`:
/// `(wr·ba + (1 − wr)·bb) · (wr·max(a/ba, 0) + (1 − wr)·max(b/bb, 0))`,
/// opaque. (wa: feathering toward the fixed photo; c: how much of the point
/// is in a region where the photos disagree; s: how much of that takes the
/// fixed photo.)
#[derive(Clone, Copy)]
pub struct StitchBlend<'a> {
    pub rect: Rect,
    pub bg_fixed: GridImage<'a>,
    pub bg_moving: GridImage<'a>,
    pub weights: GridImage<'a>,
}

/// Photo stitching's analysis of the overlap `warp.rect` (warp has the
/// fixed photo and no blend): per 2×2 block (half size, row-major,
/// ⌈w/2⌉ × ⌈h/2⌉), two words, the first for the fixed photo and the second
/// for the warped moving one: `avg | min << 8 | valid << 16`. For each pixel
/// of the block inside the rect, its reflectance is the darkest channel
/// divided by the background (`bg_fixed` / `bg_moving`, at least 1e-3),
/// clamped to 0..1, or 1 where the pixel isn't opaque (alpha < 0.99); avg
/// and min are their mean and minimum × 255 (truncated); valid is 1 when
/// every pixel of the block is opaque. See [`crate::analyze_cpu`].
pub struct StitchAnalyze<'a> {
    pub warp: StitchWarp<'a>,
    pub bg_fixed: GridImage<'a>,
    pub bg_moving: GridImage<'a>,
}

/// A GPU and the stitching shaders on it.
pub struct Stitcher {
    gpu: Arc<Gpu>,
    pipe: StitchPipe,
}

static STITCHER: OnceLock<Stitcher> = OnceLock::new();

/// Starts the GPU, if wgpu finds one that can run the shaders; [`crate::merge`]
/// uses it from then on. Returns its name. `WGPU_BACKEND`,
/// `WGPU_ADAPTER_NAME` and `WGPU_POWER_PREF` choose one.
pub fn init() -> Option<String> {
    if STITCHER.get().is_none() {
        STITCHER.set(Stitcher::new(Gpu::headless()?)?).ok();
    }
    get().map(|s| s.gpu.adapter().to_string())
}

pub(crate) fn get() -> Option<&'static Stitcher> {
    STITCHER.get()
}

impl Stitcher {
    pub fn new(gpu: Arc<Gpu>) -> Option<Stitcher> {
        let pipe = StitchPipe::new(&gpu.device, &gpu.queue, gpu.store().layout())?;
        Some(Stitcher { gpu, pipe })
    }

    /// Runs a [`StitchWarp`]; `None` when a photo is too large for a texture.
    pub fn warp(&self, job: &StitchWarp) -> Option<Pixels> {
        let textures = StitchPipe::textures(&mut self.gpu.store(), job)?;
        self.pipe.run(textures, job)
    }

    /// Runs a [`StitchAnalyze`]; `None` when a photo is too large for a texture.
    pub fn analyze(&self, job: &StitchAnalyze) -> Option<Vec<u32>> {
        let textures = StitchPipe::textures(&mut self.gpu.store(), &job.warp)?;
        self.pipe.run_analyze(textures, job)
    }
}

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
    crop: [i32; 4],
    bg_a: [f32; 4],
    bg_b: [f32; 4],
    wgt: [f32; 4],
    gsz: [i32; 4],
    misc: [i32; 4],
}

pub struct StitchPipe {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    warp: wgpu::ComputePipeline,
    analyze: wgpu::ComputePipeline,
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

fn image_data<'a>(g: Option<&GridImage<'a>>) -> &'a [u8] {
    match g {
        Some(g) if !g.d.is_empty() => bytemuck::cast_slice(g.d),
        _ => &[0u8; 16],
    }
}

/// Small grids (backgrounds, blend weights) for the uniforms.
fn image_params(g: Option<&GridImage>) -> ([f32; 4], [i32; 2]) {
    match g {
        Some(g) if !g.d.is_empty() => ([g.origin[0], g.origin[1], g.cell, 0.0], [g.w as i32, g.h as i32]),
        _ => ([0.0, 0.0, 1.0, 0.0], [1, 1]),
    }
}

/// A job's GPU inputs: uniforms (band fields filled per band) and buffers.
struct Inputs {
    base: Uniforms,
    buffers: [wgpu::Buffer; 5], // field, flow, bg_a, bg_b, weights
}

impl StitchPipe {
    /// `textures`: the store's layout for a photo texture (`textureLoad`).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, textures: &wgpu::BindGroupLayout) -> Option<StitchPipe> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 6 || limits.max_compute_invocations_per_workgroup < 256 {
            return None;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("imged stitch"),
            source: wgpu::ShaderSource::Wgsl(include_str!("stitch.wgsl").into()),
        });
        use wgpu::BufferBindingType as B;
        let ro = B::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged stitch"),
            entries: &[
                entry(0, B::Uniform),
                entry(1, ro),
                entry(2, ro),
                entry(3, B::Storage { read_only: false }),
                entry(4, ro),
                entry(5, ro),
                entry(6, ro),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("imged stitch"),
            bind_group_layouts: &[Some(textures), Some(textures), Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Some(StitchPipe {
            device: device.clone(),
            queue: queue.clone(),
            layout,
            warp: pipeline("warp"),
            analyze: pipeline("analyze"),
            limits,
            band_cap: AtomicU64::new(256 << 20),
            lock: Mutex::new(()),
        })
    }

    /// The bind groups of the photos' textures (uploading what isn't there
    /// yet): moving, fixed (the moving one again without a fixed photo).
    pub fn textures(store: &mut Store, job: &StitchWarp) -> Option<(wgpu::BindGroup, wgpu::BindGroup)> {
        if !store.upload(job.moving, None) {
            return None;
        }
        if let Some(f) = job.fixed {
            if !store.upload(f, None) {
                return None;
            }
        }
        let moving = store.get(key_of(job.moving))?.bind.clone();
        let fixed = match job.fixed {
            Some(f) => store.get(key_of(f))?.bind.clone(),
            None => moving.clone(),
        };
        Some((moving, fixed))
    }

    fn buffer(&self, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = (data.len() as u64).max(16).next_multiple_of(4);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut padded = data.to_vec();
        padded.resize(size as usize, 0);
        self.queue.write_buffer(&b, 0, &padded);
        b
    }

    fn fits(&self, bytes: usize) -> bool {
        let b = bytes as u64;
        b <= self.limits.max_storage_buffer_binding_size && b <= self.limits.max_buffer_size
    }

    /// Uniforms and buffers shared by both entry points.
    fn inputs(&self, job: &StitchWarp, bg: Option<(&GridImage, &GridImage)>) -> Option<Inputs> {
        let blend = job.blend.as_ref();
        let (bga, bgb) = match (bg, blend) {
            (Some((a, b)), _) => (Some(a), Some(b)),
            (None, Some(bl)) => (Some(&bl.bg_fixed), Some(&bl.bg_moving)),
            _ => (None, None),
        };
        let wgt = blend.map(|b| &b.weights);
        let data = [grid_data(Some(&job.field)), grid_data(job.flow.as_ref()), image_data(bga), image_data(bgb), image_data(wgt)];
        if !data.iter().all(|d| self.fits(d.len())) {
            return None;
        }
        let h = &job.hinv;
        let (qm01, qm23) = quad(job.quad_moving);
        let (qf01, qf23) = quad(job.quad_fixed);
        let flow = job.flow.as_ref();
        let (fw, fh) = job.fixed.map_or((0, 0), |f| (f.width() as i32, f.height() as i32));
        let (pa, sa) = image_params(bga);
        let (pb, sb) = image_params(bgb);
        let (pw, sw) = image_params(wgt);
        let crop = match (bg, blend) {
            (Some(_), _) => job.rect,
            (None, Some(bl)) => bl.rect,
            _ => Rect::default(),
        };
        let base = Uniforms {
            rect: [job.rect.x, job.rect.y, job.rect.w as i32, 0],
            sizes: [job.moving.width() as i32, job.moving.height() as i32, fw, fh],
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
            crop: [crop.x, crop.y, crop.w as i32, crop.h as i32],
            bg_a: pa,
            bg_b: pb,
            wgt: pw,
            gsz: [sa[0], sa[1], sb[0], sb[1]],
            misc: [sw[0], sw[1], blend.is_some() as i32, 0],
        };
        use wgpu::BufferUsages as BU;
        Some(Inputs { base, buffers: data.map(|d| self.buffer(d, BU::STORAGE)) })
    }

    /// Runs `pipeline` over `rows` output rows of `row` bytes each, in bands;
    /// `band` sets a band's uniforms (first row, row count) and its
    /// workgroup count across. Returns the bytes of all rows.
    fn bands(
        &self,
        pipeline: &wgpu::ComputePipeline,
        textures: &(wgpu::BindGroup, wgpu::BindGroup),
        inputs: &Inputs,
        rows: u32,
        row: u64,
        groups_x: u32,
        band: impl Fn(&mut Uniforms, u32, u32),
    ) -> Option<Vec<u8>> {
        use wgpu::BufferUsages as BU;
        let cap = self.limits.max_storage_buffer_binding_size.min(self.limits.max_buffer_size).min(self.band_cap.load(Ordering::Relaxed));
        let max_groups = self.limits.max_compute_workgroups_per_dimension;
        let per = (cap / row.max(1)).min(max_groups as u64 * 16).min(rows as u64) as u32;
        if per == 0 || groups_x > max_groups {
            return None;
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let size = (per as u64 * row).next_multiple_of(4).max(16);
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: BU::STORAGE | BU::COPY_SRC, mapped_at_creation: false });
        let read = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: BU::MAP_READ | BU::COPY_DST, mapped_at_creation: false });
        let mut bytes: Vec<u8> = Vec::with_capacity((row * rows as u64) as usize);
        let mut y = 0u32;
        while y < rows {
            let n = per.min(rows - y);
            let mut u = inputs.base;
            band(&mut u, y, n);
            let ubuf = self.buffer(bytemuck::bytes_of(&u), BU::UNIFORM);
            let b = &inputs.buffers;
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: b[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: dst.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: b[2].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: b[3].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: b[4].as_entire_binding() },
                ],
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut p = enc.begin_compute_pass(&Default::default());
                p.set_pipeline(pipeline);
                p.set_bind_group(0, &textures.0, &[]);
                p.set_bind_group(1, &textures.1, &[]);
                p.set_bind_group(2, &bind, &[]);
                p.dispatch_workgroups(groups_x, n.div_ceil(16), 1);
            }
            let len = n as u64 * row;
            let copy = len.next_multiple_of(4);
            enc.copy_buffer_to_buffer(&dst, 0, &read, 0, copy);
            self.queue.submit([enc.finish()]);
            let slice = read.slice(..copy);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).ok()?;
            bytes.extend_from_slice(&slice.get_mapped_range().ok()?[..len as usize]);
            read.unmap();
            y += n;
        }
        Some(bytes)
    }

    /// [`Stitcher::warp`], with `textures` from [`StitchPipe::textures`].
    pub fn run(&self, textures: (wgpu::BindGroup, wgpu::BindGroup), job: &StitchWarp) -> Option<Pixels> {
        let r = job.rect;
        if r.w == 0 || r.h == 0 {
            return None;
        }
        let inputs = self.inputs(job, None)?;
        let row = r.w as u64 * pixel_bytes(job.depth);
        let bytes = self.bands(&self.warp, &textures, &inputs, r.h, row, r.w.div_ceil(16), |u, y, n| {
            u.rect[1] = r.y + y as i32;
            u.rect[3] = n as i32;
        })?;
        let (width, height) = (r.w, r.h);
        Some(match job.depth {
            Depth::U8 => Pixels::U8(Buffer { width, height, data: bytes }),
            Depth::U16 => Pixels::U16(Buffer { width, height, data: bytemuck::pod_collect_to_vec(&bytes) }),
            Depth::F32 => Pixels::F32(Buffer { width, height, data: bytemuck::pod_collect_to_vec(&bytes) }),
        })
    }

    /// [`Stitcher::analyze`], with `textures` from [`StitchPipe::textures`].
    pub fn run_analyze(&self, textures: (wgpu::BindGroup, wgpu::BindGroup), job: &StitchAnalyze) -> Option<Vec<u32>> {
        let r = job.warp.rect;
        if r.w == 0 || r.h == 0 || job.warp.fixed.is_none() {
            return None;
        }
        let inputs = self.inputs(&job.warp, Some((&job.bg_fixed, &job.bg_moving)))?;
        let (hw, hh) = (r.w.div_ceil(2), r.h.div_ceil(2));
        let bytes = self.bands(&self.analyze, &textures, &inputs, hh, hw as u64 * 8, hw.div_ceil(16), |u, y, n| {
            u.misc[3] = y as i32;
            u.rect[3] = n as i32;
        })?;
        Some(bytemuck::pod_collect_to_vec(&bytes))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use imged_core::{Buffer, Channel, Depth, Pixels, Rect};
    use imged_gpu::Gpu;

    use super::{StitchAnalyze, StitchBlend, StitchWarp, Stitcher};
    use crate::{analyze_cpu, render_cpu, Blend, Field, Grid4, Homography, Mapping};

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

    fn grid(w: usize, h: usize, cell: f32, origin: [f32; 2], f: impl Fn(usize, usize) -> [f32; 4]) -> Grid4 {
        Grid4 { origin, cell, w, h, d: (0..w * h).map(|i| f(i % w, i / w)).collect() }
    }

    fn mapping() -> Mapping {
        let a = 0.2f64;
        let h = Homography([1.1 * a.cos(), -1.1 * a.sin(), 40.0, 1.1 * a.sin(), 1.1 * a.cos(), -25.0, 2e-4, -1e-4, 1.0]);
        Mapping {
            hinv: h.inverse().unwrap(),
            field: field(12, 10, 24.0, [-40.0, -30.0], 3.0),
            flow: Some(field(30, 20, 2.0, [60.0, 40.0], 1.5)),
            quad_fixed: Some([[5.0, 5.0], [290.0, 12.0], [280.0, 200.0], [10.0, 190.0]]),
            quad_moving: Some([[0.0, 0.0], [250.0, 0.0], [250.0, 180.0], [0.0, 180.0]]),
        }
    }

    fn backgrounds() -> (Grid4, Grid4) {
        let a = grid(40, 30, 4.0, [1.5, 1.5], |x, y| [0.5 + x as f32 * 0.01, 0.6, 0.4 + y as f32 * 0.01, 0.0]);
        let b = grid(40, 30, 4.0, [1.5, 1.5], |x, y| [0.55, 0.5 + (x + y) as f32 * 0.005, 0.45, 0.0]);
        (a, b)
    }

    fn gpu() -> Option<Stitcher> {
        Stitcher::new(Gpu::headless()?)
    }

    /// Pixels differing by more than a couple of 8-bit levels may only be a
    /// handful (f32 vs f64 math right at a quad edge or a pixel boundary).
    fn assert_close(got: &Pixels, want: &Pixels, what: &str) {
        assert_eq!((got.width(), got.height(), got.depth()), (want.width(), want.height(), want.depth()));
        let (mut bad, mut worst) = (0, 0.0f32);
        for y in 0..got.height() {
            for x in 0..got.width() {
                let (p, q) = (got.get(x, y), want.get(x, y));
                let d = (0..4).map(|c| (p[c] - q[c]).abs()).fold(0.0, f32::max);
                worst = worst.max(d);
                bad += (d > 2.5 / 255.0) as usize;
            }
        }
        assert!(bad <= (got.width() * got.height()) as usize / 2000, "{what}: {bad} pixels differ (worst {worst})");
    }

    /// The GPU warp matches `render_cpu` for every depth, with and without
    /// the fixed photo, the blend, fields, flow and quads, and across bands.
    #[test]
    fn gpu_stitch_warp_matches_cpu() {
        let Some(gpu) = gpu() else {
            eprintln!("no GPU with compute shaders: skipped");
            return;
        };
        let map = mapping();
        let plain = Mapping { flow: None, quad_fixed: None, quad_moving: None, ..map.clone() };
        let (bga, bgb) = backgrounds();
        let weights = grid(30, 25, 4.0, [-10.0, -6.0], |x, y| [(x as f32 / 29.0), ((x + y) % 7) as f32 / 6.0, ((y % 5) as f32 / 4.0) * 0.5, 0.0]);
        let blend = Blend { rect: Rect::new(-10, -6, 120, 100), bg_fixed: bga, bg_moving: bgb, weights };
        let rect = Rect::new(-37, -21, 341, 263);
        for depth in [Depth::U8, Depth::U16, Depth::F32] {
            let (fixed, moving) = match depth {
                Depth::U8 => (photo::<u8>(300, 210, 1), photo::<u8>(260, 190, 5)),
                Depth::U16 => (photo::<u16>(300, 210, 1), photo::<u16>(260, 190, 5)),
                Depth::F32 => (photo::<f32>(300, 210, 1), photo::<f32>(260, 190, 5)),
            };
            let cases = [(&map, true, None, 1u64 << 28), (&map, false, None, 60_000), (&plain, true, None, 50_000), (&map, true, Some(&blend), 70_000)];
            for (m, with_fixed, bl, cap) in cases {
                gpu.pipe.band_cap.store(cap, std::sync::atomic::Ordering::Relaxed);
                let job = StitchWarp {
                    blend: bl.map(|b: &Blend| StitchBlend {
                        rect: b.rect,
                        bg_fixed: b.bg_fixed.view(),
                        bg_moving: b.bg_moving.view(),
                        weights: b.weights.view(),
                    }),
                    moving: &moving,
                    fixed: with_fixed.then_some(&fixed),
                    hinv: m.hinv.0,
                    field: m.field.grid(),
                    flow: m.flow.as_ref().map(Field::grid),
                    quad_moving: m.quad_moving,
                    quad_fixed: m.quad_fixed,
                    rect,
                    depth,
                };
                let got = gpu.warp(&job).expect("GPU warp");
                let want = render_cpu(with_fixed.then_some(&*fixed), &moving, m, bl, rect, depth);
                assert_close(&got, &want, &format!("{depth:?} fixed={with_fixed} blend={} cap={cap}", bl.is_some()));
            }
        }
    }

    /// The GPU analysis matches `analyze_cpu` (bytes within a level or two).
    #[test]
    fn gpu_stitch_analyze_matches_cpu() {
        let Some(gpu) = gpu() else {
            eprintln!("no GPU with compute shaders: skipped");
            return;
        };
        let map = mapping();
        let (bga, bgb) = backgrounds();
        let (fixed, moving) = (photo::<u8>(300, 210, 1), photo::<u8>(260, 190, 5));
        let rect = Rect::new(3, -5, 157, 121); // odd size: partial blocks
        gpu.pipe.band_cap.store(2_000, std::sync::atomic::Ordering::Relaxed);
        let job = StitchAnalyze {
            warp: StitchWarp {
                blend: None,
                moving: &moving,
                fixed: Some(&fixed),
                hinv: map.hinv.0,
                field: map.field.grid(),
                flow: map.flow.as_ref().map(Field::grid),
                quad_moving: map.quad_moving,
                quad_fixed: map.quad_fixed,
                rect,
                depth: Depth::U8,
            },
            bg_fixed: bga.view(),
            bg_moving: bgb.view(),
        };
        let got = gpu.analyze(&job).expect("GPU analysis");
        let want = analyze_cpu(&fixed, &moving, &map, rect, &bga, &bgb);
        assert_eq!(got.len(), want.len());
        let mut bad = 0;
        for (g, w) in got.iter().zip(&want) {
            let byte = |v: u32, s: u32| ((v >> s) & 0xff) as i32;
            let close = (byte(*g, 0) - byte(*w, 0)).abs() <= 2 && (byte(*g, 8) - byte(*w, 8)).abs() <= 2;
            bad += (!close || (g >> 16) != (w >> 16)) as usize;
        }
        assert!(bad <= got.len() / 500, "{bad} of {} blocks differ", got.len());
    }
}
