//! imged's GPU side (wgpu), without any GUI code:
//!
//! - [`store`]: layer textures kept on the GPU, updated with only what
//!   changed, shared by everything that uses layers there.
//! - Proxies: small copies of layers made by halving them on the GPU
//!   ([`Gpu::proxy`]), and brought to the CPU with [`Gpu::read_proxy`].
//! - [`filters`]: convolution and resizing as compute shaders.
//! - [`stitch`]: photo stitching's warp (homography + correction fields) as
//!   a compute shader, reading the layers from the store.
//!
//! [`Gpu`] implements `imged_core::accel::Accelerator` (through
//! [`Gpu::register`]), so imged-core uses it when it is there and its own
//! CPU code otherwise. The GUI makes a [`Gpu`] from eframe's device
//! ([`Gpu::new`]); a program without a window asks for one with
//! [`Gpu::headless`].

pub mod filters;
pub mod stitch;
pub mod store;

use std::sync::{Arc, Mutex, MutexGuard};

use imged_core::accel::{Accelerator, AxisWeights, ImageData, ImageOut, StitchAnalyze, StitchWarp};
use imged_core::ops::convolve::Kernel;
use imged_core::ops::proxy::Proxy;
use imged_core::pixels::Changes;
use imged_core::Pixels;

/// Device features imged uses when the adapter has them: 16-bit textures
/// (16-bit layers stay 16-bit on the GPU) and filtering of 32-bit float
/// textures (hardware bilinear sampling of float layers and their proxies,
/// see [`Store::filterable`]). Pass them as `required_features` when
/// creating the device.
pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & (wgpu::Features::TEXTURE_FORMAT_16BIT_NORM | wgpu::Features::FLOAT32_FILTERABLE)
}

pub use store::{key_of, GpuProxy, LayerTex, Store};
pub use wgpu;

/// A wgpu device and what imged keeps on it.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    adapter: String,
    filters: Option<filters::Filters>,
    stitch: Option<stitch::StitchPipe>,
    store: Mutex<Store>,
}

impl Gpu {
    /// Uses an existing device (e.g. the window's; create it with
    /// [`wanted_features`] so 16-bit layers can stay 16-bit).
    pub fn new(adapter: &wgpu::Adapter, device: &wgpu::Device, queue: &wgpu::Queue) -> Arc<Gpu> {
        let info = adapter.get_info();
        let compute = adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS);
        let storage16 = compute
            && adapter
                .get_texture_format_features(wgpu::TextureFormat::Rgba16Unorm)
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING);
        let store = Store::new(device, queue, compute, storage16);
        Arc::new(Gpu {
            adapter: format!("{} ({:?})", info.name, info.backend),
            filters: filters::Filters::new(adapter, device, queue),
            stitch: if compute { stitch::StitchPipe::new(device, queue, store.layout()) } else { None },
            store: Mutex::new(store),
            device: device.clone(),
            queue: queue.clone(),
        })
    }

    /// Asks wgpu for a device without a window (for a CLI or tests).
    /// `WGPU_BACKEND`, `WGPU_ADAPTER_NAME` and `WGPU_POWER_PREF` choose it.
    pub fn headless() -> Option<Arc<Gpu>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(&instance, None)).ok()?;
        let desc = wgpu::DeviceDescriptor {
            label: Some("imged"),
            required_features: wanted_features(&adapter),
            required_limits: adapter.limits(),
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc)).ok()?;
        Some(Gpu::new(&adapter, &device, &queue))
    }

    /// Registers this GPU as imged-core's accelerator.
    pub fn register(self: &Arc<Self>) {
        imged_core::accel::register(Box::new(Accel(self.clone())));
    }

    /// The adapter's name and backend.
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    /// Whether convolution and resizing run here (needs compute shaders).
    pub fn has_filters(&self) -> bool {
        self.filters.is_some()
    }

    /// The layer textures (locked while the guard lives).
    pub fn store(&self) -> MutexGuard<'_, Store> {
        self.store.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A proxy of `px` on the GPU, at most `max_side` px on its longer side
    /// (see [`imged_core::ops::proxy`]). `pending`: what changed in `px` in
    /// place since it was last uploaded ([`imged_core::Layer::changes`]).
    /// `None` if `px` is too large for a texture.
    pub fn proxy(&self, px: &Arc<Pixels>, pending: Option<Changes>, max_side: u32) -> Option<GpuProxy> {
        self.store().proxy(px, pending, max_side)
    }

    /// Photo stitching's warp (see `imged_core::accel::StitchWarp`); `None`
    /// without compute shaders or when a layer is too large for a texture.
    pub fn stitch_warp(&self, job: &StitchWarp) -> Option<Pixels> {
        let pipe = self.stitch.as_ref()?;
        let textures = stitch::StitchPipe::textures(&mut self.store(), job)?;
        pipe.run(textures, job)
    }

    /// Photo stitching's overlap analysis (see `imged_core::accel::StitchAnalyze`).
    pub fn stitch_analyze(&self, job: &StitchAnalyze) -> Option<Vec<u32>> {
        let pipe = self.stitch.as_ref()?;
        let textures = stitch::StitchPipe::textures(&mut self.store(), &job.warp)?;
        pipe.run_analyze(textures, job)
    }

    /// Brings a proxy to the CPU in the layer's depth (8-bit, 16-bit or
    /// 32-bit float), straight alpha, without conversion. Waits for the GPU.
    pub fn read_proxy(&self, p: &GpuProxy) -> Option<Proxy> {
        self.store().read_proxy(p)
    }
}

/// [`Gpu`] as imged-core's accelerator.
pub struct Accel(pub Arc<Gpu>);

impl Accelerator for Accel {
    fn name(&self) -> String {
        if self.0.has_filters() {
            format!("GPU: {}", self.0.adapter)
        } else {
            format!("GPU: {} (no compute shaders: filters on the CPU)", self.0.adapter)
        }
    }

    fn convolve(&self, w: u32, h: u32, src: ImageData, k: &Kernel) -> Option<ImageOut> {
        self.0.filters.as_ref()?.convolve(w, h, src, k)
    }

    fn resize(&self, w: u32, h: u32, src: ImageData, horiz: &AxisWeights, vert: &AxisWeights) -> Option<ImageOut> {
        self.0.filters.as_ref()?.resize(w, h, src, horiz, vert)
    }

    fn proxy(&self, px: &Arc<Pixels>, pending: Option<Changes>, max_side: u32) -> Option<Proxy> {
        let p = self.0.proxy(px, pending, max_side)?;
        self.0.read_proxy(&p)
    }

    fn stitch_warp(&self, job: &StitchWarp) -> Option<Pixels> {
        self.0.stitch_warp(job)
    }

    fn stitch_analyze(&self, job: &StitchAnalyze) -> Option<Vec<u32>> {
        self.0.stitch_analyze(job)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use imged_core::ops::proxy::proxy_cpu;
    use imged_core::Buffer;

    fn layer<T: imged_core::Channel>(w: u32, h: u32) -> Arc<Pixels> {
        Arc::new(Pixels::from_buffer(Buffer::<T>::from_fn(w, h, |x, y| {
            let a = if (x / 7 + y / 5) % 3 == 0 { 0.0 } else { ((x * 3 + y) % 9) as f32 / 8.0 };
            [(x % 17) as f32 / 16.0, (y % 11) as f32 / 10.0, ((x ^ y) % 6) as f32 / 5.0, a]
        })))
    }

    fn paint(l: &mut imged_core::Layer, r: imged_core::Rect, c: [f32; 4]) {
        let px = l.pixels_mut_in(r);
        for y in r.y..r.bottom() {
            for x in r.x..r.right() {
                px.set(x as u32, y as u32, c);
            }
        }
    }

    fn max_diff(a: &Proxy, b: &Proxy) -> f32 {
        assert_eq!(a.pixels.depth(), b.pixels.depth(), "proxies keep the layer's depth");
        assert_eq!((a.pixels.width(), a.pixels.height()), (b.pixels.width(), b.pixels.height()));
        let mut worst = 0.0f32;
        for y in 0..a.pixels.height() {
            for x in 0..a.pixels.width() {
                let (p, q) = (a.pixels.get(x, y), b.pixels.get(x, y));
                // Compared premultiplied: colors of nearly transparent pixels don't matter.
                for k in 0..4 {
                    let d = if k == 3 { p[3] - q[3] } else { p[k] * p[3] - q[k] * q[3] };
                    worst = worst.max(d.abs());
                }
            }
        }
        worst
    }

    /// GPU proxies match the CPU's, at every depth, size and level count;
    /// they are reused until the layer changes, and follow edits.
    #[test]
    fn proxies_match_cpu() {
        let Some(gpu) = Gpu::headless() else {
            eprintln!("no GPU adapter; skipped");
            return;
        };
        let layers = [layer::<u8>(301, 157), layer::<u16>(64, 64), layer::<f32>(1000, 3)];
        for px in &layers {
            for max_side in [2048, 64, 37, 1] {
                let p = gpu.proxy(px, None, max_side).unwrap();
                let got = gpu.read_proxy(&p).unwrap();
                let want = proxy_cpu(px, max_side);
                assert_eq!(got.factor, want.factor);
                assert_eq!(p.format, gpu.store().proxy_format(px.depth()));
                let d = max_diff(&got, &want);
                // One 8-bit level; 16-bit rounding; float rounding.
                let tol = match px.depth() {
                    imged_core::Depth::U8 => 1.01 / 255.0,
                    imged_core::Depth::U16 => 2.0 / 65535.0,
                    imged_core::Depth::F32 => 1e-5,
                };
                assert!(d <= tol, "{:?} {}x{} at {max_side}: differs by {d}", px.depth(), px.width(), px.height());
            }
        }
        // Cached: asking again makes no new texture.
        let a = gpu.proxy(&layers[0], None, 64).unwrap();
        let b = gpu.proxy(&layers[0], None, 64).unwrap();
        assert_eq!(a.texture, b.texture);

        // An edit in place: the proxy is remade from the updated texture.
        let mut l = imged_core::Layer::new(1, "t", (*layers[0]).clone(), (0, 0));
        let before = gpu.store().uploaded;
        paint(&mut l, imged_core::Rect::new(10, 10, 20, 20), [1.0, 0.0, 0.0, 1.0]);
        let got = gpu.read_proxy(&gpu.proxy(&l.pixels, l.changes(), 64).unwrap()).unwrap();
        assert!(max_diff(&got, &proxy_cpu(&l.pixels, 64)) < 1.01 / 255.0);
        // (The layer was new to the GPU: one full upload.)
        assert_eq!(gpu.store().uploaded - before, 301 * 157);
        // A renderer takes the changes once it has uploaded them; until
        // then they add up (uploading them again is harmless).
        l.take_changes();
        let before = gpu.store().uploaded;
        paint(&mut l, imged_core::Rect::new(0, 0, 4, 4), [0.0, 1.0, 0.0, 1.0]);
        let got = gpu.read_proxy(&gpu.proxy(&l.pixels, l.changes(), 64).unwrap()).unwrap();
        assert!(max_diff(&got, &proxy_cpu(&l.pixels, 64)) < 1.01 / 255.0);
        assert_eq!(gpu.store().uploaded - before, 16, "only the edit is uploaded");

        // Through imged-core's hook.
        gpu.register();
        let p = l.proxy(64);
        assert!(max_diff(&p, &proxy_cpu(&l.pixels, 64)) < 1.01 / 255.0);
    }

    /// Without compute shaders, proxies are made on the CPU and uploaded,
    /// in the same formats.
    #[test]
    fn proxies_without_compute() {
        let Some(gpu) = Gpu::headless() else { return };
        let mut store = Store::new(&gpu.device, &gpu.queue, false, false);
        for px in [layer::<u8>(90, 70), layer::<u16>(90, 70), layer::<f32>(90, 70)] {
            let p = store.proxy(&px, None, 20).unwrap();
            assert_eq!(p.format, store.proxy_format(px.depth()));
            let got = store.read_proxy(&p).unwrap();
            let d = max_diff(&got, &proxy_cpu(&px, 20));
            assert!(d <= 1e-3, "{:?}: differs by {d}", px.depth());
        }
    }

    /// Textures of filterable formats come with a bind group for the
    /// hardware's bilinear sampling, and it blends.
    #[test]
    fn hardware_sampling() {
        let Some(gpu) = Gpu::headless() else { return };
        let f32ok = gpu.device.features().contains(wgpu::Features::FLOAT32_FILTERABLE);
        eprintln!("32-bit float filtering: {f32ok}");
        // A black and a white pixel; sampling halfway between them gives gray.
        let layers = [
            Pixels::U8(Buffer { width: 2, height: 1, data: vec![0, 0, 0, 255, 255, 255, 255, 255] }),
            Pixels::U16(Buffer { width: 2, height: 1, data: vec![0, 0, 0, 65535, 65535, 65535, 65535, 65535] }),
            Pixels::F32(Buffer { width: 2, height: 1, data: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0] }),
        ];
        let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var t: texture_2d<f32>;
                 @group(0) @binding(1) var s: sampler;
                 @group(1) @binding(0) var<storage, read_write> out: vec4<f32>;
                 @compute @workgroup_size(1) fn main() { out = textureSampleLevel(t, s, vec2<f32>(0.5, 0.5), 0.0); }"
                    .into(),
            ),
        });
        let out_layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let store = gpu.store();
        let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(store.sampled_layout()), Some(&out_layout)],
            immediate_size: 0,
        });
        let pipe = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        drop(store);
        for px in layers {
            let px = Arc::new(px);
            let mut store = gpu.store();
            assert!(store.upload(&px, None));
            let filterable = store.filterable(px.depth());
            assert_eq!(filterable, px.depth() != imged_core::Depth::F32 || f32ok);
            let t = store.get(key_of(&px)).unwrap();
            assert_eq!(t.sampled.is_some(), filterable);
            let Some(sampled) = t.sampled.clone() else { continue };
            // A proxy of a filterable layer can be sampled too.
            assert!(store.proxy(&px, None, 1).unwrap().sampled.is_some());
            drop(store);
            let out = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let out_bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &out_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
            });
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut c = enc.begin_compute_pass(&Default::default());
                c.set_pipeline(&pipe);
                c.set_bind_group(0, &sampled, &[]);
                c.set_bind_group(1, &out_bind, &[]);
                c.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out, 0, &read, 0, 16);
            gpu.queue.submit([enc.finish()]);
            read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
            let v: Vec<f32> = bytemuck::pod_collect_to_vec(&read.slice(..).get_mapped_range().unwrap());
            assert!((v[0] - 0.5).abs() < 0.01 && (v[3] - 1.0).abs() < 0.01, "{:?}: sampled {v:?}", px.depth());
        }
    }

    /// Full-size textures have the layer's depth and keep its values
    /// exactly (HDR floats included).
    #[test]
    fn layer_textures_keep_the_depth() {
        let Some(gpu) = Gpu::headless() else { return };
        let layers = [
            Pixels::U8(Buffer { width: 2, height: 1, data: vec![0, 1, 128, 255, 7, 8, 9, 10] }),
            Pixels::U16(Buffer { width: 2, height: 1, data: vec![0, 1, 32769, 65535, 7, 8, 9, 10] }),
            Pixels::F32(Buffer { width: 2, height: 1, data: vec![1.000_123, 7.5, -0.25, 1.0, 0.1, 0.2, 0.3, 0.4] }),
        ];
        let norm16 = gpu.device.features().contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
        eprintln!("16-bit textures: {norm16}");
        for px in layers {
            let px = Arc::new(px);
            let mut store = gpu.store();
            assert!(store.upload(&px, None));
            let t = store.get(key_of(&px)).unwrap();
            let want = match px.depth() {
                imged_core::Depth::U8 => wgpu::TextureFormat::Rgba8Unorm,
                imged_core::Depth::U16 if norm16 => wgpu::TextureFormat::Rgba16Unorm,
                _ => wgpu::TextureFormat::Rgba32Float,
            };
            assert_eq!(t.format, want);
            let back = store.read(&t.texture.clone(), (2, 1)).unwrap();
            let same = match &*px {
                Pixels::U8(b) => back == b.data,
                Pixels::U16(b) if norm16 => back == bytemuck::cast_slice::<u16, u8>(&b.data),
                Pixels::U16(b) => bytemuck::pod_collect_to_vec::<u8, f32>(&back).iter().zip(&b.data).all(|(f, v)| (f * 65535.0).round() as u16 == *v),
                Pixels::F32(b) => back == bytemuck::cast_slice::<f32, u8>(&b.data),
            };
            assert!(same, "{:?} layer changed on the GPU", px.depth());
        }
    }
}
