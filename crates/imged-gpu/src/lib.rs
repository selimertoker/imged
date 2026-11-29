//! imged's GPU side (wgpu), without any GUI code:
//!
//! - [`store`]: layer textures kept on the GPU, updated with only what
//!   changed, shared by everything that uses layers there.
//! - Proxies: small copies of layers made by halving them on the GPU
//!   ([`Gpu::proxy`]), and brought to the CPU with [`Gpu::read_proxy`].
//! - [`filters`]: convolution and resizing as compute shaders.
//!
//! [`Gpu`] implements `imged_core::accel::Accelerator` (through
//! [`Gpu::register`]), so imged-core uses it when it is there and its own
//! CPU code otherwise. The GUI makes a [`Gpu`] from eframe's device
//! ([`Gpu::new`]); a program without a window asks for one with
//! [`Gpu::headless`].

pub mod filters;
pub mod store;

use std::sync::{Arc, Mutex, MutexGuard};

use imged_core::accel::{Accelerator, AxisWeights, ImageData, ImageOut};
use imged_core::ops::convolve::Kernel;
use imged_core::ops::proxy::{unpremultiply, Proxy};
use imged_core::pixels::Changes;
use imged_core::{Buffer, Pixels};

pub use store::{key_of, GpuProxy, LayerTex, Store, PROXY_FORMAT};
pub use wgpu;

/// A wgpu device and what imged keeps on it.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    adapter: String,
    filters: Option<filters::Filters>,
    store: Mutex<Store>,
}

impl Gpu {
    /// Uses an existing device (e.g. the window's).
    pub fn new(adapter: &wgpu::Adapter, device: &wgpu::Device, queue: &wgpu::Queue) -> Arc<Gpu> {
        let info = adapter.get_info();
        Arc::new(Gpu {
            adapter: format!("{} ({:?})", info.name, info.backend),
            filters: filters::Filters::new(adapter, device, queue),
            store: Mutex::new(Store::new(device, queue)),
            device: device.clone(),
            queue: queue.clone(),
        })
    }

    /// Asks wgpu for a device without a window (for a CLI or tests).
    /// `WGPU_BACKEND`, `WGPU_ADAPTER_NAME` and `WGPU_POWER_PREF` choose it.
    pub fn headless() -> Option<Arc<Gpu>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(&instance, None)).ok()?;
        let desc = wgpu::DeviceDescriptor { label: Some("imged"), required_limits: adapter.limits(), ..Default::default() };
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

    /// Brings a proxy to the CPU: `F32` pixels, straight alpha. Waits for
    /// the GPU.
    pub fn read_proxy(&self, p: &GpuProxy) -> Option<Proxy> {
        let (w, h) = p.size;
        let row = (w * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("imged proxy readback"),
            size: row as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            p.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).ok()?;
        let bytes = slice.get_mapped_range().ok()?;
        let mut data = Vec::with_capacity(w as usize * h as usize * 4);
        for y in 0..h as usize {
            let line: &[half::f16] = bytemuck::cast_slice(&bytes[y * row as usize..y * row as usize + w as usize * 8]);
            for px in line.chunks_exact(4) {
                data.extend(unpremultiply([px[0].to_f32(), px[1].to_f32(), px[2].to_f32(), px[3].to_f32()]));
            }
        }
        drop(bytes);
        buf.unmap();
        Some(Proxy { pixels: Pixels::F32(Buffer { width: w, height: h, data }), factor: p.factor })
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use imged_core::ops::proxy::proxy_cpu;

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
        let (Pixels::F32(a), Pixels::F32(b)) = (&a.pixels, &b.pixels) else { panic!("proxies are F32") };
        assert_eq!((a.width, a.height), (b.width, b.height));
        // Compared premultiplied: colors of nearly transparent pixels don't matter.
        a.data
            .chunks(4)
            .zip(b.data.chunks(4))
            .flat_map(|(p, q)| (0..4).map(move |k| if k == 3 { (p[3] - q[3]).abs() } else { (p[k] * p[3] - q[k] * q[3]).abs() }))
            .fold(0.0, f32::max)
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
                let d = max_diff(&got, &want);
                assert!(d < 2e-3, "{:?} {}x{} at {max_side}: differs by {d}", px.depth(), px.width(), px.height());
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
        assert!(max_diff(&got, &proxy_cpu(&l.pixels, 64)) < 2e-3);
        // (The layer was new to the GPU: one full upload.)
        assert_eq!(gpu.store().uploaded - before, 301 * 157);
        // A renderer takes the changes once it has uploaded them; until
        // then they add up (uploading them again is harmless).
        l.take_changes();
        let before = gpu.store().uploaded;
        paint(&mut l, imged_core::Rect::new(0, 0, 4, 4), [0.0, 1.0, 0.0, 1.0]);
        let got = gpu.read_proxy(&gpu.proxy(&l.pixels, l.changes(), 64).unwrap()).unwrap();
        assert!(max_diff(&got, &proxy_cpu(&l.pixels, 64)) < 2e-3);
        assert_eq!(gpu.store().uploaded - before, 16, "only the edit is uploaded");

        // Through imged-core's hook.
        gpu.register();
        let p = l.proxy(64);
        assert!(max_diff(&p, &proxy_cpu(&l.pixels, 64)) < 2e-3);
    }

    /// Full-size textures keep float values exactly (HDR included).
    #[test]
    fn float_layers_are_full_precision() {
        let Some(gpu) = Gpu::headless() else { return };
        let px = Arc::new(Pixels::F32(Buffer { width: 2, height: 1, data: vec![1.000_123, 7.5, -0.25, 1.0, 0.1, 0.2, 0.3, 0.4] }));
        let mut store = gpu.store();
        assert!(store.upload(&px, None));
        let t = store.get(key_of(&px)).unwrap();
        assert_eq!(t.format, wgpu::TextureFormat::Rgba32Float);
        let tex = t.texture.clone();
        drop(store);
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None } },
            wgpu::Extent3d { width: 2, height: 1, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
        let back: Vec<f32> = bytemuck::pod_collect_to_vec(&buf.slice(..).get_mapped_range().unwrap()[..32]);
        let Pixels::F32(b) = &*px else { unreachable!() };
        assert_eq!(back, b.data);
    }
}
