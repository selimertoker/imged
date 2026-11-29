//! Layer textures, kept on the GPU between uses and shared by everything
//! that draws or computes with layers (the GUI's canvas renderer, proxies,
//! a future CLI).
//!
//! Textures are keyed by their pixel buffer (`Arc<Pixels>`). Edits upload
//! only what changed ([`Changes`]); a buffer that moved or was copied (copy
//! on write) reuses or duplicates the old texture on the GPU.
//!
//! Textures have the layer's own depth: 8-bit layers are `Rgba8Unorm`,
//! 16-bit layers `Rgba16Unorm` and float layers `Rgba32Float`, and so do
//! proxies (small copies, straight alpha).
//!
//! Every texture has a bind group for `textureLoad` (exact pixels) and,
//! where the format can be filtered, one with a linear sampler for
//! `textureSample` (the hardware's bilinear blending). 8 and 16-bit formats
//! can always be filtered; `Rgba32Float` only with wgpu's
//! `FLOAT32_FILTERABLE` feature ([`Store::filterable`]).
//!
//! Proxies are computed by compute shaders, with full-precision float
//! levels. Devices without compute shaders get proxies made on the CPU
//! (the same computation) and uploaded.
//!
//! `Rgba16Unorm` needs wgpu's `TEXTURE_FORMAT_16BIT_NORM` feature (Vulkan,
//! Metal, DX12 and desktop OpenGL have it; request it when creating the
//! device, see [`crate::wanted_features`]). Without it, 16-bit layers and
//! their proxies use `Rgba32Float`, which holds every 16-bit value exactly.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use imged_core::ops::proxy::proxy_size;
use imged_core::pixels::Changes;
use imged_core::{Buffer, Depth, Pixels, Rect};

/// The texture key of a pixel buffer.
pub fn key_of(px: &Arc<Pixels>) -> usize {
    Arc::as_ptr(px) as usize
}

/// The intermediate proxy levels (premultiplied, full precision).
const LEVEL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// The compute pipelines that make proxies.
struct ProxyPipes {
    /// `cs_down` parameters: premultiply and halve, premultiply and copy, halve.
    params: [wgpu::BindGroup; 3],
    /// Halving into a float level: pipeline, layout of (source, target).
    down: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    /// Back to straight alpha, per proxy format.
    finals: HashMap<wgpu::TextureFormat, (wgpu::ComputePipeline, wgpu::BindGroupLayout)>,
}

fn bytes_per_pixel(f: wgpu::TextureFormat) -> u64 {
    f.block_copy_size(None).unwrap_or(16) as u64
}

/// A layer (or preview) on the GPU, straight alpha.
pub struct LayerTex {
    pixels: Weak<Pixels>,
    pub texture: wgpu::Texture,
    /// The texture bound with [`Store::layout`] (`textureLoad`).
    pub bind: wgpu::BindGroup,
    /// The texture and a linear sampler, bound with
    /// [`Store::sampled_layout`] (`textureSample`); `None` when the format
    /// can't be filtered on this device.
    pub sampled: Option<wgpu::BindGroup>,
    pub size: (u32, u32),
    pub format: wgpu::TextureFormat,
    /// The layer's depth.
    pub depth: Depth,
    /// Proxies made from it since it last changed.
    proxies: Vec<GpuProxy>,
}

impl LayerTex {
    fn bytes(&self) -> u64 {
        self.size.0 as u64 * self.size.1 as u64 * bytes_per_pixel(self.format) + self.proxies.iter().map(GpuProxy::bytes).sum::<u64>()
    }
}

/// A proxy on the GPU (see [`imged_core::ops::proxy`]), straight alpha, in
/// [`Store::proxy_format`] for the layer's depth. Bring it to the CPU with
/// [`crate::Gpu::read_proxy`].
#[derive(Clone)]
pub struct GpuProxy {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    /// Bound with [`Store::layout`] (`textureLoad`).
    pub bind: wgpu::BindGroup,
    /// Bound with a linear sampler ([`Store::sampled_layout`]), when the
    /// format can be filtered on this device.
    pub sampled: Option<wgpu::BindGroup>,
    pub size: (u32, u32),
    pub format: wgpu::TextureFormat,
    /// The layer's depth (the depth it comes back to the CPU in).
    pub depth: Depth,
    /// Layer pixels per proxy pixel along each axis.
    pub factor: u32,
    max_side: u32,
}

impl GpuProxy {
    pub fn bytes(&self) -> u64 {
        self.size.0 as u64 * self.size.1 as u64 * bytes_per_pixel(self.format)
    }
}

pub struct Store {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    sampled_layout: wgpu::BindGroupLayout,
    linear: wgpu::Sampler,
    /// `Rgba32Float` textures can be filtered.
    float32_filterable: bool,
    /// `None` without compute shaders (proxies are made on the CPU).
    proxy: Option<ProxyPipes>,
    /// `Rgba16Unorm` textures are available.
    norm16: bool,
    max_dim: u32,
    layers: HashMap<usize, LayerTex>,
    /// Pixels uploaded so far (to check that edits upload only changes).
    pub uploaded: u64,
}

impl Store {
    /// `compute`: the device runs compute shaders; `storage16`: they can
    /// write `Rgba16Unorm` textures.
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, compute: bool, storage16: bool) -> Store {
        let norm16 = device.features().contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged layer texture"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    // Rgba32Float can't be filtered: shaders use textureLoad.
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let sampled_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged sampled texture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("imged linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let proxy = compute.then(|| ProxyPipes::new(device, queue, norm16 && storage16));
        Store {
            sampled_layout,
            linear,
            float32_filterable: device.features().contains(wgpu::Features::FLOAT32_FILTERABLE),
            proxy,
            norm16,
            max_dim: device.limits().max_texture_dimension_2d,
            device: device.clone(),
            queue: queue.clone(),
            layout,
            layers: HashMap::new(),
            uploaded: 0,
        }
    }

    /// The bind group layout of [`LayerTex::bind`]: one texture at binding 0,
    /// read with `textureLoad` (fragment and compute shaders).
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The bind group layout of the `sampled` bind groups: the texture at
    /// binding 0 (filterable float) and a linear, clamp-to-edge sampler at
    /// binding 1.
    pub fn sampled_layout(&self) -> &wgpu::BindGroupLayout {
        &self.sampled_layout
    }

    /// Whether layer textures and proxies of a depth can be read with the
    /// hardware's bilinear filtering (`textureSample`). 8 and 16-bit: always;
    /// float: when the device has `FLOAT32_FILTERABLE`. Work that needs it
    /// can fall back to the CPU otherwise.
    pub fn filterable(&self, d: Depth) -> bool {
        self.format_filterable(self.layer_format(d)) && self.format_filterable(self.proxy_format(d))
    }

    fn format_filterable(&self, f: wgpu::TextureFormat) -> bool {
        f != wgpu::TextureFormat::Rgba32Float || self.float32_filterable
    }

    /// The `sampled` bind group of a texture, if its format can be filtered.
    fn sampled_bind(&self, view: &wgpu::TextureView, format: wgpu::TextureFormat) -> Option<wgpu::BindGroup> {
        self.format_filterable(format).then(|| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.sampled_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear) },
                ],
            })
        })
    }

    /// A proxy of a texture written in `format`.
    fn finish_proxy(&self, texture: wgpu::Texture, depth: Depth, factor: u32, max_side: u32) -> GpuProxy {
        let view = texture.create_view(&Default::default());
        let format = texture.format();
        GpuProxy {
            bind: self.bind(&view),
            sampled: self.sampled_bind(&view, format),
            size: (texture.width(), texture.height()),
            texture,
            view,
            format,
            depth,
            factor,
            max_side,
        }
    }

    /// The texture format of full-size layers of a depth.
    pub fn layer_format(&self, d: Depth) -> wgpu::TextureFormat {
        match d {
            Depth::U8 => wgpu::TextureFormat::Rgba8Unorm,
            Depth::U16 if self.norm16 => wgpu::TextureFormat::Rgba16Unorm,
            _ => wgpu::TextureFormat::Rgba32Float,
        }
    }

    /// The texture format of proxies of layers of a depth.
    pub fn proxy_format(&self, d: Depth) -> wgpu::TextureFormat {
        match d {
            Depth::U8 => wgpu::TextureFormat::Rgba8Unorm,
            Depth::U16 if self.norm16 && self.proxy.as_ref().is_none_or(|p| p.finals.contains_key(&wgpu::TextureFormat::Rgba16Unorm)) => {
                wgpu::TextureFormat::Rgba16Unorm
            }
            _ => wgpu::TextureFormat::Rgba32Float,
        }
    }

    /// The largest texture side the device allows.
    pub fn max_dim(&self) -> u32 {
        self.max_dim
    }

    /// Whether `px` fits in a texture.
    pub fn fits(&self, px: &Pixels) -> bool {
        px.width() <= self.max_dim && px.height() <= self.max_dim
    }

    /// The texture of a buffer, if uploaded.
    pub fn get(&self, key: usize) -> Option<&LayerTex> {
        self.layers.get(&key)
    }

    /// Binds a texture view with [`Store::layout`].
    pub fn bind(&self, view: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }],
        })
    }

    /// Forgets every texture (everything is uploaded again when used).
    pub fn clear(&mut self) {
        self.layers.clear();
    }

    /// Frees the textures of buffers not in `keep`.
    pub fn retain(&mut self, keep: &HashSet<usize>) {
        self.layers.retain(|k, _| keep.contains(k));
    }

    /// GPU memory held by the layer textures and their proxies.
    pub fn bytes(&self) -> u64 {
        self.layers.values().map(LayerTex::bytes).sum()
    }

    fn texture(&self, label: &str, size: (u32, u32), format: wgpu::TextureFormat, target: bool) -> wgpu::Texture {
        // Written by a compute shader, or uploaded to.
        let write = if target { wgpu::TextureUsages::STORAGE_BINDING } else { wgpu::TextureUsages::COPY_DST };
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | write;
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    /// Uploads `r` (layer coordinates) of `px` into `tex`.
    fn write(&mut self, tex: &wgpu::Texture, px: &Pixels, r: Rect) {
        let r = r.intersect(&px.rect());
        if r.is_empty() {
            return;
        }
        self.uploaded += r.area();
        let w = px.width() as usize;
        let at = |y: i32| wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d { x: r.x as u32, y: y as u32, z: 0 },
            aspect: wgpu::TextureAspect::All,
        };
        let full = |rows: i32| wgpu::Extent3d { width: r.w, height: rows as u32, depth_or_array_layers: 1 };
        match px {
            Pixels::U8(b) => {
                let start = (r.y as usize * w + r.x as usize) * 4;
                let layout = wgpu::TexelCopyBufferLayout { offset: start as u64, bytes_per_row: Some(w as u32 * 4), rows_per_image: None };
                self.queue.write_texture(at(r.y), &b.data, layout, full(r.h as i32));
            }
            Pixels::F32(b) => {
                let start = (r.y as usize * w + r.x as usize) * 16;
                let layout = wgpu::TexelCopyBufferLayout { offset: start as u64, bytes_per_row: Some(w as u32 * 16), rows_per_image: None };
                self.queue.write_texture(at(r.y), bytemuck::cast_slice(&b.data), layout, full(r.h as i32));
            }
            Pixels::U16(b) if tex.format() == wgpu::TextureFormat::Rgba16Unorm => {
                let start = (r.y as usize * w + r.x as usize) * 8;
                let layout = wgpu::TexelCopyBufferLayout { offset: start as u64, bytes_per_row: Some(w as u32 * 8), rows_per_image: None };
                self.queue.write_texture(at(r.y), bytemuck::cast_slice(&b.data), layout, full(r.h as i32));
            }
            Pixels::U16(b) => {
                // No 16-bit textures: converted to floats a band of rows at a
                // time (bounded memory).
                let band = (1 << 20) / r.w.max(1) as i32 + 1;
                let mut y = r.y;
                while y < r.bottom() {
                    let rows = band.min(r.bottom() - y);
                    let mut data: Vec<f32> = Vec::with_capacity(r.w as usize * rows as usize * 4);
                    for row in y..y + rows {
                        let i = (row as usize * w + r.x as usize) * 4;
                        data.extend(b.data[i..i + r.w as usize * 4].iter().map(|v| *v as f32 / 65535.0));
                    }
                    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r.w * 16), rows_per_image: None };
                    self.queue.write_texture(at(y), bytemuck::cast_slice(&data), layout, full(rows));
                    y += rows;
                }
            }
        }
    }

    fn insert(&mut self, px: &Arc<Pixels>, texture: wgpu::Texture) {
        let view = texture.create_view(&Default::default());
        let bind = self.bind(&view);
        let sampled = self.sampled_bind(&view, texture.format());
        let t = LayerTex {
            pixels: Arc::downgrade(px),
            texture,
            bind,
            sampled,
            size: (px.width(), px.height()),
            format: self.layer_format(px.depth()),
            depth: px.depth(),
            proxies: Vec::new(),
        };
        self.layers.insert(key_of(px), t);
    }

    /// Makes sure `px` is on the GPU and up to date, given what changed in
    /// it since it was last uploaded (applying the same changes twice is
    /// harmless). Returns false if it is too large for a texture.
    pub fn upload(&mut self, px: &Arc<Pixels>, changes: Option<Changes>) -> bool {
        if !self.fits(px) {
            return false;
        }
        let key = key_of(px);
        let size = (px.width(), px.height());
        let format = self.layer_format(px.depth());
        let fits = |t: &LayerTex| t.size == size && t.format == format;
        let current = self.layers.get(&key).is_some_and(|t| fits(t) && t.pixels.upgrade().is_some_and(|p| Arc::ptr_eq(&p, px)));
        if current {
            if let Some(c) = changes.filter(|c| !c.area.is_empty()) {
                let t = self.layers.get_mut(&key).unwrap();
                t.proxies.clear();
                let tex = t.texture.clone();
                self.write(&tex, px, c.area);
            }
            return true;
        }
        // A buffer that moved or was copied from one already on the GPU.
        let from = changes.and_then(|c| c.from).filter(|f| *f != key && self.layers.get(f).is_some_and(fits));
        if let (Some(from), Some(c)) = (from, changes) {
            if self.layers[&from].pixels.strong_count() == 0 {
                // The old buffer is gone (it moved): the texture is ours now.
                let mut t = self.layers.remove(&from).unwrap();
                t.pixels = Arc::downgrade(px);
                t.proxies.clear();
                self.layers.insert(key, t);
            } else {
                let tex = self.texture("imged layer", size, format, false);
                let mut enc = self.device.create_command_encoder(&Default::default());
                enc.copy_texture_to_texture(
                    self.layers[&from].texture.as_image_copy(),
                    tex.as_image_copy(),
                    wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                );
                // Before the upload below (queued writes run before the next submit).
                self.queue.submit([enc.finish()]);
                self.insert(px, tex);
            }
            let tex = self.layers[&key].texture.clone();
            self.write(&tex, px, c.area);
            return true;
        }
        let tex = self.texture("imged layer", size, format, false);
        self.write(&tex, px, px.rect());
        self.insert(px, tex);
        true
    }

    /// A proxy of `px` at most `max_side` px on its longer side (uploading
    /// `px` first if needed; `pending` as for [`Store::upload`]). Proxies
    /// are kept until the layer changes.
    pub fn proxy(&mut self, px: &Arc<Pixels>, pending: Option<Changes>, max_side: u32) -> Option<GpuProxy> {
        if !self.upload(px, pending) {
            return None;
        }
        let key = key_of(px);
        let max_side = max_side.max(1);
        if let Some(p) = self.layers[&key].proxies.iter().find(|p| p.max_side == max_side) {
            return Some(p.clone());
        }
        let t = &self.layers[&key];
        let p = match &self.proxy {
            Some(pipes) => self.make_proxy(pipes, &t.texture, t.depth, max_side),
            None => self.upload_proxy(px, max_side),
        };
        self.layers.get_mut(&key).unwrap().proxies.push(p.clone());
        Some(p)
    }

    /// Halves a texture level by level until it fits `max_side`
    /// (premultiplied, in floats), then writes the last level back in
    /// straight alpha in the proxy format for `depth`.
    fn make_proxy(&self, pipes: &ProxyPipes, src: &wgpu::Texture, depth: Depth, max_side: u32) -> GpuProxy {
        let mut size = (src.width(), src.height());
        let (factor, _) = proxy_size(size.0, size.1, max_side);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("imged proxy") });
        let mut level = src.clone();
        let mut f = factor;
        let mut first = true;
        loop {
            let halve = f > 1;
            let params = match (first, halve) {
                (true, true) => &pipes.params[0],
                (true, false) => &pipes.params[1],
                _ => &pipes.params[2],
            };
            if halve {
                size = (size.0.div_ceil(2), size.1.div_ceil(2));
                f /= 2;
            }
            let next = self.texture("imged proxy level", size, LEVEL_FORMAT, true);
            self.run(&mut enc, &pipes.down, params, &level, &next);
            level = next;
            first = false;
            if f <= 1 {
                break;
            }
        }
        let format = self.proxy_format(depth);
        let texture = self.texture("imged proxy", size, format, true);
        self.run(&mut enc, &pipes.finals[&format], &pipes.params[1], &level, &texture);
        self.queue.submit([enc.finish()]);
        self.finish_proxy(texture, depth, factor, max_side)
    }

    /// One compute pass of a proxy pipeline over `dst`.
    fn run(
        &self,
        enc: &mut wgpu::CommandEncoder,
        (pipe, layout): &(wgpu::ComputePipeline, wgpu::BindGroupLayout),
        params: &wgpu::BindGroup,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
    ) {
        let (sv, dv) = (src.create_view(&Default::default()), dst.create_view(&Default::default()));
        let io = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&sv) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dv) },
            ],
        });
        let mut c = enc.begin_compute_pass(&Default::default());
        c.set_pipeline(pipe);
        c.set_bind_group(0, params, &[]);
        c.set_bind_group(1, &io, &[]);
        c.dispatch_workgroups(dst.width().div_ceil(8), dst.height().div_ceil(8), 1);
    }

    /// Without compute shaders: the proxy made on the CPU, uploaded.
    fn upload_proxy(&self, px: &Pixels, max_side: u32) -> GpuProxy {
        let p = imged_core::ops::proxy::proxy_cpu(px, max_side);
        let size = (p.pixels.width(), p.pixels.height());
        let (depth, format) = (px.depth(), self.proxy_format(px.depth()));
        let bytes: Vec<u8> = match (&p.pixels, format) {
            (Pixels::U8(b), _) => b.data.clone(),
            (Pixels::U16(b), wgpu::TextureFormat::Rgba16Unorm) => bytemuck::cast_slice(&b.data).to_vec(),
            (Pixels::U16(b), _) => bytemuck::cast_slice(&b.data.iter().map(|v| *v as f32 / 65535.0).collect::<Vec<f32>>()).to_vec(),
            (Pixels::F32(b), _) => bytemuck::cast_slice(&b.data).to_vec(),
        };
        let texture = self.texture("imged proxy", size, format, false);
        self.queue.write_texture(
            texture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size.0 * bytes_per_pixel(format) as u32), rows_per_image: None },
            wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        );
        self.finish_proxy(texture, depth, p.factor, max_side.max(1))
    }

    /// Reads a texture back to the CPU (waits for the GPU).
    pub(crate) fn read(&self, tex: &wgpu::Texture, size: (u32, u32)) -> Option<Vec<u8>> {
        let (w, h) = size;
        let bpp = bytes_per_pixel(tex.format()) as u32;
        let row = (w * bpp).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("imged readback"),
            size: row as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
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
        let mut out = Vec::with_capacity((w * bpp * h) as usize);
        for y in 0..h as usize {
            out.extend_from_slice(&bytes[y * row as usize..y * row as usize + (w * bpp) as usize]);
        }
        drop(bytes);
        buf.unmap();
        Some(out)
    }

    /// Brings a proxy to the CPU, in the layer's depth (straight alpha).
    pub fn read_proxy(&self, p: &GpuProxy) -> Option<imged_core::ops::proxy::Proxy> {
        let bytes = self.read(&p.texture, p.size)?;
        let (width, height) = p.size;
        let pixels = match (p.depth, p.format) {
            (Depth::U8, _) => Pixels::U8(Buffer { width, height, data: bytes }),
            (Depth::U16, wgpu::TextureFormat::Rgba16Unorm) => Pixels::U16(Buffer { width, height, data: bytemuck::pod_collect_to_vec(&bytes) }),
            (Depth::U16, _) => {
                let f: Vec<f32> = bytemuck::pod_collect_to_vec(&bytes);
                Pixels::U16(Buffer { width, height, data: f.iter().map(|v| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).collect() })
            }
            (Depth::F32, _) => Pixels::F32(Buffer { width, height, data: bytemuck::pod_collect_to_vec(&bytes) }),
        };
        Some(imged_core::ops::proxy::Proxy { pixels, factor: p.factor })
    }
}

impl ProxyPipes {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, norm16: bool) -> ProxyPipes {
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged proxy params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let param = |premultiply: f32, factor: f32| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("imged proxy params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, bytemuck::cast_slice(&[premultiply, factor, 0.0, 0.0]));
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &params_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
            })
        };
        // One shader per target format (storage textures name their format).
        let pipeline = |format: wgpu::TextureFormat, entry: &str| {
            let (name, clamp) = match format {
                wgpu::TextureFormat::Rgba8Unorm => ("rgba8unorm", true),
                wgpu::TextureFormat::Rgba16Unorm => ("rgba16unorm", true),
                _ => ("rgba32float", false),
            };
            let clamp = if clamp { "clamp(o, vec4<f32>(0.0), vec4<f32>(1.0))" } else { "o" };
            let src = include_str!("proxy.wgsl").replace("FORMAT", name).replace("CLAMP", clamp);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(entry), source: wgpu::ShaderSource::Wgsl(src.into()) });
            let io = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("imged proxy io"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&params_layout), Some(&io)],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            (pipe, io)
        };
        let mut formats = vec![wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Rgba32Float];
        if norm16 {
            formats.push(wgpu::TextureFormat::Rgba16Unorm);
        }
        ProxyPipes {
            params: [param(1.0, 2.0), param(1.0, 1.0), param(0.0, 2.0)],
            down: pipeline(LEVEL_FORMAT, "cs_down"),
            finals: formats.into_iter().map(|f| (f, pipeline(f, "cs_final"))).collect(),
        }
    }
}
