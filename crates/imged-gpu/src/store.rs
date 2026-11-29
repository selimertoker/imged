//! Layer textures, kept on the GPU between uses and shared by everything
//! that draws or computes with layers (the GUI's canvas renderer, proxies,
//! a future CLI).
//!
//! Textures are keyed by their pixel buffer (`Arc<Pixels>`). Edits upload
//! only what changed ([`Changes`]); a buffer that moved or was copied (copy
//! on write) reuses or duplicates the old texture on the GPU. 8-bit layers
//! are `Rgba8Unorm` (exact); 16-bit and float layers are `Rgba32Float`, full
//! precision. Proxies (small copies) are `Rgba16Float`, premultiplied.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use imged_core::ops::proxy::proxy_size;
use imged_core::pixels::Changes;
use imged_core::{Pixels, Rect};

/// The texture key of a pixel buffer.
pub fn key_of(px: &Arc<Pixels>) -> usize {
    Arc::as_ptr(px) as usize
}

/// The texture format for a layer's pixels.
pub fn format_of(px: &Pixels) -> wgpu::TextureFormat {
    match px {
        Pixels::U8(_) => wgpu::TextureFormat::Rgba8Unorm,
        _ => wgpu::TextureFormat::Rgba32Float,
    }
}

/// Proxy texture format: half floats, premultiplied.
pub const PROXY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// A layer (or preview) on the GPU, straight alpha.
pub struct LayerTex {
    pixels: Weak<Pixels>,
    pub texture: wgpu::Texture,
    /// The texture bound with [`Store::layout`].
    pub bind: wgpu::BindGroup,
    pub size: (u32, u32),
    pub format: wgpu::TextureFormat,
    /// Proxies made from it since it last changed.
    proxies: Vec<GpuProxy>,
}

impl LayerTex {
    fn bytes(&self) -> u64 {
        let px = if self.format == wgpu::TextureFormat::Rgba8Unorm { 4 } else { 16 };
        self.size.0 as u64 * self.size.1 as u64 * px + self.proxies.iter().map(GpuProxy::bytes).sum::<u64>()
    }
}

/// A proxy on the GPU (see [`imged_core::ops::proxy`]): premultiplied
/// [`PROXY_FORMAT`]. Bring it to the CPU with [`crate::Gpu::read_proxy`].
#[derive(Clone)]
pub struct GpuProxy {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub size: (u32, u32),
    /// Layer pixels per proxy pixel along each axis.
    pub factor: u32,
    max_side: u32,
}

impl GpuProxy {
    pub fn bytes(&self) -> u64 {
        self.size.0 as u64 * self.size.1 as u64 * 8
    }
}

pub struct Store {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    down: wgpu::RenderPipeline,
    /// `fs_down` parameters: premultiply and halve, premultiply and copy, halve.
    down_params: [wgpu::BindGroup; 3],
    max_dim: u32,
    layers: HashMap<usize, LayerTex>,
    /// Pixels uploaded so far (to check that edits upload only changes).
    pub uploaded: u64,
}

impl Store {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Store {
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
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged proxy params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("imged proxy"),
            source: wgpu::ShaderSource::Wgsl(include_str!("proxy.wgsl").into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("imged proxy"),
            bind_group_layouts: &[Some(&params_layout), Some(&layout)],
            immediate_size: 0,
        });
        let down = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("imged proxy level"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_down"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: PROXY_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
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
        Store {
            down_params: [param(1.0, 2.0), param(1.0, 1.0), param(0.0, 2.0)],
            max_dim: device.limits().max_texture_dimension_2d,
            device: device.clone(),
            queue: queue.clone(),
            layout,
            down,
            layers: HashMap::new(),
            uploaded: 0,
        }
    }

    /// The bind group layout of [`LayerTex::bind`]: one texture at binding 0,
    /// read with `textureLoad` (fragment and compute shaders).
    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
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
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | if target { wgpu::TextureUsages::RENDER_ATTACHMENT } else { wgpu::TextureUsages::COPY_DST };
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
            Pixels::U16(b) => {
                // Converted to floats a band of rows at a time (bounded memory).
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
        let bind = self.bind(&texture.create_view(&Default::default()));
        let t = LayerTex { pixels: Arc::downgrade(px), texture, bind, size: (px.width(), px.height()), format: format_of(px), proxies: Vec::new() };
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
        let format = format_of(px);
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
        let p = self.make_proxy(&t.bind, t.size, max_side);
        self.layers.get_mut(&key).unwrap().proxies.push(p.clone());
        Some(p)
    }

    /// Halves a texture level by level until it fits `max_side`.
    fn make_proxy(&self, src: &wgpu::BindGroup, size: (u32, u32), max_side: u32) -> GpuProxy {
        let (factor, _) = proxy_size(size.0, size.1, max_side);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("imged proxy") });
        let mut size = size;
        let mut levels: Vec<(wgpu::Texture, wgpu::BindGroup)> = Vec::new();
        let mut f = factor;
        loop {
            let halve = f > 1;
            let params = match (levels.is_empty(), halve) {
                (true, true) => &self.down_params[0],
                (true, false) => &self.down_params[1],
                _ => &self.down_params[2],
            };
            if halve {
                size = (size.0.div_ceil(2), size.1.div_ceil(2));
                f /= 2;
            }
            let tex = self.texture("imged proxy level", size, PROXY_FORMAT, true);
            let view = tex.create_view(&Default::default());
            {
                let mut r = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                r.set_pipeline(&self.down);
                r.set_bind_group(0, params, &[]);
                r.set_bind_group(1, levels.last().map_or(src, |l| &l.1), &[]);
                r.draw(0..3, 0..1);
            }
            let bind = self.bind(&view);
            levels.push((tex, bind));
            if f <= 1 {
                break;
            }
        }
        self.queue.submit([enc.finish()]);
        let (texture, _) = levels.pop().unwrap();
        let view = texture.create_view(&Default::default());
        GpuProxy { texture, view, size, factor, max_side }
    }
}
