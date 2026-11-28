//! GPU canvas renderer (wgpu): layers live in GPU textures and are
//! composited in a shader every time the document changes.
//!
//! - Every layer (hidden ones too) and every preview is a texture, kept
//!   between frames and keyed by its pixel buffer. Edits upload only what
//!   changed ([`imged_core::pixels::Changes`]); a buffer that moved or was
//!   copied (copy on write) reuses or duplicates the old texture on the GPU.
//!   8-bit layers are `Rgba8Unorm`, 16-bit and float layers `Rgba16Float`
//!   (half precision: HDR values survive, memory stays at 8 bytes a pixel).
//! - Layers are drawn bottom to top into a premultiplied `Rgba16Float`
//!   canvas with "over" blending. A filter layer reads that canvas and
//!   writes the filtered result into a second one (ping-pong, only
//!   allocated while there are filter layers), so filter layers behave
//!   exactly like on the CPU.
//! - Live previews of transforms and adjustments ([`imged_core::ops::transform::LiveEffect`]) are drawn
//!   straight from the layer textures, so dragging a handle costs nothing
//!   on the CPU whatever the image size.
//! - A display pass applies the view exposure / sRGB encoding into an 8-bit
//!   texture with mipmaps (smooth when zoomed out, crisp pixels when zoomed
//!   in), which egui draws directly.
//! - Layer thumbnails are made on the GPU by halving each layer level by
//!   level (like mipmaps) down to thumbnail size, after each operation.
//!
//! Exports, filters and tools keep using the CPU compositor
//! (`imged_core::composite`), which stays the reference. When the canvas or
//! a layer is larger than the GPU allows, the CPU renderer is used instead.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

use eframe::egui::{self, Color32, Painter, Rect, TextureId};
use eframe::egui_wgpu::{self, wgpu};
use imged_core::mask::Mask;
use imged_core::ops::transform::Homography;
use imged_core::pixels::Changes;
use imged_core::{Document, LayerId, Pixels, Rect as IRect};

use crate::renderer::{CanvasRenderer, CpuTiledRenderer, Thumbs};
use crate::state::DisplaySettings;
use crate::view::ViewXform;

const ACC_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Layers are halved until their longer side is at most this (thumbnails).
const THUMB_PX: u32 = 64;

/// Shader parameters for one pass (matches `Params` in gpu.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    rect: [f32; 4],
    canvas: [f32; 4],
    adj0: [f32; 4],
    adj1: [f32; 4],
    extra: [f32; 4],
    inv: [[f32; 4]; 3],
    src: [f32; 4],
    mask_rect: [f32; 4],
    fx: [f32; 4],
}

/// A layer (or preview) texture.
struct LayerTex {
    pixels: Weak<Pixels>,
    tex: wgpu::Texture,
    bind: wgpu::BindGroup,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    /// The layer at thumbnail size, premultiplied (see [`GpuRenderer::small`]).
    small: Option<Small>,
    /// Changed since `small` was made.
    stale: bool,
}

impl LayerTex {
    fn bytes(&self) -> u64 {
        let px = match self.format {
            wgpu::TextureFormat::Rgba8Unorm => 4,
            _ => 8,
        };
        self.size.0 as u64 * self.size.1 as u64 * px + self.small.as_ref().map_or(0, |s| s.bytes())
    }
}

struct Small {
    size: (u32, u32),
    #[allow(dead_code)]
    tex: wgpu::Texture,
    /// As a plain texture (display pass) and with a linear sampler.
    bind: wgpu::BindGroup,
    sampled: wgpu::BindGroup,
}

impl Small {
    fn bytes(&self) -> u64 {
        self.size.0 as u64 * self.size.1 as u64 * 8
    }
}

/// A finished thumbnail, registered with egui.
struct Thumb {
    tex: wgpu::Texture,
    id: TextureId,
    size: (u32, u32),
}

/// The canvas-sized accumulation textures: one, or two (ping-pong) when
/// there are filter layers.
struct Acc {
    size: (u32, u32),
    views: Vec<wgpu::TextureView>,
    binds: Vec<wgpu::BindGroup>,
}

/// The displayed 8-bit texture and its mip levels.
struct Out {
    size: (u32, u32),
    #[cfg_attr(not(test), allow(dead_code))]
    tex: wgpu::Texture,
    /// One view per mip level (render targets).
    levels: Vec<wgpu::TextureView>,
    /// Each level as a texture source for the next one.
    mip_binds: Vec<wgpu::BindGroup>,
}

/// The selection as a texture, for live previews limited to it.
struct MaskTex {
    mask: Arc<Mask>,
    bind: wgpu::BindGroup,
}

struct Pipes {
    layer: wgpu::RenderPipeline,
    fx: wgpu::RenderPipeline,
    warp: wgpu::RenderPipeline,
    filter: wgpu::RenderPipeline,
    display: wgpu::RenderPipeline,
    mip: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    small: wgpu::RenderPipeline,
    params_layout: wgpu::BindGroupLayout,
    tex_layout: wgpu::BindGroupLayout,
    mask_layout: wgpu::BindGroupLayout,
    mip_layout: wgpu::BindGroupLayout,
    linear: wgpu::Sampler,
}

#[derive(Clone, Copy)]
enum Pipe {
    Layer,
    Fx,
    Warp,
}

enum Op {
    Draw { pipe: Pipe, key: usize, slot: u32 },
    Filter { key: usize, slot: u32 },
}

/// A uniform buffer of [`Params`] slots, bound with dynamic offsets.
struct ParamBuf {
    buf: wgpu::Buffer,
    bind: wgpu::BindGroup,
    slots: u32,
}

impl ParamBuf {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, slots: u32, align: u32) -> ParamBuf {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("imged params"),
            size: (slots * align) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("imged params"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
                }),
            }],
        });
        ParamBuf { buf, bind, slots }
    }

    /// Writes `params` (growing the buffer if needed).
    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout, align: u32, params: &[Params]) {
        if params.len() as u32 > self.slots {
            *self = ParamBuf::new(device, layout, (params.len() as u32).next_power_of_two(), align);
        }
        let mut bytes = vec![0u8; params.len() * align as usize];
        for (i, p) in params.iter().enumerate() {
            let at = i * align as usize;
            bytes[at..at + std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(p));
        }
        queue.write_buffer(&self.buf, 0, &bytes);
    }
}

pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    egui: Arc<egui::mutex::RwLock<egui_wgpu::Renderer>>,
    max_dim: u32,
    pipes: Pipes,
    layers: HashMap<usize, LayerTex>,
    acc: Option<Acc>,
    out: Option<Out>,
    tex_id: Option<TextureId>,
    params: ParamBuf,
    thumb_params: ParamBuf,
    align: u32,
    display: DisplaySettings,
    size: (u32, u32),
    mask: Option<MaskTex>,
    /// Bound when there is no selection.
    no_mask: wgpu::BindGroup,
    /// Thumbnails by layer id (single layers) or group id (groups).
    thumbs: HashMap<u64, Thumb>,
    thumb_info: Thumbs,
    /// `Document::content_token` the thumbnails were made for.
    thumbs_for: Option<u64>,
    /// Used for documents too large for the GPU.
    cpu: Option<CpuTiledRenderer>,
    /// Everything must be uploaded and drawn again (e.g. after the CPU fallback).
    force: bool,
    /// Pixels uploaded so far (to check that edits upload only changes).
    #[cfg_attr(not(test), allow(dead_code))]
    uploaded: std::cell::Cell<u64>,
    /// The GPU adapter, for the View menu.
    pub adapter: String,
}

fn tex_layout_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// The texture format for a layer's pixels.
fn format_of(px: &Pixels) -> wgpu::TextureFormat {
    match px {
        Pixels::U8(_) => wgpu::TextureFormat::Rgba8Unorm,
        _ => wgpu::TextureFormat::Rgba16Float,
    }
}

fn key_of(px: &Arc<Pixels>) -> usize {
    Arc::as_ptr(px) as usize
}

impl GpuRenderer {
    pub fn new(rs: &egui_wgpu::RenderState) -> Self {
        let device = rs.device.clone();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("imged canvas"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()),
        });
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
                },
                count: None,
            }],
        });
        let tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged texture"),
            entries: &[tex_layout_entry(0, false)],
        });
        let mask_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged mask"),
            entries: &[tex_layout_entry(1, false)],
        });
        let mip_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("imged mip"),
            entries: &[
                tex_layout_entry(0, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline = |label: &str,
                        layouts: &[Option<&wgpu::BindGroupLayout>],
                        vs: &str,
                        fs: &str,
                        format: wgpu::TextureFormat,
                        blend: Option<wgpu::BlendState>| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let over = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let p = Some(&params_layout);
        let t = Some(&tex_layout);
        let m = Some(&mask_layout);
        let mip = Some(&mip_layout);
        let pipes = Pipes {
            layer: pipeline("imged layer", &[p, t], "vs_quad", "fs_layer", ACC_FORMAT, Some(over)),
            fx: pipeline("imged live adjust", &[p, t, m], "vs_quad", "fs_fx", ACC_FORMAT, Some(over)),
            warp: pipeline("imged live warp", &[p, t, m], "vs_quad", "fs_warp", ACC_FORMAT, Some(over)),
            filter: pipeline("imged filter", &[p, t, t], "vs_full", "fs_filter", ACC_FORMAT, None),
            display: pipeline("imged display", &[p, None, t], "vs_full", "fs_display", OUT_FORMAT, None),
            mip: pipeline("imged mip", &[None, None, None, mip], "vs_full", "fs_mip", OUT_FORMAT, None),
            down: pipeline("imged thumbnail level", &[p, t], "vs_full", "fs_down", ACC_FORMAT, None),
            small: pipeline("imged thumbnail draw", &[p, None, None, mip], "vs_quad", "fs_small", ACC_FORMAT, Some(over)),
            linear: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("imged linear"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            params_layout,
            tex_layout,
            mask_layout,
            mip_layout,
        };
        let limits = device.limits();
        // Slots must be multiples of the alignment (not just at least as big).
        let align = (std::mem::size_of::<Params>() as u32).next_multiple_of(limits.min_uniform_buffer_offset_alignment);
        let params = ParamBuf::new(&device, &pipes.params_layout, 64, align);
        let thumb_params = ParamBuf::new(&device, &pipes.params_layout, 16, align);
        let info = rs.adapter.get_info();
        GpuRenderer {
            adapter: format!("{} ({:?})", info.name, info.backend),
            max_dim: limits.max_texture_dimension_2d,
            no_mask: mask_bind(&device, &rs.queue, &pipes.mask_layout, &Mask::new(IRect::new(0, 0, 1, 1))),
            device,
            queue: rs.queue.clone(),
            egui: rs.renderer.clone(),
            pipes,
            layers: HashMap::new(),
            acc: None,
            out: None,
            tex_id: None,
            params,
            thumb_params,
            align,
            display: DisplaySettings::default(),
            size: (0, 0),
            mask: None,
            thumbs: HashMap::new(),
            thumb_info: Thumbs::new(),
            thumbs_for: None,
            cpu: None,
            force: true,
            uploaded: Default::default(),
        }
    }

    /// Whether the document fits the GPU's texture size limit.
    fn fits(&self, doc: &Document) -> bool {
        doc.width <= self.max_dim
            && doc.height <= self.max_dim
            && doc.layers.iter().filter(|l| l.visible).all(|l| {
                let px = doc.preview.get(&l.id).map_or(&l.pixels, |p| &p.pixels);
                self.fits_px(px)
            })
    }

    fn fits_px(&self, px: &Pixels) -> bool {
        px.width() <= self.max_dim && px.height() <= self.max_dim
    }

    /// A texture to draw into (`target`) or to upload to.
    fn texture(&self, label: &str, size: (u32, u32), format: wgpu::TextureFormat, mips: u32, target: bool) -> wgpu::Texture {
        let usage = if target {
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
        } else {
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC
        };
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn tex_bind(&self, view: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipes.tex_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }],
        })
    }

    fn sampled_bind(&self, view: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipes.mip_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.pipes.linear) },
            ],
        })
    }

    fn mask_bind(&self, m: &Mask) -> wgpu::BindGroup {
        mask_bind(&self.device, &self.queue, &self.pipes.mask_layout, m)
    }

    /// (Re)creates the canvas-sized textures (`count` accumulation ones).
    fn ensure_targets(&mut self, size: (u32, u32), count: usize) {
        if self.acc.as_ref().is_none_or(|a| a.size != size || a.views.len() != count) {
            self.acc = None;
            let views: Vec<_> = (0..count)
                .map(|_| self.texture("imged canvas", size, ACC_FORMAT, 1, true).create_view(&Default::default()))
                .collect();
            let binds = views.iter().map(|v| self.tex_bind(v)).collect();
            self.acc = Some(Acc { size, views, binds });
        }
        if self.out.as_ref().is_none_or(|o| o.size != size) {
            let mips = 32 - size.0.max(size.1).max(1).leading_zeros();
            let tex = self.texture("imged display", size, OUT_FORMAT, mips, true);
            let level = |l: u32| {
                tex.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: l,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            };
            let levels: Vec<_> = (0..mips).map(level).collect();
            let mip_binds = levels.iter().map(|v| self.sampled_bind(v)).collect();
            let full_view = tex.create_view(&Default::default());
            let sampler = wgpu::SamplerDescriptor {
                label: Some("imged canvas"),
                // Crisp pixels when zoomed in, smooth (mipmapped) when zoomed out.
                mag_filter: wgpu::FilterMode::Nearest,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            };
            let mut egui = self.egui.write();
            match self.tex_id {
                Some(id) => egui.update_egui_texture_from_wgpu_texture_with_sampler_options(&self.device, &full_view, sampler, id),
                None => {
                    self.tex_id = Some(egui.register_native_texture_with_sampler_options(&self.device, &full_view, sampler))
                }
            }
            drop(egui);
            self.out = Some(Out { size, tex, levels, mip_binds });
        }
    }

    /// Uploads `r` (layer coordinates) of `px` into `tex`.
    fn write(&self, tex: &wgpu::Texture, px: &Pixels, r: IRect) {
        let r = r.intersect(&px.rect());
        if r.is_empty() {
            return;
        }
        self.uploaded.set(self.uploaded.get() + r.area());
        let w = px.width() as usize;
        let at = |y: i32| wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d { x: r.x as u32, y: y as u32, z: 0 },
            aspect: wgpu::TextureAspect::All,
        };
        if let Pixels::U8(b) = px {
            let start = (r.y as usize * w + r.x as usize) * 4;
            let layout = wgpu::TexelCopyBufferLayout { offset: start as u64, bytes_per_row: Some(w as u32 * 4), rows_per_image: None };
            let size = wgpu::Extent3d { width: r.w, height: r.h, depth_or_array_layers: 1 };
            self.queue.write_texture(at(r.y), &b.data, layout, size);
            return;
        }
        // Converted to half floats a band of rows at a time (bounded memory).
        let band = (1 << 20) / r.w.max(1) as i32 + 1;
        let mut y = r.y;
        while y < r.bottom() {
            let rows = band.min(r.bottom() - y);
            let mut data: Vec<half::f16> = Vec::with_capacity(r.w as usize * rows as usize * 4);
            for row in y..y + rows {
                let i = (row as usize * w + r.x as usize) * 4;
                let n = r.w as usize * 4;
                match px {
                    Pixels::F32(b) => data.extend(b.data[i..i + n].iter().map(|v| half::f16::from_f32(*v))),
                    Pixels::U16(b) => data.extend(b.data[i..i + n].iter().map(|v| half::f16::from_f32(*v as f32 / 65535.0))),
                    Pixels::U8(_) => unreachable!(),
                }
            }
            let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r.w * 8), rows_per_image: None };
            let size = wgpu::Extent3d { width: r.w, height: rows as u32, depth_or_array_layers: 1 };
            self.queue.write_texture(at(y), bytemuck::cast_slice(&data), layout, size);
            y += rows;
        }
    }

    fn insert(&mut self, px: &Arc<Pixels>, tex: wgpu::Texture) {
        let bind = self.tex_bind(&tex.create_view(&Default::default()));
        let t = LayerTex {
            pixels: Arc::downgrade(px),
            tex,
            bind,
            size: (px.width(), px.height()),
            format: format_of(px),
            small: None,
            stale: true,
        };
        self.layers.insert(key_of(px), t);
    }

    /// Makes sure `px` is on the GPU and up to date, given what changed in
    /// it since the last frame. Returns false if it is too large.
    fn upload(&mut self, px: &Arc<Pixels>, changes: Option<Changes>) -> bool {
        if !self.fits_px(px) {
            return false;
        }
        let key = key_of(px);
        let size = (px.width(), px.height());
        let format = format_of(px);
        let fits = |t: &LayerTex| t.size == size && t.format == format;
        let current = self.layers.get(&key).is_some_and(|t| fits(t) && t.pixels.upgrade().is_some_and(|p| Arc::ptr_eq(&p, px)));
        if current && !self.force {
            if let Some(c) = changes.filter(|c| !c.area.is_empty()) {
                let t = self.layers.get_mut(&key).unwrap();
                t.stale = true;
                let tex = t.tex.clone();
                self.write(&tex, px, c.area);
            }
            return true;
        }
        // A buffer that moved or was copied from one already on the GPU.
        let from = changes.and_then(|c| c.from).filter(|f| !self.force && *f != key && self.layers.get(f).is_some_and(fits));
        if let (Some(from), Some(c)) = (from, changes) {
            if self.layers[&from].pixels.strong_count() == 0 {
                // The old buffer is gone (it moved): the texture is ours now.
                let mut t = self.layers.remove(&from).unwrap();
                t.pixels = Arc::downgrade(px);
                t.stale = true;
                self.layers.insert(key, t);
            } else {
                let tex = self.texture("imged layer", size, format, 1, false);
                let mut enc = self.device.create_command_encoder(&Default::default());
                enc.copy_texture_to_texture(
                    self.layers[&from].tex.as_image_copy(),
                    tex.as_image_copy(),
                    wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                );
                // Before the upload below (queued writes run before the next submit).
                self.queue.submit([enc.finish()]);
                self.insert(px, tex);
            }
            let tex = self.layers[&key].tex.clone();
            self.write(&tex, px, c.area);
            return true;
        }
        let tex = self.texture("imged layer", size, format, 1, false);
        self.write(&tex, px, px.rect());
        self.insert(px, tex);
        true
    }

    /// Uploads what changed in the document's layers and previews, and
    /// frees textures nothing refers to any more. Hidden layers keep theirs.
    fn upload_all(&mut self, doc: &mut Document) {
        let mut todo: Vec<(Arc<Pixels>, Option<Changes>)> = Vec::new();
        for l in doc.layers.iter_mut() {
            let c = l.take_changes();
            todo.push((l.pixels.clone(), c));
        }
        let ids: Vec<LayerId> = doc.preview.keys().copied().collect();
        for id in ids {
            let c = doc.take_preview_changes(id);
            todo.push((doc.preview[&id].pixels.clone(), c));
        }
        // Layers first: previews may start as copies of them.
        for (px, c) in &todo {
            self.upload(px, *c);
        }
        let used: HashSet<usize> = todo.iter().map(|(px, _)| key_of(px)).collect();
        drop(todo);
        self.layers.retain(|k, _| used.contains(k));
        self.force = false;
    }

    fn render(&mut self, doc: &Document, display: &DisplaySettings) {
        let size = (doc.width.max(1), doc.height.max(1));

        // The live preview, unless a CPU renderer turned it into pixels.
        let live = doc.live().filter(|_| !doc.live_materialized());
        match live.and_then(|fx| fx.selection.as_ref()) {
            Some(m) if self.mask.as_ref().is_none_or(|t| !Arc::ptr_eq(&t.mask, m)) => {
                let bind = self.mask_bind(m);
                self.mask = Some(MaskTex { mask: m.clone(), bind });
            }
            Some(_) => {}
            None => self.mask = None,
        }
        let mask_rect = self.mask.as_ref().map_or([0.0; 4], |m| {
            let r = m.mask.rect;
            [r.x as f32, r.y as f32, r.w as f32, r.h as f32]
        });
        let has_mask = if self.mask.is_some() { 1.0 } else { 0.0 };

        // Parameters for every pass, then the passes.
        let canvas = [size.0 as f32, size.1 as f32];
        let mut params: Vec<Params> = Vec::new();
        let mut ops = Vec::new();
        let rect_of = |r: IRect| [r.x as f32, r.y as f32, r.w as f32, r.h as f32];
        for l in doc.layers.iter().filter(|l| l.visible && l.opacity > 0.0) {
            let (px, offset) = match doc.preview.get(&l.id) {
                Some(p) => (&p.pixels, p.offset),
                None => (&l.pixels, l.offset),
            };
            let key = key_of(px);
            if !self.layers.contains_key(&key) {
                continue;
            }
            let bounds = IRect::new(offset.0, offset.1, px.width(), px.height());
            let rect = rect_of(bounds);
            let slot = params.len() as u32;
            if l.filter_on {
                let f = l.filter;
                if f.is_identity() {
                    continue;
                }
                let everywhere = imged_core::composite::is_blank(px);
                let mut p = filter_params(&f.adjust, f.invert, f.levels, f.swap);
                p.rect = rect;
                p.canvas = [canvas[0], canvas[1], l.opacity, if everywhere { 1.0 } else { 2.0 }];
                params.push(p);
                ops.push(Op::Filter { key, slot });
                continue;
            }
            let base = Params { rect, canvas: [canvas[0], canvas[1], l.opacity, 0.0], mask_rect, ..Default::default() };
            let fx = live.filter(|fx| fx.layers.contains(&l.id) && !doc.preview.contains_key(&l.id));
            let Some(fx) = fx else {
                params.push(base);
                ops.push(Op::Draw { pipe: Pipe::Layer, key, slot });
                continue;
            };
            if let Some(adj) = fx.adjust {
                let mut p = filter_params(&adj, false, None, None);
                p.rect = rect;
                p.canvas = base.canvas;
                p.mask_rect = mask_rect;
                p.fx = [0.0, has_mask, 0.0, if matches!(**px, Pixels::F32(_)) { 0.0 } else { 1.0 }];
                params.push(p);
                ops.push(Op::Draw { pipe: Pipe::Fx, key, slot });
            } else if let (Some(inv), Some(piece)) = (fx.inverse, fx.piece_rect(bounds)) {
                if has_mask > 0.0 {
                    // The rest of the layer stays; the selected part moves.
                    params.push(Params { fx: [1.0, 1.0, 0.0, 0.0], ..base });
                    ops.push(Op::Draw { pipe: Pipe::Fx, key, slot: params.len() as u32 - 1 });
                }
                let Some(out) = fx.warp_out(piece) else { continue };
                params.push(Params {
                    rect: rect_of(out),
                    inv: rows(&inv),
                    src: rect,
                    fx: [0.0, has_mask, if fx.smooth { 1.0 } else { 0.0 }, 0.0],
                    ..base
                });
                ops.push(Op::Draw { pipe: Pipe::Warp, key, slot: params.len() as u32 - 1 });
            }
        }
        let display_slot = params.len() as u32;
        let gain = 2f32.powf(display.exposure);
        params.push(Params {
            adj0: [gain, if display.srgb_encode { 1.0 } else { 0.0 }, 0.0, 0.0],
            ..Default::default()
        });
        self.params.write(&self.device, &self.queue, &self.pipes.params_layout, self.align, &params);
        let filters = ops.iter().any(|o| matches!(o, Op::Filter { .. }));
        self.ensure_targets(size, if filters { 2 } else { 1 });

        let acc = self.acc.as_ref().unwrap();
        let out = self.out.as_ref().unwrap();
        let mask_bind = self.mask.as_ref().map_or(&self.no_mask, |m| &m.bind);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("imged canvas") });
        let off = |slot: u32| slot * self.align;
        let mut cur = 0usize;
        let mut rp = Some(pass(&mut enc, &acc.views[0], true));
        for op in &ops {
            match *op {
                Op::Draw { pipe, key, slot } => {
                    if rp.is_none() {
                        rp = Some(pass(&mut enc, &acc.views[cur], false));
                    }
                    let r = rp.as_mut().unwrap();
                    r.set_pipeline(match pipe {
                        Pipe::Layer => &self.pipes.layer,
                        Pipe::Fx => &self.pipes.fx,
                        Pipe::Warp => &self.pipes.warp,
                    });
                    r.set_bind_group(0, &self.params.bind, &[off(slot)]);
                    r.set_bind_group(1, &self.layers[&key].bind, &[]);
                    if !matches!(pipe, Pipe::Layer) {
                        r.set_bind_group(2, mask_bind, &[]);
                    }
                    r.draw(0..6, 0..1);
                }
                Op::Filter { key, slot } => {
                    drop(rp.take());
                    let mut r = pass(&mut enc, &acc.views[1 - cur], true);
                    r.set_pipeline(&self.pipes.filter);
                    r.set_bind_group(0, &self.params.bind, &[off(slot)]);
                    r.set_bind_group(1, &self.layers[&key].bind, &[]);
                    r.set_bind_group(2, &acc.binds[cur], &[]);
                    r.draw(0..3, 0..1);
                    drop(r);
                    cur = 1 - cur;
                }
            }
        }
        drop(rp);
        {
            let mut r = pass(&mut enc, &out.levels[0], true);
            r.set_pipeline(&self.pipes.display);
            r.set_bind_group(0, &self.params.bind, &[off(display_slot)]);
            r.set_bind_group(2, &acc.binds[cur], &[]);
            r.draw(0..3, 0..1);
        }
        for l in 1..out.levels.len() {
            let mut r = pass(&mut enc, &out.levels[l], true);
            r.set_pipeline(&self.pipes.mip);
            r.set_bind_group(3, &out.mip_binds[l - 1], &[]);
            r.draw(0..3, 0..1);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Halves `src` level by level (like mipmaps) until it is thumbnail
    /// sized; the last level is kept, premultiplied.
    fn small(&self, enc: &mut wgpu::CommandEncoder, src: &wgpu::BindGroup, size: (u32, u32), slots: (u32, u32, u32)) -> Small {
        let mut size = size;
        let mut levels: Vec<(wgpu::Texture, wgpu::BindGroup)> = Vec::new();
        loop {
            let halve = size.0.max(size.1) > THUMB_PX;
            if !levels.is_empty() && !halve {
                break;
            }
            let slot = match (levels.is_empty(), halve) {
                (true, true) => slots.0,
                (true, false) => slots.1,
                _ => slots.2,
            };
            if halve {
                size = (size.0.div_ceil(2), size.1.div_ceil(2));
            }
            let tex = self.texture("imged thumbnail level", size, ACC_FORMAT, 1, true);
            let view = tex.create_view(&Default::default());
            {
                let mut r = pass(enc, &view, true);
                r.set_pipeline(&self.pipes.down);
                r.set_bind_group(0, &self.thumb_params.bind, &[slot * self.align]);
                r.set_bind_group(1, levels.last().map_or(src, |l| &l.1), &[]);
                r.draw(0..3, 0..1);
            }
            let bind = self.tex_bind(&view);
            levels.push((tex, bind));
            if !halve {
                break;
            }
        }
        let (tex, bind) = levels.pop().unwrap();
        let sampled = self.sampled_bind(&tex.create_view(&Default::default()));
        Small { size, tex, bind, sampled }
    }

    /// The 8-bit thumbnail texture for `key`, registered with egui.
    fn thumb_target(&mut self, key: u64, size: (u32, u32)) -> wgpu::TextureView {
        if let Some(t) = self.thumbs.get(&key).filter(|t| t.size == size) {
            return t.tex.create_view(&Default::default());
        }
        let tex = self.texture("imged thumbnail", size, OUT_FORMAT, 1, true);
        let view = tex.create_view(&Default::default());
        let sampler = wgpu::SamplerDescriptor {
            label: Some("imged thumbnail"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        };
        let mut egui = self.egui.write();
        let id = match self.thumbs.get(&key) {
            Some(t) => {
                egui.update_egui_texture_from_wgpu_texture_with_sampler_options(&self.device, &view, sampler, t.id);
                t.id
            }
            None => egui.register_native_texture_with_sampler_options(&self.device, &view, sampler),
        };
        drop(egui);
        self.thumbs.insert(key, Thumb { tex, id, size });
        view
    }

    /// Remakes the thumbnails of layers that changed (and of groups).
    fn update_thumbs(&mut self, doc: &Document) {
        // Slots: first level (premultiply, halve), copy (premultiply),
        // further levels (halve), to 8 bits, then one per group member.
        let mut params = vec![
            Params { fx: [1.0, 2.0, 0.0, 0.0], ..Default::default() },
            Params { fx: [1.0, 1.0, 0.0, 0.0], ..Default::default() },
            Params { fx: [0.0, 2.0, 0.0, 0.0], ..Default::default() },
            Params { adj0: [1.0, 0.0, 0.0, 0.0], ..Default::default() },
        ];
        let to8 = 3 * self.align;
        // Group members, drawn into the group's thumbnail.
        struct Group {
            key: u64,
            size: (u32, u32),
            members: Vec<(usize, u32)>,
        }
        let mut groups = Vec::new();
        let mut singles = Vec::new();
        let mut i = 0;
        while i < doc.layers.len() {
            let block = doc.block_at(i);
            i = block.end;
            let members = &doc.layers[block];
            match members[0].group.filter(|_| members.len() > 1) {
                Some(g) => {
                    let b = members.iter().fold(IRect::default(), |a, l| a.union(&l.bounds()));
                    let s = (THUMB_PX as f32 / b.w.max(b.h).max(1) as f32).min(1.0);
                    let size = (((b.w as f32 * s).round() as u32).max(1), ((b.h as f32 * s).round() as u32).max(1));
                    let mut list = Vec::new();
                    for l in members {
                        let r = l.bounds();
                        list.push((key_of(&l.pixels), params.len() as u32));
                        params.push(Params {
                            rect: [(r.x - b.x) as f32 * s, (r.y - b.y) as f32 * s, r.w as f32 * s, r.h as f32 * s],
                            canvas: [size.0 as f32, size.1 as f32, 1.0, 0.0],
                            ..Default::default()
                        });
                    }
                    groups.push(Group { key: g, size, members: list });
                }
                None => singles.push((members[0].id, key_of(&members[0].pixels))),
            }
        }
        self.thumb_params.write(&self.device, &self.queue, &self.pipes.params_layout, self.align, &params);

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("imged thumbnails") });
        // Small versions of every changed layer.
        let keys: Vec<usize> = self.layers.iter().filter(|(_, t)| t.stale || t.small.is_none()).map(|(k, _)| *k).collect();
        for k in &keys {
            let t = &self.layers[k];
            let small = self.small(&mut enc, &t.bind, t.size, (0, 1, 2));
            let t = self.layers.get_mut(k).unwrap();
            t.small = Some(small);
            t.stale = false;
        }
        let mut keep = HashSet::new();
        for (id, key) in singles {
            let Some(size) = self.layers.get(&key).and_then(|t| t.small.as_ref()).map(|s| s.size) else { continue };
            keep.insert(id);
            let view = self.thumb_target(id, size);
            let small = self.layers[&key].small.as_ref().unwrap();
            let mut r = pass(&mut enc, &view, true);
            r.set_pipeline(&self.pipes.display);
            r.set_bind_group(0, &self.thumb_params.bind, &[to8]);
            r.set_bind_group(2, &small.bind, &[]);
            r.draw(0..3, 0..1);
        }
        for g in groups {
            keep.insert(g.key);
            let tex = self.texture("imged group thumbnail", g.size, ACC_FORMAT, 1, true);
            let view = tex.create_view(&Default::default());
            {
                let mut r = pass(&mut enc, &view, true);
                r.set_pipeline(&self.pipes.small);
                for (key, slot) in &g.members {
                    let Some(small) = self.layers.get(key).and_then(|t| t.small.as_ref()) else { continue };
                    r.set_bind_group(0, &self.thumb_params.bind, &[slot * self.align]);
                    r.set_bind_group(3, &small.sampled, &[]);
                    r.draw(0..6, 0..1);
                }
            }
            let bind = self.tex_bind(&view);
            let target = self.thumb_target(g.key, g.size);
            let mut r = pass(&mut enc, &target, true);
            r.set_pipeline(&self.pipes.display);
            r.set_bind_group(0, &self.thumb_params.bind, &[to8]);
            r.set_bind_group(2, &bind, &[]);
            r.draw(0..3, 0..1);
        }
        self.queue.submit([enc.finish()]);
        let gone: Vec<u64> = self.thumbs.keys().filter(|k| !keep.contains(k)).copied().collect();
        for k in gone {
            let t = self.thumbs.remove(&k).unwrap();
            self.egui.write().free_texture(&t.id);
        }
        self.thumb_info = self.thumbs.iter().map(|(k, t)| (*k, (t.id, [t.size.0 as f32, t.size.1 as f32]))).collect();
    }

    /// GPU memory used by the canvas, layers, previews and thumbnails.
    fn gpu_bytes(&self) -> u64 {
        let layers: u64 = self.layers.values().map(LayerTex::bytes).sum();
        let canvas = self.acc.as_ref().map_or(0, |a| a.size.0 as u64 * a.size.1 as u64 * 8 * a.views.len() as u64);
        // The display texture and its mip levels (about a third more).
        let out = self.out.as_ref().map_or(0, |o| o.size.0 as u64 * o.size.1 as u64 * 4 * 4 / 3);
        let mask = self.mask.as_ref().map_or(0, |m| m.mask.rect.area());
        let thumbs: u64 = self.thumbs.values().map(|t| t.size.0 as u64 * t.size.1 as u64 * 4).sum();
        layers + canvas + out + mask + thumbs
    }
}

/// The selection mask as an 8-bit texture.
fn mask_bind(device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout, m: &Mask) -> wgpu::BindGroup {
    let size = (m.rect.w.max(1), m.rect.h.max(1));
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("imged selection"),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut data: Vec<u8> = m.data.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    data.resize((size.0 * size.1) as usize, 255);
    queue.write_texture(
        tex.as_image_copy(),
        &data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size.0), rows_per_image: None },
        wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) }],
    })
}

/// The rows of a homography, for the shader.
fn rows(h: &Homography) -> [[f32; 4]; 3] {
    let m = h.0;
    std::array::from_fn(|r| [m[r * 3] as f32, m[r * 3 + 1] as f32, m[r * 3 + 2] as f32, 0.0])
}

/// `apply_filter` parameters in gpu.wgsl.
fn filter_params(
    a: &imged_core::ops::filters::Adjustments,
    invert: bool,
    levels: Option<(f32, f32)>,
    swap: Option<(usize, usize)>,
) -> Params {
    let mut flags = 0u32;
    if !a.is_identity() {
        flags |= 1;
    }
    if invert {
        flags |= 2;
    }
    let (lo, hi) = levels.unwrap_or((0.0, 1.0));
    if levels.is_some() {
        flags |= 4;
    }
    let (sa, sb) = swap.filter(|(a, b)| *a < 4 && *b < 4).unwrap_or((0, 0));
    if swap.is_some() && sa != sb {
        flags |= 8;
    }
    Params {
        adj0: [a.exposure, a.brightness, a.contrast, a.gamma],
        adj1: [a.hue, a.saturation, a.alpha, flags as f32],
        extra: [lo, hi, sa as f32, sb as f32],
        ..Default::default()
    }
}

fn pass(enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, clear: bool) -> wgpu::RenderPass<'static> {
    let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load };
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
    .forget_lifetime()
}

impl CanvasRenderer for GpuRenderer {
    fn sync(&mut self, ctx: &egui::Context, doc: &mut Document, display: &DisplaySettings) {
        if !self.fits(doc) {
            doc.take_dirty_unclipped();
            for l in doc.layers.iter_mut() {
                l.take_changes();
            }
            self.cpu.get_or_insert_with(|| {
                // A fresh renderer draws everything.
                doc.mark_all_dirty();
                CpuTiledRenderer::default()
            });
            self.cpu.as_mut().unwrap().sync(ctx, doc, display);
            self.force = true;
            return;
        }
        if self.cpu.take().is_some() {
            self.force = true;
            // The CPU renderer showed the live preview as pixels.
            if doc.live_materialized() {
                let fx = doc.live().cloned();
                doc.set_live(None);
                doc.set_live(fx);
            }
        }
        doc.take_dirty();
        let dirty = doc.take_dirty_unclipped();
        let size = (doc.width, doc.height);
        let token = doc.content_token();
        let redraw = dirty.is_some() || self.force || *display != self.display || size != self.size;
        if !redraw && self.thumbs_for == Some(token) {
            return;
        }
        self.upload_all(doc);
        if redraw {
            self.display = *display;
            self.size = size;
            self.render(doc, display);
        }
        // Thumbnails follow operations, not every stroke or drag.
        if self.thumbs_for != Some(token) {
            self.thumbs_for = Some(token);
            let before = self.thumbs.len();
            self.update_thumbs(doc);
            if self.thumbs.len() != before {
                ctx.request_repaint();
            }
        }
    }

    fn paint(&self, painter: &Painter, view: &ViewXform) {
        if let Some(cpu) = &self.cpu {
            return cpu.paint(painter, view);
        }
        let Some(id) = self.tex_id else { return };
        let r = view.rect_to_screen(IRect::from_size(self.size.0, self.size.1));
        let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        painter.image(id, r, uv, Color32::WHITE);
    }

    fn name(&self) -> String {
        if self.cpu.is_some() {
            format!("CPU (too large for the GPU: max {} px)", self.max_dim)
        } else {
            format!("GPU: {}", self.adapter)
        }
    }

    fn thumbnails(&self) -> Option<&Thumbs> {
        self.cpu.is_none().then_some(&self.thumb_info)
    }

    fn gpu_memory(&self) -> Option<u64> {
        self.cpu.is_none().then(|| self.gpu_bytes())
    }
}

impl Drop for GpuRenderer {
    fn drop(&mut self) {
        let mut egui = self.egui.write();
        if let Some(id) = self.tex_id.take() {
            egui.free_texture(&id);
        }
        for t in self.thumbs.values() {
            egui.free_texture(&t.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use imged_core::ops::filters::{Adjustments, LayerFilter};
    use imged_core::{Buffer, Depth};

    /// A headless wgpu device (any adapter, software ones included).
    fn render_state() -> Option<egui_wgpu::RenderState> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        let renderer = egui_wgpu::Renderer::new(&device, OUT_FORMAT, Default::default());
        Some(egui_wgpu::RenderState {
            adapter,
            available_adapters: Vec::new(),
            instance,
            device,
            queue,
            target_format: OUT_FORMAT,
            renderer: Arc::new(egui::mutex::RwLock::new(renderer)),
        })
    }

    fn read_output(r: &GpuRenderer) -> Vec<u8> {
        let out = r.out.as_ref().unwrap();
        let (w, h) = out.size;
        let row = (w * 4).div_ceil(256) * 256;
        let buf = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = r.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            out.tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        r.queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        r.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
        let data = buf.slice(..).get_mapped_range().unwrap();
        (0..h).flat_map(|y| data[(y * row) as usize..(y * row + w * 4) as usize].to_vec()).collect()
    }

    fn buffer<T: imged_core::Channel>(w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 4]) -> Buffer<T> {
        let mut b = Buffer::<T>::new(w, h);
        for y in 0..h {
            for x in 0..w {
                b.set(x, y, f(x, y));
            }
        }
        b
    }

    /// Every kind of layer: 8/16-bit and float (HDR), offsets, opacity,
    /// a masked filter layer and one that applies everywhere.
    fn test_doc() -> Document {
        let (w, h) = (64, 48);
        let bg = buffer::<u8>(w, h, |x, y| [x as f32 / 63.0, y as f32 / 47.0, 0.4, if x < 6 { 0.0 } else { 1.0 }]);
        let mut doc = Document::from_pixels(Pixels::U8(bg), "bg");
        let a = buffer::<u16>(30, 20, |x, y| [0.9, x as f32 / 29.0, 0.2, y as f32 / 19.0]);
        let id = doc.add_layer_from("u16", Pixels::U16(a), (10, 5));
        doc.layer_mut(id).unwrap().opacity = 0.6;
        let f = buffer::<f32>(40, 20, |x, _| [x as f32 / 26.0, 0.3, 1.2, 0.8]);
        doc.add_layer_from("f32", Pixels::F32(f), (-5, 20));
        let mask = buffer::<u8>(24, 24, |x, y| {
            let d = ((x as f32 - 12.0).powi(2) + (y as f32 - 12.0).powi(2)).sqrt();
            [0.0, 0.0, 0.0, (1.0 - d / 12.0).clamp(0.0, 1.0)]
        });
        let m = doc.add_layer_from("mask", Pixels::U8(mask), (30, 10));
        doc.set_filter_on(m, true);
        let adjust = Adjustments { hue: 40.0, saturation: 1.3, ..Default::default() };
        doc.set_layer_filter(m, LayerFilter { adjust, invert: true, ..Default::default() });
        let top = buffer::<u8>(10, 10, |x, _| [0.1, 0.8, 0.9, x as f32 / 9.0]);
        doc.add_layer_from("top", Pixels::U8(top), (50, 35));
        let all = doc.add_layer_from("all", Pixels::new(Depth::U8, 1, 1), (0, 0));
        doc.set_filter_on(all, true);
        let adjust =
            Adjustments { exposure: 0.5, brightness: -0.05, contrast: 1.2, gamma: 1.4, alpha: -0.1, ..Default::default() };
        doc.set_layer_filter(all, LayerFilter { adjust, levels: Some((0.1, 0.9)), swap: Some((0, 2)), invert: false });
        doc.layer_mut(all).unwrap().opacity = 0.7;
        doc
    }

    #[test]
    fn gpu_matches_cpu() {
        let Some(rs) = render_state() else {
            eprintln!("no GPU adapter; skipped");
            return;
        };
        let mut doc = test_doc();
        let mut r = GpuRenderer::new(&rs);
        let ctx = egui::Context::default();
        for display in [
            DisplaySettings::default(),
            DisplaySettings { exposure: 0.3, srgb_encode: true, checkerboard: true },
        ] {
            r.sync(&ctx, &mut doc, &display);
            let gpu = read_output(&r);
            let cpu = CpuTiledRenderer::render_tile(&doc, doc.canvas_rect(), &display);
            let cpu: Vec<u8> = cpu.pixels.iter().flat_map(|c| c.to_array()).collect();
            let worst = gpu.iter().zip(&cpu).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            eprintln!("{}: max difference {worst}/255", r.adapter);
            assert!(worst <= 3, "GPU and CPU differ by up to {worst}/255");
        }
        // An edit inside a layer is uploaded (only the changed part).
        let id = doc.layers[1].id;
        let seq = doc.next_seq();
        doc.layer_mut(id).unwrap().edit_region(seq, "t", imged_core::Rect::new(0, 0, 8, 8), |p| {
            for y in 0..8 {
                for x in 0..8 {
                    p.set(x, y, [0.0, 0.0, 1.0, 1.0]);
                }
            }
        });
        doc.mark_dirty(imged_core::Rect::new(10, 5, 8, 8));
        let display = DisplaySettings::default();
        r.sync(&ctx, &mut doc, &display);
        let gpu = read_output(&r);
        let cpu = CpuTiledRenderer::render_tile(&doc, doc.canvas_rect(), &display);
        let cpu: Vec<u8> = cpu.pixels.iter().flat_map(|c| c.to_array()).collect();
        let worst = gpu.iter().zip(&cpu).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(worst <= 3, "after an edit, GPU and CPU differ by up to {worst}/255");
        // Only the change was uploaded: the layer kept its texture.
        let key = key_of(&doc.layers[1].pixels);
        assert!(r.layers.contains_key(&key));

        // Hidden layers keep their textures.
        let n = r.layers.len();
        doc.toggle_visible(id);
        r.sync(&ctx, &mut doc, &display);
        assert_eq!(r.layers.len(), n);
        doc.toggle_visible(id);

        // Thumbnails exist for every layer, and the memory readout counts them.
        assert_eq!(r.thumbs.len(), doc.layers.len());
        assert!(r.gpu_bytes() > (64 * 48 * 8 * 2) as u64);
    }

    fn compare(r: &GpuRenderer, doc: &Document, what: &str) {
        let gpu = read_output(r);
        let cpu = CpuTiledRenderer::render_tile(doc, doc.canvas_rect(), &DisplaySettings::default());
        let cpu: Vec<u8> = cpu.pixels.iter().flat_map(|c| c.to_array()).collect();
        // Mean and worst difference (edges of a warp may round differently).
        let diffs: Vec<u8> = gpu.iter().zip(&cpu).map(|(a, b)| a.abs_diff(*b)).collect();
        let worst = *diffs.iter().max().unwrap();
        let mean = diffs.iter().map(|d| *d as f64).sum::<f64>() / diffs.len() as f64;
        eprintln!("{what}: worst {worst}/255, mean {mean:.3}");
        assert!(worst <= 12 && mean < 0.2, "{what}: GPU and CPU previews differ (worst {worst}, mean {mean})");
    }

    /// A painting preview starts as a GPU copy of the layer and then gets
    /// only the painted parts.
    #[test]
    fn preview_copies_and_partial_uploads() {
        let Some(rs) = render_state() else {
            eprintln!("no GPU adapter; skipped");
            return;
        };
        let mut doc = test_doc();
        let ctx = egui::Context::default();
        let mut r = GpuRenderer::new(&rs);
        let display = DisplaySettings::default();
        r.sync(&ctx, &mut doc, &display);
        let (id, base, off) = (doc.layers[1].id, doc.layers[1].pixels.clone(), doc.layers[1].offset);
        doc.set_preview_copy(id, Arc::new((*base).clone()), off, &base);
        let start = r.uploaded.get();
        for i in 0..3 {
            let area = imged_core::Rect::new(2 + i * 5, 3, 4, 4);
            let px = doc.preview_mut_in(id, area, area.translate(off.0, off.1)).unwrap();
            for y in 3..7 {
                for x in area.x..area.right() {
                    px.set(x as u32, y as u32, [1.0, 0.0, 1.0, 1.0]);
                }
            }
            r.sync(&ctx, &mut doc, &display);
            compare(&r, &doc, &format!("stroke {i}"));
            assert_eq!(r.uploaded.get() - start, 16 * (i as u64 + 1), "only the painted pixels are uploaded");
        }
        // The preview's texture is a copy; the layer keeps its own.
        assert!(r.layers.contains_key(&key_of(&doc.preview[&id].pixels)));
        assert!(r.layers.contains_key(&key_of(&base)));
        // Committing hands the preview's texture to the layer.
        let p = doc.take_preview(id).unwrap();
        doc.layer_mut(id).unwrap().pixels = p.pixels;
        doc.mark_all_dirty();
        let before = r.uploaded.get();
        r.sync(&ctx, &mut doc, &display);
        assert_eq!(r.uploaded.get(), before);
        // An edit of a layer whose buffer is shared (undo history, ...) is
        // copied on the GPU, then only the edit is uploaded.
        let shared = doc.layers[1].pixels.clone();
        let seq = doc.next_seq();
        doc.layer_mut(id).unwrap().edit_region(seq, "t", imged_core::Rect::new(0, 0, 2, 2), |p| p.set(0, 0, [0.0, 1.0, 0.0, 1.0]));
        doc.mark_all_dirty();
        r.sync(&ctx, &mut doc, &display);
        assert_eq!(r.uploaded.get() - before, 4);
        compare(&r, &doc, "edit of a shared buffer");
        drop(shared);
    }

    /// Live previews drawn on the GPU match the same preview made on the CPU.
    #[test]
    fn live_previews_match_cpu() {
        use imged_core::ops::transform::{live_resize_to, live_rotate, live_warp, LiveEffect, ResizeFilter, Scope};
        use imged_core::{Mask, Vec2};
        let Some(rs) = render_state() else {
            eprintln!("no GPU adapter; skipped");
            return;
        };
        let mut doc = test_doc();
        let top = doc.layers[2].id;
        doc.set_active(top);
        let ctx = egui::Context::default();
        let mut r = GpuRenderer::new(&rs);
        let display = DisplaySettings::default();
        let quad = [Vec2::new(-2.0, 18.0), Vec2::new(40.0, 22.0), Vec2::new(36.0, 47.0), Vec2::new(2.0, 40.0)];
        for sel in [false, true] {
            if sel {
                doc.selection = Some(Arc::new(Mask::full(imged_core::Rect::new(0, 22, 20, 12))));
            }
            let scope = if sel { Scope::Selection } else { Scope::Layer };
            let adjust = Adjustments { hue: 70.0, contrast: 1.4, ..Default::default() };
            let effects: Vec<(&str, Option<LiveEffect>)> = vec![
                ("rotate", live_rotate(&doc, 25.0, true, scope, None)),
                ("rotate nearest", live_rotate(&doc, -40.0, false, scope, None)),
                ("resize", live_resize_to(&doc, imged_core::Rect::new(0, 10, 50, 30), ResizeFilter::Bilinear, scope)),
                ("warp", live_warp(&doc, quad, scope)),
                ("adjust", Some(LiveEffect::adjust(&doc, scope, vec![top], adjust))),
            ];
            for (what, fx) in effects {
                r.sync(&ctx, &mut doc, &display);
                let before = read_output(&r);
                doc.set_live(fx);
                r.sync(&ctx, &mut doc, &display);
                let changed = read_output(&r).iter().zip(&before).filter(|(a, b)| a.abs_diff(**b) > 8).count();
                assert!(changed > 50, "{what}: the preview changed only {changed} values");
                doc.materialize_live();
                compare(&r, &doc, &format!("{what} (selection {sel})"));
                doc.clear_preview();
            }
        }
    }
}
