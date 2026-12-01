//! Hooks for running heavy operations elsewhere (the GUI registers a GPU
//! implementation). The core stays free of GPU code: an operation asks
//! [`get`] for an accelerator and falls back to its own CPU code when there
//! is none, or when the accelerator declines (returns `None`, e.g. because
//! the image is too large for the device).
//!
//! Accelerated today: convolution and resizing, the operations doing enough
//! work per pixel to be worth sending the pixels to the GPU and back, and
//! proxies (small copies of layers, see [`crate::ops::proxy`]), which the
//! GPU makes from the layers it already holds, and photo stitching's warp
//! (see [`StitchWarp`]), which samples a layer per output pixel through a
//! homography and two correction fields.
//! Per-pixel color filters, flips and warps are cheaper on the CPU (rayon)
//! than the round trip.

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crate::ops::convolve::Kernel;
use crate::ops::proxy::Proxy;
use crate::pixel::Channel;
use crate::pixels::{Changes, Pixels};

/// Pixels handed to an accelerator: interleaved RGBA, straight alpha.
pub enum ImageData<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    F32(&'a [f32]),
}

/// An accelerator's result, in the depth it was given.
pub enum ImageOut {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

/// One axis of a separable resize: for each output pixel, the first source
/// pixel and its weights (`starts[i]..`, `weights[offsets[i]..offsets[i + 1]]`).
pub struct AxisWeights {
    pub starts: Vec<u32>,
    pub offsets: Vec<u32>,
    pub weights: Vec<f32>,
}

pub trait Accelerator: Send + Sync {
    /// What runs the operations (for the UI).
    fn name(&self) -> String;
    /// `convolve` (see [`crate::ops::convolve::convolve`]) of a `w`×`h` image.
    fn convolve(&self, w: u32, h: u32, src: ImageData, k: &Kernel) -> Option<ImageOut>;
    /// Separable resize in premultiplied space (see
    /// [`crate::ops::transform::resize`]): rows with `horiz`, then columns
    /// with `vert`, giving an image `horiz.starts.len()` × `vert.starts.len()`.
    fn resize(&self, w: u32, h: u32, src: ImageData, horiz: &AxisWeights, vert: &AxisWeights) -> Option<ImageOut>;
    /// A proxy of `px` (see [`crate::ops::proxy::proxy`]); `pending`: what
    /// changed in it in place since it was last uploaded.
    fn proxy(&self, px: &Arc<Pixels>, pending: Option<Changes>, max_side: u32) -> Option<Proxy> {
        let _ = (px, pending, max_side);
        None
    }
    /// Photo stitching's warp (see [`StitchWarp`]); `None` to leave it to the CPU.
    fn stitch_warp(&self, job: &StitchWarp) -> Option<Pixels> {
        let _ = job;
        None
    }
    /// Photo stitching's overlap analysis (see [`StitchAnalyze`]); `None`
    /// to leave it to the CPU.
    fn stitch_analyze(&self, job: &StitchAnalyze) -> Option<Vec<u32>> {
        let _ = job;
        None
    }
}

/// A layer handed to an accelerator: its pixels and what changed in them in
/// place since they were last uploaded ([`crate::Layer::changes`]).
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub pixels: &'a Arc<Pixels>,
    pub pending: Option<Changes>,
}

/// A smooth displacement on a grid: node (i, j) at `origin + (i, j)·cell`,
/// sampled bilinearly, clamped to the edge nodes (see `ops::stitch::Field`).
#[derive(Clone, Copy)]
pub struct GridField<'a> {
    pub origin: [f32; 2],
    pub cell: f32,
    pub w: u32,
    pub h: u32,
    pub d: &'a [[f32; 2]],
}

/// Renders `rect` (fixed-layer coordinates, pixel centers at integers) of
/// the moving layer warped onto the fixed one, as photo stitching does:
/// for a fixed-layer point p, `p += flow(p)`, `m = hinv(p − field(p))`, and
/// the moving layer is sampled bilinearly (premultiplied) at m, transparent
/// when m is behind the horizon (w ≤ 1e-9) or outside `quad_moving`. With
/// `fixed`, its pixel (transparent outside `quad_fixed`) is drawn over that
/// ("over", straight alpha), except where `blend` applies. The result is
/// straight alpha in `depth`.
/// See `ops::stitch::render_cpu` for the reference.
pub struct StitchWarp<'a> {
    /// Blend the overlap instead of drawing the fixed layer over it.
    pub blend: Option<StitchBlend<'a>>,
    pub moving: Source<'a>,
    pub fixed: Option<Source<'a>>,
    pub hinv: [f64; 9],
    pub field: GridField<'a>,
    pub flow: Option<GridField<'a>>,
    pub quad_moving: Option<[[f32; 2]; 4]>,
    pub quad_fixed: Option<[[f32; 2]; 4]>,
    pub rect: crate::geom::Rect,
    pub depth: crate::pixel::Depth,
}

static ACCEL: OnceLock<Box<dyn Accelerator>> = OnceLock::new();
static ENABLED: AtomicBool = AtomicBool::new(true);

/// Registers the accelerator (once; later calls are ignored).
pub fn register(a: Box<dyn Accelerator>) {
    ACCEL.set(a).ok();
}

/// Turns the accelerator on or off (it stays registered).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// The registered accelerator, when enabled.
pub fn get() -> Option<&'static dyn Accelerator> {
    ACCEL.get().filter(|_| ENABLED.load(Ordering::Relaxed)).map(|b| b.as_ref())
}

/// Whether an accelerator is registered (enabled or not).
pub fn available() -> Option<String> {
    ACCEL.get().map(|a| a.name())
}

/// Views a channel buffer as [`ImageData`]. (Takes the `Vec` itself: that
/// is the type the downcast can see.)
#[allow(clippy::ptr_arg)]
pub fn data_of<T: Channel>(data: &Vec<T>) -> ImageData<'_> {
    let any = data as &dyn Any;
    if let Some(d) = any.downcast_ref::<Vec<u8>>() {
        ImageData::U8(d)
    } else if let Some(d) = any.downcast_ref::<Vec<u16>>() {
        ImageData::U16(d)
    } else {
        ImageData::F32(any.downcast_ref::<Vec<f32>>().expect("u8, u16 or f32 channels"))
    }
}

/// Takes an accelerator result back as channel values (`None` if the depth
/// doesn't match).
pub fn out_as<T: Channel>(out: ImageOut) -> Option<Vec<T>> {
    let b: Box<dyn Any> = match out {
        ImageOut::U8(v) => Box::new(v),
        ImageOut::U16(v) => Box::new(v),
        ImageOut::F32(v) => Box::new(v),
    };
    b.downcast::<Vec<T>>().ok().map(|v| *v)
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
    pub rect: crate::geom::Rect,
    pub bg_fixed: GridImage<'a>,
    pub bg_moving: GridImage<'a>,
    pub weights: GridImage<'a>,
}

/// Photo stitching's analysis of the overlap `warp.rect` (warp has the
/// fixed layer and no blend): per 2×2 block (half size, row-major,
/// ⌈w/2⌉ × ⌈h/2⌉), two words, the first for the fixed layer and the second
/// for the warped moving one: `avg | min << 8 | valid << 16`. For each pixel
/// of the block inside the rect, its reflectance is the darkest channel
/// divided by the background (`bg_fixed` / `bg_moving`, at least 1e-3),
/// clamped to 0..1, or 1 where the pixel isn't opaque (alpha < 0.99); avg
/// and min are their mean and minimum × 255 (truncated); valid is 1 when
/// every pixel of the block is opaque. See `ops::stitch::analyze_cpu`.
pub struct StitchAnalyze<'a> {
    pub warp: StitchWarp<'a>,
    pub bg_fixed: GridImage<'a>,
    pub bg_moving: GridImage<'a>,
}
