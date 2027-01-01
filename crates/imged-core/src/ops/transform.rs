//! Geometric transforms: flips, rotations, resampling, perspective tilt and shear.
//!
//! Layer-level functions take a buffer and return a new buffer plus the
//! offset change. Document-level functions in this module apply them to the
//! active layers or the whole image.

use rayon::prelude::*;

use crate::buffer::Buffer;
use crate::document::Document;
use crate::geom::{Rect, Vec2};
use crate::map_pixels;
use crate::mask::Mask;
use crate::pixel::{premultiply, unpremultiply, Channel};
use crate::pixels::Pixels;
use crate::layer::LayerId;
use std::collections::HashMap;

/// What a transform or filter applies to: the active layer (or group),
/// every layer and the canvas, or the selected part of the active layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Layer,
    Image,
    /// Acts like `Layer` when nothing is selected.
    Selection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeFilter {
    Nearest,
    Bilinear,
    Bicubic,
    Lanczos3,
}

impl ResizeFilter {
    pub const ALL: [ResizeFilter; 4] =
        [ResizeFilter::Nearest, ResizeFilter::Bilinear, ResizeFilter::Bicubic, ResizeFilter::Lanczos3];

    pub fn label(self) -> &'static str {
        match self {
            ResizeFilter::Nearest => "Nearest (pixel art)",
            ResizeFilter::Bilinear => "Bilinear",
            ResizeFilter::Bicubic => "Bicubic",
            ResizeFilter::Lanczos3 => "Lanczos",
        }
    }

    fn support(self) -> f32 {
        match self {
            ResizeFilter::Nearest => 0.5,
            ResizeFilter::Bilinear => 1.0,
            ResizeFilter::Bicubic => 2.0,
            ResizeFilter::Lanczos3 => 3.0,
        }
    }

    fn weight(self, x: f32) -> f32 {
        let x = x.abs();
        match self {
            ResizeFilter::Nearest => {
                if x < 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            ResizeFilter::Bilinear => (1.0 - x).max(0.0),
            ResizeFilter::Bicubic => {
                // Catmull-Rom (a = -0.5)
                let a = -0.5;
                if x < 1.0 {
                    (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
                } else if x < 2.0 {
                    a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
                } else {
                    0.0
                }
            }
            ResizeFilter::Lanczos3 => {
                if x < 1e-6 {
                    1.0
                } else if x < 3.0 {
                    let px = std::f32::consts::PI * x;
                    3.0 * px.sin() * (px / 3.0).sin() / (px * px)
                } else {
                    0.0
                }
            }
        }
    }
}

// ----- simple layer transforms ------------------------------------------

pub fn flip_h<T: Channel>(b: &Buffer<T>) -> Buffer<T> {
    let w = b.width;
    Buffer::from_fn(b.width, b.height, |x, y| b.get(w - 1 - x, y))
}

pub fn flip_v<T: Channel>(b: &Buffer<T>) -> Buffer<T> {
    let h = b.height;
    Buffer::from_fn(b.width, b.height, |x, y| b.get(x, h - 1 - y))
}

pub fn rotate90<T: Channel>(b: &Buffer<T>, clockwise: bool) -> Buffer<T> {
    let (w, h) = (b.width, b.height);
    if clockwise {
        Buffer::from_fn(h, w, |x, y| b.get(y, h - 1 - x))
    } else {
        Buffer::from_fn(h, w, |x, y| b.get(w - 1 - y, x))
    }
}

pub fn rotate180<T: Channel>(b: &Buffer<T>) -> Buffer<T> {
    let (w, h) = (b.width, b.height);
    Buffer::from_fn(w, h, |x, y| b.get(w - 1 - x, h - 1 - y))
}

/// Builds `out_rect` (in the same coordinate frame as `inverse`'s output)
/// by mapping each output pixel center back into `src` coordinates.
pub fn warp_inverse<T: Channel>(
    src: &Buffer<T>,
    out_rect: Rect,
    smooth: bool,
    inverse: impl Fn(f32, f32) -> Option<(f32, f32)> + Sync,
) -> Buffer<T> {
    Buffer::from_fn(out_rect.w, out_rect.h, |x, y| {
        let (cx, cy) = (out_rect.x as f32 + x as f32 + 0.5, out_rect.y as f32 + y as f32 + 0.5);
        match inverse(cx, cy) {
            Some((sx, sy)) if smooth => src.sample_bilinear(sx, sy),
            Some((sx, sy)) => src.sample_nearest(sx, sy),
            None => [0.0; 4],
        }
    })
}

/// Rotates by `degrees` (counter-clockwise on screen) around the buffer's
/// center. Returns the expanded buffer and the shift of its top-left corner.
pub fn rotate<T: Channel>(b: &Buffer<T>, degrees: f32, smooth: bool) -> (Buffer<T>, (i32, i32)) {
    let (w, h) = (b.width as f32, b.height as f32);
    let c = Vec2::new(w / 2.0, h / 2.0);
    // Screen y points down, so a visually counter-clockwise rotation is -angle.
    let a = -degrees.to_radians();
    let corners = [Vec2::new(0.0, 0.0), Vec2::new(w, 0.0), Vec2::new(w, h), Vec2::new(0.0, h)]
        .map(|p| c + (p - c).rotate(a));
    let out = bounds_of(&corners);
    let warped = warp_inverse(b, out, smooth, |x, y| {
        let p = c + (Vec2::new(x, y) - c).rotate(-a);
        Some((p.x, p.y))
    });
    (warped, (out.x, out.y))
}

fn bounds_of(points: &[Vec2]) -> Rect {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in points {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    // Snap away from tiny float noise so axis-aligned results stay exact.
    let r = |v: f32| (v * 1000.0).round() / 1000.0;
    Rect::covering(r(x0), r(y0), r(x1), r(y1))
}

/// Resamples to `nw` x `nh` with a separable filter in premultiplied space.
pub fn resize<T: Channel>(b: &Buffer<T>, nw: u32, nh: u32, filter: ResizeFilter) -> Buffer<T> {
    let (nw, nh) = (nw.max(1), nh.max(1));
    if b.width == 0 || b.height == 0 {
        return Buffer::new(nw, nh);
    }
    if filter == ResizeFilter::Nearest {
        let (sx, sy) = (b.width as f32 / nw as f32, b.height as f32 / nh as f32);
        return Buffer::from_fn(nw, nh, |x, y| {
            let px = (((x as f32 + 0.5) * sx) as u32).min(b.width - 1);
            let py = (((y as f32 + 0.5) * sy) as u32).min(b.height - 1);
            b.get(px, py)
        });
    }
    if let Some(a) = crate::accel::get() {
        let pack = |ws: Vec<(usize, Vec<f32>)>| {
            let mut aw = crate::accel::AxisWeights { starts: Vec::new(), offsets: vec![0], weights: Vec::new() };
            for (lo, w) in ws {
                aw.starts.push(lo as u32);
                aw.weights.extend(w);
                aw.offsets.push(aw.weights.len() as u32);
            }
            aw
        };
        let horiz = pack(axis_weights(b.width as usize, nw as usize, filter));
        let vert = pack(axis_weights(b.height as usize, nh as usize, filter));
        let out = a
            .resize(b.width, b.height, crate::accel::data_of(&b.data), &horiz, &vert)
            .and_then(crate::accel::out_as::<T>);
        if let Some(data) = out.filter(|d| d.len() == nw as usize * nh as usize * 4) {
            return Buffer { width: nw, height: nh, data };
        }
    }
    resize_cpu(b, nw, nh, filter)
}

/// [`resize`] on the CPU (the reference for accelerators).
pub fn resize_cpu<T: Channel>(b: &Buffer<T>, nw: u32, nh: u32, filter: ResizeFilter) -> Buffer<T> {
    let (nw, nh) = (nw.max(1), nh.max(1));
    if b.width == 0 || b.height == 0 {
        return Buffer::new(nw, nh);
    }
    let src: Vec<[f32; 4]> = b
        .data
        .par_chunks(4)
        .map(|d| premultiply([d[0].to_f32(), d[1].to_f32(), d[2].to_f32(), d[3].to_f32()]))
        .collect();
    let horiz = resample_axis(&src, b.width as usize, b.height as usize, nw as usize, true, filter);
    let both = resample_axis(&horiz, nw as usize, b.height as usize, nh as usize, false, filter);
    let mut out = Buffer::<T>::new(nw, nh);
    out.data.par_chunks_mut(4).zip(both.par_iter()).for_each(|(d, p)| {
        let mut p = *p;
        p[3] = p[3].clamp(0.0, 1.0);
        let u = unpremultiply(p);
        for c in 0..4 {
            d[c] = T::from_f32(u[c]);
        }
    });
    out
}

/// Weights for each output coordinate: (first source index, weights).
pub fn axis_weights(src_len: usize, dst_len: usize, filter: ResizeFilter) -> Vec<(usize, Vec<f32>)> {
    let scale = src_len as f32 / dst_len as f32;
    let fscale = scale.max(1.0); // widen the filter when downscaling
    let support = filter.support() * fscale;
    (0..dst_len)
        .map(|i| {
            let center = (i as f32 + 0.5) * scale;
            let lo = ((center - support).floor() as isize).max(0) as usize;
            let hi = ((center + support).ceil() as usize).min(src_len);
            let mut w: Vec<f32> = (lo..hi)
                .map(|j| filter.weight((j as f32 + 0.5 - center) / fscale))
                .collect();
            let s: f32 = w.iter().sum();
            if s.abs() > 1e-9 {
                w.iter_mut().for_each(|v| *v /= s);
            }
            (lo, w)
        })
        .collect()
}

fn resample_axis(
    src: &[[f32; 4]],
    w: usize,
    h: usize,
    new_len: usize,
    horizontal: bool,
    filter: ResizeFilter,
) -> Vec<[f32; 4]> {
    if horizontal {
        let weights = axis_weights(w, new_len, filter);
        let mut out = vec![[0.0f32; 4]; new_len * h];
        out.par_chunks_mut(new_len).enumerate().for_each(|(y, row)| {
            for (x, (lo, ws)) in weights.iter().enumerate() {
                let mut acc = [0.0f32; 4];
                for (k, wt) in ws.iter().enumerate() {
                    let p = src[y * w + lo + k];
                    for c in 0..4 {
                        acc[c] += p[c] * wt;
                    }
                }
                row[x] = acc;
            }
        });
        out
    } else {
        let weights = axis_weights(h, new_len, filter);
        let mut out = vec![[0.0f32; 4]; w * new_len];
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let (lo, ws) = &weights[y];
            for (x, cell) in row.iter_mut().enumerate() {
                let mut acc = [0.0f32; 4];
                for (k, wt) in ws.iter().enumerate() {
                    let p = src[(lo + k) * w + x];
                    for c in 0..4 {
                        acc[c] += p[c] * wt;
                    }
                }
                *cell = acc;
            }
        });
        out
    }
}

// ----- homography --------------------------------------------------------

/// 3x3 projective transform, row-major.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Homography(pub [f64; 9]);

impl Homography {
    /// x' = a·x + b·y + c,  y' = d·x + e·y + f
    pub fn affine(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> Homography {
        Homography([a, b, c, d, e, f, 0.0, 0.0, 1.0])
    }

    /// The transform undoing this one.
    pub fn inverse(&self) -> Option<Homography> {
        let m = &self.0;
        let c = [
            m[4] * m[8] - m[5] * m[7],
            m[2] * m[7] - m[1] * m[8],
            m[1] * m[5] - m[2] * m[4],
            m[5] * m[6] - m[3] * m[8],
            m[0] * m[8] - m[2] * m[6],
            m[2] * m[3] - m[0] * m[5],
            m[3] * m[7] - m[4] * m[6],
            m[1] * m[6] - m[0] * m[7],
            m[0] * m[4] - m[1] * m[3],
        ];
        let det = m[0] * c[0] + m[1] * c[3] + m[2] * c[6];
        (det.abs() > 1e-15).then(|| Homography(c.map(|v| v / det)))
    }

    /// Transform mapping `from[i]` to `to[i]` for four point pairs.
    pub fn from_points(from: [Vec2; 4], to: [Vec2; 4]) -> Option<Homography> {
        // Solve A h = b for h = (h0..h7), h8 = 1.
        let mut a = [[0.0f64; 9]; 8];
        for i in 0..4 {
            let (x, y) = (from[i].x as f64, from[i].y as f64);
            let (u, v) = (to[i].x as f64, to[i].y as f64);
            a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
            a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
        }
        // Gaussian elimination with partial pivoting.
        for col in 0..8 {
            let piv = (col..8).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
            if a[piv][col].abs() < 1e-12 {
                return None;
            }
            a.swap(col, piv);
            for row in 0..8 {
                if row != col {
                    let f = a[row][col] / a[col][col];
                    for k in col..9 {
                        a[row][k] -= f * a[col][k];
                    }
                }
            }
        }
        let mut h = [0.0f64; 9];
        for i in 0..8 {
            h[i] = a[i][8] / a[i][i];
        }
        h[8] = 1.0;
        Some(Homography(h))
    }

    pub const IDENTITY: Homography = Homography([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    /// Diagonal scaling `diag(sx, sy, 1)`.
    pub fn scale(sx: f64, sy: f64) -> Homography {
        Homography([sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0])
    }

    /// `self · o` (apply `o` first).
    pub fn mul(&self, o: &Homography) -> Homography {
        let (a, b) = (&self.0, &o.0);
        let mut r = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                r[i * 3 + j] = (0..3).map(|k| a[i * 3 + k] * b[k * 3 + j]).sum();
            }
        }
        Homography(r)
    }

    /// Maps a point in double precision; `None` when it lands at or behind
    /// the horizon (w ≤ 0), i.e. outside what a camera could see.
    #[inline]
    pub fn project(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let m = &self.0;
        let w = m[6] * x + m[7] * y + m[8];
        if w <= 1e-9 {
            return None;
        }
        Some(((m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w))
    }

    pub fn apply(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        let h = &self.0;
        let (x, y) = (x as f64, y as f64);
        let w = h[6] * x + h[7] * y + h[8];
        if w.abs() < 1e-12 {
            return None;
        }
        Some((((h[0] * x + h[1] * y + h[2]) / w) as f32, ((h[3] * x + h[4] * y + h[5]) / w) as f32))
    }
}

/// Warps the whole buffer so its corners (TL, TR, BR, BL) land on `quad`
/// (in the buffer's own coordinate frame). Returns the new buffer and the
/// offset of its top-left corner relative to the old one.
pub fn warp_quad<T: Channel>(b: &Buffer<T>, quad: [Vec2; 4]) -> Option<(Buffer<T>, (i32, i32))> {
    let (w, h) = (b.width as f32, b.height as f32);
    let src = [Vec2::new(0.0, 0.0), Vec2::new(w, 0.0), Vec2::new(w, h), Vec2::new(0.0, h)];
    let inv = Homography::from_points(quad, src)?;
    let out = bounds_of(&quad);
    if out.is_empty() || out.area() > 400_000_000 {
        return None;
    }
    let warped = warp_inverse(b, out, true, |x, y| {
        let (sx, sy) = inv.apply(x, y)?;
        // Reject the mirrored solution behind the projection center.
        (sx > -1.0 && sy > -1.0 && sx < w + 1.0 && sy < h + 1.0).then_some((sx, sy))
    });
    Some((warped, (out.x, out.y)))
}

/// An edge of a rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    Top,
    Right,
    Bottom,
    Left,
}

impl Edge {
    pub const ALL: [Edge; 4] = [Edge::Top, Edge::Right, Edge::Bottom, Edge::Left];

    pub fn label(self) -> &'static str {
        match self {
            Edge::Top => "Top",
            Edge::Right => "Right",
            Edge::Bottom => "Bottom",
            Edge::Left => "Left",
        }
    }

    /// Indices of this edge's two corners in TL, TR, BR, BL order.
    pub fn corners(self) -> (usize, usize) {
        match self {
            Edge::Top => (0, 1),
            Edge::Right => (1, 2),
            Edge::Bottom => (2, 3),
            Edge::Left => (3, 0),
        }
    }

    pub fn opposite(self) -> Edge {
        match self {
            Edge::Top => Edge::Bottom,
            Edge::Bottom => Edge::Top,
            Edge::Left => Edge::Right,
            Edge::Right => Edge::Left,
        }
    }

    /// Unit vector pointing from the opposite edge toward this one.
    pub fn outward(self) -> Vec2 {
        match self {
            Edge::Top => Vec2::new(0.0, -1.0),
            Edge::Bottom => Vec2::new(0.0, 1.0),
            Edge::Left => Vec2::new(-1.0, 0.0),
            Edge::Right => Vec2::new(1.0, 0.0),
        }
    }

    /// Unit vector along the edge.
    pub fn along(self) -> Vec2 {
        self.outward().perp()
    }
}

pub fn rect_corners(w: f32, h: f32) -> [Vec2; 4] {
    [Vec2::new(0.0, 0.0), Vec2::new(w, 0.0), Vec2::new(w, h), Vec2::new(0.0, h)]
}

/// Corners after tilting a `w` x `h` image in 3D: it hinges on the edge
/// opposite `edge`, and `edge` swings away from the viewer by `degrees`
/// (negative swings it toward the viewer). `focal` is the camera distance in
/// pixels; smaller means stronger perspective.
pub fn tilt_quad(w: f32, h: f32, edge: Edge, degrees: f32, focal: f32) -> [Vec2; 4] {
    let corners = rect_corners(w, h);
    let center = Vec2::new(w / 2.0, h / 2.0);
    let n = edge.outward();
    let hinge = corners[edge.opposite().corners().0];
    let theta = degrees.to_radians();
    let f = focal.max(1.0);
    corners.map(|p| {
        let d = (p - hinge).dot(n); // distance from the hinge line
        let along = p - n * d; // projection onto the hinge line
        let rotated = along + n * (d * theta.cos());
        let z = d * theta.sin();
        let s = f / (f + z).max(f * 0.05);
        center + (rotated - center) * s
    })
}

/// Finds the tilt angle whose projected `edge` midpoint lands on `target`
/// (buffer coords), for interactive dragging. Dragging the edge inward
/// tilts it away from the viewer; dragging it outward tilts it toward them.
pub fn tilt_angle_for(w: f32, h: f32, edge: Edge, focal: f32, target: Vec2) -> f32 {
    let (a, b) = edge.corners();
    let n = edge.outward();
    // Signed position of the projected edge along its outward normal, relative to the target.
    let offset = |deg: f32| {
        let q = tilt_quad(w, h, edge, deg, focal);
        ((q[a] + q[b]) * 0.5 - target).dot(n)
    };
    let start = offset(0.0);
    if start.abs() < 1e-3 {
        return 0.0;
    }
    // Inward drag (edge is outside the target) → positive angles.
    let dir: f32 = if start > 0.0 { 1.0 } else { -1.0 };
    let step: f32 = 0.25 * dir;
    let mut prev = (0.0f32, start);
    let mut best = prev;
    let mut deg = step;
    while deg.abs() <= 80.0 {
        let o = offset(deg);
        if o.abs() < best.1.abs() {
            best = (deg, o);
        }
        if o.signum() != prev.1.signum() {
            // Bracketed the first crossing: bisect it.
            let (mut lo, mut hi) = (prev.0, deg);
            for _ in 0..30 {
                let mid = (lo + hi) / 2.0;
                if offset(mid).signum() == prev.1.signum() {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return (lo + hi) / 2.0;
        }
        prev = (deg, o);
        deg += step;
    }
    best.0
}

/// Corners after sliding `edge` along itself by `amount` pixels while the
/// opposite edge stays fixed (a parallelogram).
pub fn shear_quad(w: f32, h: f32, edge: Edge, amount: f32) -> [Vec2; 4] {
    let mut q = rect_corners(w, h);
    let (a, b) = edge.corners();
    let d = edge.along() * amount;
    q[a] = q[a] + d;
    q[b] = q[b] + d;
    q
}

pub fn warp_pixels(px: &Pixels, quad: [Vec2; 4]) -> Option<(Pixels, (i32, i32))> {
    match px {
        Pixels::U8(b) => warp_quad(b, quad).map(|(o, d)| (Pixels::U8(o), d)),
        Pixels::U16(b) => warp_quad(b, quad).map(|(o, d)| (Pixels::U16(o), d)),
        Pixels::F32(b) => warp_quad(b, quad).map(|(o, d)| (Pixels::F32(o), d)),
    }
}

// ----- document-level ----------------------------------------------------

/// The scope actually used: `Selection` without a selection acts like `Layer`.
pub fn effective_scope(doc: &Document, scope: Scope) -> Scope {
    if scope == Scope::Selection && doc.selection.is_none() {
        Scope::Layer
    } else {
        scope
    }
}

/// Layers a transform with this scope changes (filter layers too: their
/// pixels are the mask).
pub fn scope_layers(doc: &Document, scope: Scope) -> Vec<LayerId> {
    let ids = match effective_scope(doc, scope) {
        Scope::Layer | Scope::Selection => doc.targets(),
        Scope::Image => doc.layers.iter().map(|l| l.id).collect(),
    };
    ids.into_iter().filter(|id| doc.layer(*id).is_some()).collect()
}

/// The rectangle a transform with this scope is relative to (what its
/// corners, center and anchors refer to): the active layer/group's bounds,
/// the canvas, or the selection's bounds.
pub fn scope_pivot(doc: &Document, scope: Scope) -> Rect {
    match effective_scope(doc, scope) {
        Scope::Layer => scope_layers(doc, Scope::Layer)
            .iter()
            .filter_map(|id| doc.layer(*id))
            .fold(Rect::default(), |a, l| a.union(&l.bounds())),
        Scope::Image => doc.canvas_rect(),
        Scope::Selection => doc.selection.as_ref().and_then(|m| m.bounds()).unwrap_or_default(),
    }
}

/// The result of a transform, computed without touching the document, so it
/// can be shown as a preview and applied later.
pub struct Plan {
    pub label: &'static str,
    /// New pixels and offset per changed layer (current canvas coordinates).
    pub layers: Vec<(LayerId, Pixels, (i32, i32))>,
    /// New canvas rectangle in current canvas coordinates, if it changes.
    pub canvas: Option<Rect>,
    /// The transformed selection (selection scope).
    pub selection: Option<Mask>,
}

impl Plan {
    /// Shows the plan as a live preview.
    pub fn preview(&self, doc: &mut Document) {
        doc.clear_preview();
        for (id, px, off) in &self.layers {
            doc.set_preview(*id, std::sync::Arc::new(px.clone()), *off);
        }
    }

    /// Applies the plan as one undo step.
    pub fn apply(self, doc: &mut Document) -> bool {
        if self.layers.is_empty() && self.canvas.is_none() && self.selection.is_none() {
            return false;
        }
        doc.clear_preview();
        if self.canvas.is_none() && self.selection.is_none() {
            let ids: Vec<LayerId> = self.layers.iter().map(|r| r.0).collect();
            let results = self.layers;
            return doc.edit_layers(&ids, self.label, |l| {
                results.iter().find(|r| r.0 == l.id).map(|(_, px, off)| (px.clone(), *off))
            });
        }
        let mut results: HashMap<LayerId, (Pixels, (i32, i32))> =
            self.layers.into_iter().map(|(id, px, off)| (id, (px, off))).collect();
        let canvas = self.canvas;
        let selection = self.selection;
        doc.structural(self.label, |d| {
            for l in &mut d.layers {
                if let Some((px, off)) = results.remove(&l.id) {
                    l.pixels = std::sync::Arc::new(px);
                    l.offset = off;
                }
            }
            if let Some(m) = selection {
                d.selection = Some(std::sync::Arc::new(m));
            }
            if let Some(c) = canvas {
                for l in &mut d.layers {
                    l.offset = (l.offset.0 - c.x, l.offset.1 - c.y);
                }
                d.width = c.w;
                d.height = c.h;
            }
            true
        })
    }
}

/// Crops a layer to its painted pixels (keeps it as is when fully transparent).
pub fn trimmed(px: Pixels, off: (i32, i32)) -> (Pixels, (i32, i32)) {
    match px.opaque_bounds() {
        Some(b) if b != px.rect() => (px.crop(b), (off.0 + b.x, off.1 + b.y)),
        _ => (px, off),
    }
}

/// `px` (at `off`) with every pixel's alpha multiplied by `f(mask value)`.
fn masked(px: &Pixels, off: (i32, i32), mask: &Mask, f: impl Fn(f32) -> f32) -> Pixels {
    map_pixels!(px, b => mask_buffer(b, off, mask, &f))
}

fn mask_buffer<T: Channel>(b: &Buffer<T>, off: (i32, i32), mask: &Mask, f: &impl Fn(f32) -> f32) -> Buffer<T> {
    let mut out = b.clone();
    for y in 0..b.height {
        for x in 0..b.width {
            let k = f(mask.get(x as i32 + off.0, y as i32 + off.1));
            if k < 1.0 {
                let i = (y as usize * b.width as usize + x as usize) * 4 + 3;
                out.data[i] = T::from_f32(out.data[i].to_f32() * k.max(0.0));
            }
        }
    }
    out
}

/// A selection mask as a pixel buffer (coverage in alpha), for transforming
/// it like a layer.
fn mask_pixels(m: &Mask) -> (Pixels, (i32, i32)) {
    let b = Buffer::<f32>::from_fn(m.rect.w, m.rect.h, |x, y| {
        [1.0, 1.0, 1.0, m.get(m.rect.x + x as i32, m.rect.y + y as i32)]
    });
    (Pixels::F32(b), (m.rect.x, m.rect.y))
}

fn pixels_mask(px: &Pixels, off: (i32, i32)) -> Mask {
    let r = Rect::new(off.0, off.1, px.width(), px.height());
    let mut m = Mask::new(r);
    for y in 0..r.h {
        for x in 0..r.w {
            let a = px.get(x, y)[3];
            if a > 0.0 {
                m.set(r.x + x as i32, r.y + y as i32, a.min(1.0));
            }
        }
    }
    m
}

/// Plans a per-piece transform. `f` maps (pixels, offset, pivot) to new
/// pixels and offset, in canvas coordinates.
/// * Layer scope: each pixel layer of the active layer/group is transformed
///   relative to their combined bounds.
/// * Image scope: every pixel layer, relative to the canvas (which stays).
/// * Selection scope: only the selected part of the active layer/group is
///   transformed (relative to the selection's bounds) and laid over the
///   rest; the selection is transformed with it.
fn plan_pieces(
    doc: &Document,
    scope: Scope,
    label: &'static str,
    trim: bool,
    f: impl Fn(&Pixels, (i32, i32), Rect) -> Option<(Pixels, (i32, i32))>,
) -> Option<Plan> {
    let scope = effective_scope(doc, scope);
    let pivot = scope_pivot(doc, scope);
    if pivot.is_empty() {
        return None;
    }
    let ids = scope_layers(doc, scope);
    let mut layers = Vec::new();
    let mut selection = None;
    match scope {
        Scope::Layer | Scope::Image => {
            for id in ids {
                let l = doc.layer(id)?;
                let (px, off) = f(&l.pixels, l.offset, pivot)?;
                let (px, off) = if trim { trimmed(px, off) } else { (px, off) };
                layers.push((id, px, off));
            }
        }
        Scope::Selection => {
            let mask = doc.selection.clone()?;
            for id in ids {
                let l = doc.layer(id)?;
                let inside = masked(&l.pixels, l.offset, &mask, |m| m);
                let Some(ib) = inside.opaque_bounds() else { continue };
                let piece = inside.crop(ib);
                let poff = (l.offset.0 + ib.x, l.offset.1 + ib.y);
                let (tp, toff) = f(&piece, poff, pivot)?;
                let rest = masked(&l.pixels, l.offset, &mask, |m| 1.0 - m);
                let views = [
                    crate::composite::LayerView::pixels(&rest, l.offset, 1.0),
                    crate::composite::LayerView::pixels(&tp, toff, 1.0),
                ];
                let area = l.bounds().union(&Rect::new(toff.0, toff.1, tp.width(), tp.height()));
                let merged = Pixels::from_f32(&crate::composite::composite_views(&views, area, None), l.depth());
                let (px, off) = trimmed(merged, (area.x, area.y));
                layers.push((id, px, off));
            }
            let (mp, moff) = mask_pixels(&mask);
            if let Some((tp, toff)) = f(&mp, moff, pivot) {
                selection = Some(pixels_mask(&tp, toff));
            }
        }
    }
    Some(Plan { label, layers, canvas: None, selection })
}

pub fn flip(doc: &mut Document, horizontal: bool, scope: Scope) -> bool {
    let label = if horizontal { "Flip horizontal" } else { "Flip vertical" };
    let f = |p: &Pixels| if horizontal { map_pixels!(p, b => flip_h(b)) } else { map_pixels!(p, b => flip_v(b)) };
    match effective_scope(doc, scope) {
        Scope::Image => {
            let (w, h) = (doc.width as i32, doc.height as i32);
            doc.transform_all(label, (doc.width, doc.height), |l| {
                let b = l.bounds();
                let off = if horizontal { (w - b.right(), b.y) } else { (b.x, h - b.bottom()) };
                (f(&l.pixels), off)
            })
        }
        s => plan_pieces(doc, s, label, false, |px, off, pv| {
            let (w, h) = (px.width() as i32, px.height() as i32);
            let o = if horizontal { (2 * pv.x + pv.w as i32 - off.0 - w, off.1) } else { (off.0, 2 * pv.y + pv.h as i32 - off.1 - h) };
            Some((f(px), o))
        })
        .is_some_and(|p| p.apply(doc)),
    }
}

/// Rotates by a multiple of 90° (`quarter_turns_cw` in 1..=3).
pub fn rotate_quarter(doc: &mut Document, quarter_turns_cw: u32, scope: Scope) -> bool {
    let q = quarter_turns_cw % 4;
    if q == 0 {
        return false;
    }
    let label = match q {
        1 => "Rotate 90° clockwise",
        2 => "Rotate 180°",
        _ => "Rotate 90° counter-clockwise",
    };
    let f = move |p: &Pixels| match q {
        1 => map_pixels!(p, b => rotate90(b, true)),
        2 => map_pixels!(p, b => rotate180(b)),
        _ => map_pixels!(p, b => rotate90(b, false)),
    };
    match effective_scope(doc, scope) {
        Scope::Image => {
            let (w, h) = (doc.width as i32, doc.height as i32);
            let size = if q == 2 { (doc.width, doc.height) } else { (doc.height, doc.width) };
            doc.transform_all(label, size, |l| {
                let b = l.bounds();
                let off = match q {
                    1 => (h - b.bottom(), b.x),
                    2 => (w - b.right(), h - b.bottom()),
                    _ => (b.y, w - b.right()),
                };
                (f(&l.pixels), off)
            })
        }
        s => plan_pieces(doc, s, label, false, |px, off, pv| {
            // Around the pivot's center, in doubled coordinates.
            let (cx2, cy2) = (2 * pv.x + pv.w as i32, 2 * pv.y + pv.h as i32);
            let (x0, y0) = off;
            let (x1, y1) = (x0 + px.width() as i32, y0 + px.height() as i32);
            let o = match q {
                1 => ((cx2 + cy2).div_euclid(2) - y1, x0 + (cy2 - cx2).div_euclid(2)),
                2 => (cx2 - x1, cy2 - y1),
                _ => (y0 + (cx2 - cy2).div_euclid(2), (cx2 + cy2).div_euclid(2) - x1),
            };
            Some((f(px), o))
        })
        .is_some_and(|p| p.apply(doc)),
    }
}

/// Rotation by `degrees` (counter-clockwise) around `center` (canvas
/// coords; `None` = the middle of the scope's pivot rectangle). For the
/// whole image the canvas grows to fit (the center then only shifts the
/// result, so it is ignored). Rotated layers are trimmed to their painted
/// pixels.
pub fn plan_rotate(doc: &Document, degrees: f32, smooth: bool, scope: Scope, center: Option<Vec2>) -> Option<Plan> {
    if degrees.rem_euclid(360.0).abs() < 1e-4 {
        return None;
    }
    let a = -degrees.to_radians();
    let rotate_piece = |px: &Pixels, off: (i32, i32), c: Vec2| {
        let (ox, oy) = (off.0 as f32, off.1 as f32);
        let rot = |p: Vec2| c + (p - c).rotate(a);
        let out = bounds_of(&rect_corners(px.width() as f32, px.height() as f32).map(|p| rot(p + Vec2::new(ox, oy))));
        let inv = |x: f32, y: f32| {
            let p = c + (Vec2::new(x, y) - c).rotate(-a);
            Some((p.x - ox, p.y - oy))
        };
        let px = map_pixels!(px, b => warp_inverse(b, out, smooth, inv));
        trimmed(px, (out.x, out.y))
    };
    if effective_scope(doc, scope) == Scope::Image {
        let r = doc.canvas_rect();
        let c = Vec2::new(r.w as f32 / 2.0, r.h as f32 / 2.0);
        let canvas = bounds_of(&rect_corners(r.w as f32, r.h as f32).map(|p| c + (p - c).rotate(a)));
        let layers = scope_layers(doc, scope)
            .iter()
            .filter_map(|id| doc.layer(*id))
            .map(|l| {
                let (px, off) = rotate_piece(&l.pixels, l.offset, c);
                (l.id, px, off)
            })
            .collect();
        return Some(Plan { label: "Rotate image", layers, canvas: Some(canvas), selection: None });
    }
    plan_pieces(doc, scope, "Rotate", true, |px, off, pv| Some(rotate_piece(px, off, center.unwrap_or_else(|| rect_center(pv)))))
}

/// Scales a piece so the rectangle `from` maps onto `to`.
fn scale_piece(px: &Pixels, off: (i32, i32), from: Rect, to: Rect, filter: ResizeFilter) -> (Pixels, (i32, i32)) {
    let sx = to.w as f64 / from.w.max(1) as f64;
    let sy = to.h as f64 / from.h.max(1) as f64;
    let b = Rect::new(off.0, off.1, px.width(), px.height());
    let x0 = to.x + ((b.x - from.x) as f64 * sx).round() as i32;
    let y0 = to.y + ((b.y - from.y) as f64 * sy).round() as i32;
    let x1 = to.x + ((b.right() - from.x) as f64 * sx).round() as i32;
    let y1 = to.y + ((b.bottom() - from.y) as f64 * sy).round() as i32;
    let (w, h) = ((x1 - x0).max(1) as u32, (y1 - y0).max(1) as u32);
    (map_pixels!(px, p => resize(p, w, h, filter)), (x0, y0))
}

/// Resize to `nw` × `nh`: the active layer/group or the selection (keeping
/// its top-left), or the whole image with its canvas.
pub fn plan_resize(doc: &Document, nw: u32, nh: u32, filter: ResizeFilter, scope: Scope) -> Option<Plan> {
    if nw == 0 || nh == 0 {
        return None;
    }
    let from = scope_pivot(doc, scope);
    if from.is_empty() || (from.w, from.h) == (nw, nh) {
        return None;
    }
    plan_resize_to(doc, Rect::new(from.x, from.y, nw, nh), filter, scope)
}

/// Scales so the scope's pivot rectangle becomes `to` (canvas coords). For
/// the whole image, the canvas is resized to `to`'s size.
pub fn plan_resize_to(doc: &Document, to: Rect, filter: ResizeFilter, scope: Scope) -> Option<Plan> {
    let from = scope_pivot(doc, scope);
    if from.is_empty() || to.is_empty() || from == to {
        return None;
    }
    if effective_scope(doc, scope) == Scope::Image {
        let to = Rect::new(0, 0, to.w, to.h);
        if (from.w, from.h) == (to.w, to.h) {
            return None;
        }
        let layers = scope_layers(doc, scope)
            .iter()
            .filter_map(|id| doc.layer(*id))
            .map(|l| {
                let (px, off) = scale_piece(&l.pixels, l.offset, from, to, filter);
                (l.id, px, off)
            })
            .collect();
        return Some(Plan { label: "Resize image", layers, canvas: Some(to), selection: None });
    }
    plan_pieces(doc, scope, "Resize", false, |px, off, pv| Some(scale_piece(px, off, pv, to, filter)))
}

/// Warps the scope's pivot rectangle onto `quad` (canvas coords, corners
/// TL, TR, BR, BL); results are trimmed.
pub fn plan_warp(doc: &Document, label: &'static str, quad: [Vec2; 4], scope: Scope) -> Option<Plan> {
    let pivot = scope_pivot(doc, scope);
    if pivot.is_empty() {
        return None;
    }
    let src = rect_corners(pivot.w as f32, pivot.h as f32).map(|p| p + Vec2::new(pivot.x as f32, pivot.y as f32));
    let fwd = Homography::from_points(src, quad)?;
    plan_pieces(doc, scope, label, true, |px, off, _| {
        // Each piece goes through the same canvas-space homography.
        let (lx, ly) = (off.0 as f32, off.1 as f32);
        let lq = rect_corners(px.width() as f32, px.height() as f32).map(|p| {
            let (x, y) = fwd.apply(p.x + lx, p.y + ly).unwrap_or((p.x + lx, p.y + ly));
            Vec2::new(x - lx, y - ly)
        });
        let (out, d) = warp_pixels(px, lq)?;
        Some((out, (off.0 + d.0, off.1 + d.1)))
    })
}

/// Whether the corners form a proper four-sided shape: convex, not folded
/// over itself and not flat. (Turned or mirrored is fine.)
pub fn is_convex_quad(q: &[Vec2; 4]) -> bool {
    let turn = |i: usize| {
        let (a, b, c) = (q[i], q[(i + 1) % 4], q[(i + 2) % 4]);
        let (u, v) = (b - a, c - b);
        // The sine of the turn, so the size of the shape doesn't matter.
        (u.x * v.y - u.y * v.x) / (u.len() * v.len()).max(1e-6)
    };
    let t: [f32; 4] = std::array::from_fn(turn);
    t.iter().all(|s| *s > 1e-3) || t.iter().all(|s| *s < -1e-3)
}

/// The longer of each pair of opposite sides (width, height).
fn quad_sides(quad: &[Vec2; 4]) -> (f64, f64) {
    let side = |a: usize, b: usize| (quad[a] - quad[b]).len() as f64;
    (side(0, 1).max(side(3, 2)).max(1.0), side(0, 3).max(side(1, 2)).max(1.0))
}

/// The size for making a marked area a rectangle: its real proportions, and
/// large enough to keep all detail. `photo` is the whole photo's area.
///
/// Seen at an angle, a page's sides don't show its proportions, but how they
/// converge tells how the page is tilted (Zhang & He, "Whiteboard scanning
/// and image enhancement"). This assumes an uncropped photo: the camera
/// looked at its middle. The zoom is worked out from the corners too, when
/// both pairs of sides converge enough; else a phone's usual one is assumed.
pub fn rectified_size(quad: &[Vec2; 4], photo: Rect) -> (u32, u32) {
    let (sw, sh) = quad_sides(quad);
    let px = |v: f64| (v.round() as u32).max(1);
    let (w, h) = match real_ratio(quad, photo) {
        Some(r) => {
            let w = sw.max(sh * r);
            (w, w / r)
        }
        None => (sw, sh),
    };
    // Something no camera would see: don't make a giant of it.
    if w * h > 6.0 * sw * sh { (px(sw), px(sh)) } else { (px(w), px(h)) }
}

/// Width / height of the rectangle seen as `quad`.
fn real_ratio(quad: &[Vec2; 4], photo: Rect) -> Option<f64> {
    let size = photo.w.max(photo.h) as f64;
    if size <= 0.0 || !is_convex_quad(quad) {
        return None;
    }
    // In units of the photo's longer side, from its middle.
    let c = rect_center(photo);
    let q = quad.map(|p| Vec2::new((p.x - c.x) / size as f32, (p.y - c.y) / size as f32));
    let m = Homography::from_points(rect_corners(1.0, 1.0), q)?.0;
    // The page's directions across (a) and down (b), as the camera saw them.
    let (a, b) = ([m[0], m[3], m[6]], [m[1], m[4], m[7]]);
    // They are perpendicular, which gives the focal length.
    let f2 = -(a[0] * b[0] + a[1] * b[1]) / (a[2] * b[2]);
    let converge = (a[2] * b[2]).abs() > 2e-3;
    let f2 = if converge && (0.25..=16.0).contains(&f2) { f2 } else { 0.8 * 0.8 };
    let len2 = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1]) / f2 + v[2] * v[2];
    let r = (len2(a) / len2(b)).sqrt();
    (r.is_finite() && r > 0.0).then_some(r)
}

/// The opposite of [`plan_warp`]: the area marked by `quad` (canvas coords,
/// corners TL, TR, BR, BL) becomes a `size` rectangle, its corners the
/// rectangle's corners. What was outside it is cut off. The whole image
/// becomes the rectangle; a layer or selection is centered on the marked area.
/// `None` when the corners don't form a convex shape.
pub fn plan_rectify(doc: &Document, quad: [Vec2; 4], size: (u32, u32), scope: Scope) -> Option<Plan> {
    const MAX_AREA: u64 = 400_000_000;
    let pivot = scope_pivot(doc, scope);
    let (w, h) = size;
    if pivot.is_empty() || w == 0 || h == 0 || !is_convex_quad(&quad) {
        return None;
    }
    let image = effective_scope(doc, scope) == Scope::Image;
    let at = if image {
        (0, 0)
    } else {
        let c = (quad[0] + quad[1] + quad[2] + quad[3]) * 0.25;
        ((c.x - w as f32 / 2.0).round() as i32, (c.y - h as f32 / 2.0).round() as i32)
    };
    // Shrinking: sampled at the marked area's own size, then resized with a
    // proper filter.
    let natural = quad_sides(&quad);
    let (sw, sh) = (w.max(natural.0.round() as u32), h.max(natural.1.round() as u32));
    if sw as u64 * sh as u64 > MAX_AREA {
        return None;
    }
    let inv = Homography::from_points(rect_corners(sw as f32, sh as f32), quad)?;
    let piece = |px: &Pixels, off: (i32, i32)| {
        let (pw, ph) = (px.width() as f32, px.height() as f32);
        let out = map_pixels!(px, b => warp_inverse(b, Rect::from_size(sw, sh), true, |x, y| {
            let (x, y) = inv.apply(x, y)?;
            let (x, y) = (x - off.0 as f32, y - off.1 as f32);
            // No fading to transparent along the layer's own border.
            let inside = x >= 0.0 && y >= 0.0 && x <= pw && y <= ph;
            Some(if inside { (x.max(0.5).min(pw - 0.5), y.max(0.5).min(ph - 0.5)) } else { (x, y) })
        }));
        if (sw, sh) == (w, h) { out } else { map_pixels!(&out, b => resize(b, w, h, ResizeFilter::Bicubic)) }
    };
    let label = "Resize to rectangle";
    if image {
        let layers = scope_layers(doc, scope)
            .iter()
            .filter_map(|id| doc.layer(*id))
            .map(|l| {
                let (px, off) = trimmed(piece(&l.pixels, l.offset), at);
                (l.id, px, off)
            })
            .collect();
        return Some(Plan { label, layers, canvas: Some(Rect::from_size(w, h)), selection: None });
    }
    plan_pieces(doc, scope, label, false, |px, off, _| Some((piece(px, off), at)))
}

pub fn rotate_free(doc: &mut Document, degrees: f32, smooth: bool, scope: Scope, center: Option<Vec2>) -> bool {
    plan_rotate(doc, degrees, smooth, scope, center).is_some_and(|p| p.apply(doc))
}

/// The middle of a rectangle.
pub fn rect_center(r: Rect) -> Vec2 {
    Vec2::new(r.x as f32 + r.w as f32 / 2.0, r.y as f32 + r.h as f32 / 2.0)
}

pub fn resize_doc(doc: &mut Document, nw: u32, nh: u32, filter: ResizeFilter, scope: Scope) -> bool {
    plan_resize(doc, nw, nh, filter, scope).is_some_and(|p| p.apply(doc))
}

/// Applies a quad warp (tilt/shear/free transform).
pub fn warp_targets(doc: &mut Document, label: &'static str, quad: [Vec2; 4], scope: Scope) -> bool {
    plan_warp(doc, label, quad, scope).is_some_and(|p| p.apply(doc))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The live preview (materialized on the CPU) shows what committing gives.
    #[test]
    fn live_effects_match_plans() {
        use crate::composite::composite_document;
        use crate::Depth;
        let mut doc = Document::new(60, 50, Depth::U8, None);
        let id = doc.add_layer();
        doc.layer_mut(id).unwrap().pixels = std::sync::Arc::new(Pixels::from_f32(
            &Buffer::from_fn(30, 20, |x, y| [x as f32 / 30.0, y as f32 / 20.0, 0.5, 1.0]),
            Depth::U8,
        ));
        doc.layer_mut(id).unwrap().offset = (12, 14);
        doc.set_active(id);
        let quad = [Vec2::new(10.0, 12.0), Vec2::new(45.0, 16.0), Vec2::new(44.0, 36.0), Vec2::new(14.0, 33.0)];
        for sel in [false, true] {
            if sel {
                doc.selection = Some(std::sync::Arc::new(Mask::full(Rect::new(15, 15, 12, 10))));
            }
            let scope = if sel { Scope::Selection } else { Scope::Layer };
            for (plan, fx) in [
                (plan_rotate(&doc, 30.0, true, scope, None), live_rotate(&doc, 30.0, true, scope, None)),
                (plan_warp(&doc, "Tilt", quad, scope), live_warp(&doc, quad, scope)),
            ] {
                let all = doc.canvas_rect();
                plan.unwrap().preview(&mut doc);
                let a = composite_document(&doc, all);
                doc.clear_preview();
                doc.set_live(fx);
                doc.materialize_live();
                let b = composite_document(&doc, all);
                doc.clear_preview();
                // Premultiplied, so faint edge pixels count by their coverage.
                let pm = |d: &[f32], i: usize, k: usize| if k == 3 { d[i * 4 + 3] } else { d[i * 4 + k] * d[i * 4 + 3] };
                let worst = (0..a.data.len() / 4)
                    .flat_map(|i| (0..4).map(move |k| (i, k)))
                    .map(|(i, k)| (pm(&a.data, i, k) - pm(&b.data, i, k)).abs())
                    .fold(0.0, f32::max);
                // The plans clip the faint antialiased fringe at their output rect.
                assert!(worst < 0.05, "selection {sel}: differs by {worst}");
            }
        }
    }

    /// Warping a picture onto a quad and then making that quad a rectangle
    /// gives the picture back, without what surrounds it.
    #[test]
    fn rectify_undoes_a_warp() {
        let color = |u: f32, v: f32| [0.2 + 0.6 * u, 0.2 + 0.6 * v, 0.5 + 0.3 * (u - v), 1.0];
        let quad = [Vec2::new(40.0, 30.0), Vec2::new(150.0, 45.0), Vec2::new(165.0, 130.0), Vec2::new(25.0, 110.0)];
        let to_uv = Homography::from_points(quad, rect_corners(1.0, 1.0)).unwrap();
        // The "photo": the picture in perspective, on black.
        let photo = Buffer::<f32>::from_fn(200, 160, |x, y| match to_uv.apply(x as f32 + 0.5, y as f32 + 0.5) {
            Some((u, v)) if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) => color(u, v),
            _ => [0.0, 0.0, 0.0, 1.0],
        });
        let check = |px: &Pixels, (w, h): (u32, u32)| {
            assert_eq!((px.width(), px.height()), (w, h));
            // (The outermost pixels mix with the black around.)
            for y in 3..h - 3 {
                for x in 3..w - 3 {
                    let want = color((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
                    let got = px.get(x, y);
                    assert!((0..4).all(|k| (got[k] - want[k]).abs() < 0.02), "{x},{y}: {got:?}, not {want:?}");
                }
            }
        };
        for scope in [Scope::Layer, Scope::Image, Scope::Selection] {
            // Its own size, stretched, and shrunk.
            for size in [(141, 89), (300, 90), (60, 40)] {
                let mut d = Document::from_pixels(Pixels::F32(photo.clone()), "photo");
                if scope == Scope::Selection {
                    d.selection = Some(std::sync::Arc::new(Mask::full(d.canvas_rect())));
                }
                assert!(plan_rectify(&d, quad, size, scope).unwrap().apply(&mut d));
                check(&d.layers[0].pixels, size);
                let canvas = if scope == Scope::Image { size } else { (200, 160) };
                assert_eq!((d.width, d.height), canvas);
                assert!(d.undo());
                assert_eq!((d.width, d.height), (200, 160));
                assert!(matches!(&*d.layers[0].pixels, Pixels::F32(b) if *b == photo));
            }
        }
    }

    /// The proportions of a tilted page are found from its corners.
    #[test]
    fn rectified_size_finds_proportions() {
        let photo = Rect::new(20, 10, 4000, 3000);
        // A camera `focal` (in photo widths) looking at an A4 page turned
        // around all three axes, somewhere off the middle.
        let shot = |focal: f32, rx: f32, ry: f32, rz: f32| {
            [(-1.05, -1.485), (1.05, -1.485), (1.05, 1.485), (-1.05, 1.485)].map(|(x, y): (f32, f32)| {
                let p = Vec2::new(x, y).rotate(rz.to_radians());
                let yz = Vec2::new(p.y, 0.0).rotate(rx.to_radians());
                let xz = Vec2::new(p.x, yz.y).rotate(ry.to_radians());
                let (x, y, z) = (xz.x + 0.3, yz.x - 0.2, xz.y + 6.0 * focal);
                let f = focal * 4000.0;
                Vec2::new(2020.0 + f * x / z, 1510.0 + f * y / z)
            })
        };
        let ratio = |q: [Vec2; 4]| {
            let (w, h) = rectified_size(&q, photo);
            let (sw, sh) = quad_sides(&q);
            assert!(w as f64 + 1.0 >= sw && h as f64 + 1.0 >= sh, "{w}x{h} loses detail of {sw}x{sh}");
            w as f64 / h as f64 / (2.1 / 2.97)
        };
        for focal in [0.7, 1.0, 2.0] {
            // Both pairs of sides converge: exact, whatever the zoom.
            for (rx, ry, rz) in [(35.0, 30.0, 10.0), (-45.0, 25.0, -20.0), (20.0, -50.0, 5.0)] {
                let r = ratio(shot(focal, rx, ry, rz));
                assert!((r - 1.0).abs() < 0.02, "focal {focal}, tilt {rx} {ry} {rz}: off by {r}");
            }
            // Straight on, turned in the picture only.
            assert!((ratio(shot(focal, 0.0, 0.0, 30.0)) - 1.0).abs() < 0.01);
        }
        // Tilted one way only, the zoom can't be known: close for a phone.
        for (rx, ry) in [(40.0, 0.0), (0.0, 40.0)] {
            let r = ratio(shot(0.75, rx, ry, 0.0));
            assert!((r - 1.0).abs() < 0.08, "tilt {rx} {ry}: off by {r}");
        }
        // Unmoved markers keep the size.
        let c = rect_corners(4000.0, 3000.0).map(|p| p + Vec2::new(20.0, 10.0));
        assert_eq!(rectified_size(&c, photo), (4000, 3000));
    }

    #[test]
    fn rectify_keeps_borders_and_refuses_folded_corners() {
        let px = Pixels::filled(crate::Depth::U8, 40, 30, [0.2, 0.4, 0.6, 1.0]);
        let d = Document::from_pixels(px, "photo");
        // Two corners left on the image's own corners: opaque to the edge.
        let q = [Vec2::new(0.0, 0.0), Vec2::new(40.0, 0.0), Vec2::new(33.0, 27.0), Vec2::new(4.0, 30.0)];
        let p = plan_rectify(&d, q, (80, 60), Scope::Image).unwrap();
        let (_, px, off) = &p.layers[0];
        assert_eq!((px.width(), px.height(), *off), (80, 60, (0, 0)));
        assert!((0..60).all(|y| (0..80).all(|x| px.get(x, y)[3] == 1.0)));
        // Crossed, dented and flat shapes have no rectangle.
        for bad in [
            [q[1], q[0], q[2], q[3]],
            [q[0], q[1], Vec2::new(10.0, 5.0), q[3]],
            [q[0], Vec2::new(10.0, 0.0), Vec2::new(20.0, 0.0), Vec2::new(30.0, 0.0)],
            [q[0], q[0], q[2], q[3]],
        ] {
            assert!(!is_convex_quad(&bad), "{bad:?}");
            assert!(plan_rectify(&d, bad, (10, 10), Scope::Layer).is_none());
        }
        // Marked turned by 90° (a page lying on its side) is fine.
        assert!(is_convex_quad(&[q[1], q[2], q[3], q[0]]));
    }

    fn numbered(w: u32, h: u32) -> Buffer<f32> {
        Buffer::from_fn(w, h, |x, y| [x as f32, y as f32, 0.0, 1.0])
    }

    #[test]
    fn rot90_roundtrip() {
        let b = numbered(3, 2);
        let r = rotate90(&b, true);
        assert_eq!((r.width, r.height), (2, 3));
        // Top-left after CW rotation is the old bottom-left.
        assert_eq!(r.get(0, 0), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(rotate90(&r, false), b);
    }

    #[test]
    fn resize_identity_and_scale() {
        let b = Buffer::<u8>::filled(4, 4, [0.5, 0.25, 1.0, 1.0]);
        for f in ResizeFilter::ALL {
            let r = resize(&b, 8, 2, f);
            assert_eq!((r.width, r.height), (8, 2));
            let p = r.get(3, 1);
            assert!((p[0] - 0.5).abs() < 0.01, "{f:?} {p:?}");
        }
    }

    #[test]
    fn homography_identity() {
        let q = rect_corners(10.0, 5.0);
        let h = Homography::from_points(q, q).unwrap();
        let (x, y) = h.apply(3.0, 4.0).unwrap();
        assert!((x - 3.0).abs() < 1e-4 && (y - 4.0).abs() < 1e-4);
    }

    #[test]
    fn tilt_shrinks_edge() {
        let q = tilt_quad(100.0, 100.0, Edge::Top, 30.0, 300.0);
        // Hinge (bottom) corners stay put… approximately (projection center is the middle).
        let top_w = q[1].x - q[0].x;
        let bot_w = q[2].x - q[3].x;
        assert!(top_w < bot_w);
        let a = tilt_angle_for(100.0, 100.0, Edge::Top, 300.0, (q[0] + q[1]) * 0.5);
        assert!((a - 30.0).abs() < 0.1, "{a}");
        // Dragging outward tilts toward the viewer (negative angle, wider edge).
        let a = tilt_angle_for(100.0, 100.0, Edge::Top, 300.0, Vec2::new(50.0, -10.0));
        assert!(a < 0.0, "{a}");
        let q = tilt_quad(100.0, 100.0, Edge::Top, a, 300.0);
        assert!(q[1].x - q[0].x > 100.0);
    }

    #[test]
    fn rotate_trims_and_previews() {
        let mut d = Document::new(40, 40, crate::pixel::Depth::U8, None);
        let id = d.add_layer_from("sq", Pixels::filled(crate::pixel::Depth::U8, 10, 10, [1.0; 4]), (10, 10));
        d.set_active(id);
        // 90° via the free path: no transparent margins remain.
        let plan = plan_rotate(&d, 90.0, false, Scope::Layer, None).unwrap();
        plan.preview(&mut d);
        assert!(d.preview.contains_key(&id));
        assert!(plan_rotate(&d, 90.0, false, Scope::Layer, None).unwrap().apply(&mut d));
        assert_eq!(d.layer(id).unwrap().bounds(), Rect::new(10, 10, 10, 10));
        // 45°: trimmed to the diamond's bounds, centered on the old center.
        assert!(rotate_free(&mut d, 45.0, true, Scope::Layer, None));
        let b = d.layer(id).unwrap().bounds();
        assert!(b.w <= 16 && b.w >= 13, "{b:?}");
        assert!(((b.x as f32 + b.w as f32 / 2.0) - 15.0).abs() <= 1.0, "{b:?}");
    }

    #[test]
    fn resize_group_scales_bounds() {
        let mut d = Document::new(40, 40, crate::pixel::Depth::U8, None);
        let a = d.add_layer_from("a", Pixels::filled(crate::pixel::Depth::U8, 10, 10, [1.0; 4]), (0, 0));
        let b = d.add_layer_from("b", Pixels::filled(crate::pixel::Depth::U8, 10, 10, [1.0; 4]), (10, 0));
        d.set_active(b);
        d.selected.insert(a);
        assert!(d.group_selected());
        assert!(resize_doc(&mut d, 40, 20, ResizeFilter::Nearest, Scope::Layer));
        assert_eq!(d.layer(a).unwrap().bounds(), Rect::new(0, 0, 20, 20));
        assert_eq!(d.layer(b).unwrap().bounds(), Rect::new(20, 0, 20, 20));
    }

    #[test]
    fn image_scope_resize_and_layer_flip() {
        let mut d = Document::new(40, 20, crate::pixel::Depth::U8, None);
        let id = d.add_layer_from("a", Pixels::filled(crate::pixel::Depth::U8, 10, 10, [1.0; 4]), (0, 0));
        assert!(resize_doc(&mut d, 20, 10, ResizeFilter::Nearest, Scope::Image));
        assert_eq!((d.width, d.height), (20, 10));
        assert_eq!(d.layer(id).unwrap().bounds(), Rect::new(0, 0, 5, 5));
        // Flipping a layer keeps it in place; an anchor rotation moves it.
        d.set_active(id);
        assert!(flip(&mut d, true, Scope::Layer));
        assert_eq!(d.layer(id).unwrap().bounds(), Rect::new(0, 0, 5, 5));
        assert!(rotate_free(&mut d, -90.0, false, Scope::Layer, Some(Vec2::new(0.0, 0.0))));
        assert_eq!(d.layer(id).unwrap().bounds(), Rect::new(-5, 0, 5, 5));
    }

    #[test]
    fn doc_rotate_image_quarter() {
        let mut d = Document::new(4, 2, crate::pixel::Depth::U8, Some(crate::color::Color::WHITE));
        assert!(rotate_quarter(&mut d, 1, Scope::Image));
        assert_eq!((d.width, d.height), (2, 4));
        assert_eq!(d.layers[0].bounds(), Rect::new(0, 0, 2, 4));
    }
}

/// A live preview described instead of computed: the affected layers, a
/// canvas-space transform and/or color adjustments, optionally limited to
/// the selection. The GPU renderer draws it straight from the layers'
/// textures every frame; [`LiveEffect::materialize`] computes the same
/// picture on the CPU (for the CPU renderer). Committing still computes the
/// full-quality result (`Plan::apply`, `Command::Filter`).
#[derive(Clone, Debug, PartialEq)]
pub struct LiveEffect {
    pub layers: Vec<LayerId>,
    /// Where each layer pixel goes (canvas coordinates), and back.
    pub forward: Option<Homography>,
    pub inverse: Option<Homography>,
    /// Bilinear sampling (else nearest).
    pub smooth: bool,
    pub adjust: Option<crate::ops::filters::Adjustments>,
    /// Selection scope: only the selected part is transformed (laid over
    /// the rest) or adjusted (blended by the coverage).
    pub selection: Option<std::sync::Arc<Mask>>,
}

impl LiveEffect {
    fn new(doc: &Document, scope: Scope, layers: Vec<LayerId>) -> LiveEffect {
        let selection = if effective_scope(doc, scope) == Scope::Selection { doc.selection.clone() } else { None };
        LiveEffect { layers, forward: None, inverse: None, smooth: true, adjust: None, selection }
    }

    fn warp(doc: &Document, scope: Scope, forward: Homography, smooth: bool) -> Option<LiveEffect> {
        let mut fx = LiveEffect::new(doc, scope, scope_layers(doc, scope));
        fx.inverse = Some(forward.inverse()?);
        fx.forward = Some(forward);
        fx.smooth = smooth;
        Some(fx)
    }

    /// Color adjustments on `layers`.
    pub fn adjust(doc: &Document, scope: Scope, layers: Vec<LayerId>, adjust: crate::ops::filters::Adjustments) -> LiveEffect {
        let mut fx = LiveEffect::new(doc, scope, layers);
        fx.adjust = Some(adjust);
        fx
    }

    /// Canvas area a layer at `bounds` covers before and after the effect.
    pub fn affected(&self, bounds: Rect) -> Rect {
        match self.forward {
            Some(f) => {
                let c = rect_corners(bounds.w as f32, bounds.h as f32).map(|p| {
                    let (x, y) = f.apply(p.x + bounds.x as f32, p.y + bounds.y as f32).unwrap_or((p.x, p.y));
                    Vec2::new(x, y)
                });
                bounds.union(&bounds_of(&c).expand(1))
            }
            None => bounds,
        }
    }

    /// The pixels the preview shows for each affected layer, computed on
    /// the CPU (bilinear sampling, like the GPU preview).
    pub fn materialize(&self, doc: &Document) -> Vec<(LayerId, Pixels, (i32, i32))> {
        let mut out = Vec::new();
        for id in &self.layers {
            let Some(l) = doc.layer(*id) else { continue };
            if l.is_filter() {
                continue;
            }
            let (px, off) = match (self.inverse, self.forward, self.adjust) {
                (Some(inv), Some(_), _) => match &self.selection {
                    None => self.warp_piece(&l.pixels, l.offset, inv),
                    Some(mask) => {
                        let Some(pr) = self.piece_rect(l.bounds()) else { continue };
                        let inside = masked(&l.pixels, l.offset, mask, |m| m);
                        let piece = inside.crop(Rect::new(pr.x - l.offset.0, pr.y - l.offset.1, pr.w, pr.h));
                        let rest = masked(&l.pixels, l.offset, mask, |m| 1.0 - m);
                        let (tp, toff) = self.warp_piece(&piece, (pr.x, pr.y), inv);
                        let views = [
                            crate::composite::LayerView::pixels(&rest, l.offset, 1.0),
                            crate::composite::LayerView::pixels(&tp, toff, 1.0),
                        ];
                        let area = l.bounds().union(&Rect::new(toff.0, toff.1, tp.width(), tp.height()));
                        let merged = Pixels::from_f32(&crate::composite::composite_views(&views, area, None), l.depth());
                        (merged, (area.x, area.y))
                    }
                },
                (_, _, Some(adj)) => {
                    let f = crate::ops::filters::Filter::Adjust(adj);
                    let scope = if self.selection.is_some() { Scope::Selection } else { Scope::Layer };
                    (crate::command::filtered(l, &f, scope, self.selection.as_deref()), l.offset)
                }
                _ => continue,
            };
            out.push((*id, px, off));
        }
        out
    }

    /// The part of a layer (canvas space) a warp moves: the whole layer, or
    /// with a selection, where the layer and the selection overlap.
    pub fn piece_rect(&self, layer: Rect) -> Option<Rect> {
        let r = match &self.selection {
            None => layer,
            Some(m) => layer.intersect(&m.bounds()?),
        };
        (!r.is_empty()).then_some(r)
    }

    /// Where a warped piece lands (canvas space): drawing is clipped to it.
    pub fn warp_out(&self, piece: Rect) -> Option<Rect> {
        let fwd = self.forward?;
        let corners = rect_corners(piece.w as f32, piece.h as f32).map(|p| {
            let (x, y) = fwd.apply(p.x + piece.x as f32, p.y + piece.y as f32).unwrap_or((p.x, p.y));
            Vec2::new(x, y)
        });
        Some(bounds_of(&corners))
    }

    fn warp_piece(&self, px: &Pixels, off: (i32, i32), inv: Homography) -> (Pixels, (i32, i32)) {
        let out = self.warp_out(Rect::new(off.0, off.1, px.width(), px.height())).unwrap_or_default();
        let (ox, oy) = (off.0 as f32, off.1 as f32);
        let smooth = self.smooth;
        let px = map_pixels!(px, s => warp_inverse(s, out, smooth, |x, y| inv.apply(x, y).map(|(sx, sy)| (sx - ox, sy - oy))));
        (px, (out.x, out.y))
    }
}

/// Live preview of [`plan_rotate`].
pub fn live_rotate(doc: &Document, degrees: f32, smooth: bool, scope: Scope, center: Option<Vec2>) -> Option<LiveEffect> {
    if degrees.rem_euclid(360.0).abs() < 1e-4 {
        return None;
    }
    let c = if effective_scope(doc, scope) == Scope::Image {
        let r = doc.canvas_rect();
        Vec2::new(r.w as f32 / 2.0, r.h as f32 / 2.0)
    } else {
        center.unwrap_or_else(|| rect_center(scope_pivot(doc, scope)))
    };
    let a = -(degrees as f64).to_radians();
    let (cos, sin) = (a.cos(), a.sin());
    let (cx, cy) = (c.x as f64, c.y as f64);
    // p' = c + R(a)(p - c), with Vec2::rotate's convention.
    let fwd = Homography::affine(cos, -sin, cx - cos * cx + sin * cy, sin, cos, cy - sin * cx - cos * cy);
    LiveEffect::warp(doc, scope, fwd, smooth)
}

/// Live preview of [`plan_resize_to`].
pub fn live_resize_to(doc: &Document, to: Rect, filter: ResizeFilter, scope: Scope) -> Option<LiveEffect> {
    let from = scope_pivot(doc, scope);
    if from.is_empty() || to.is_empty() || from == to {
        return None;
    }
    let to = if effective_scope(doc, scope) == Scope::Image { Rect::new(0, 0, to.w, to.h) } else { to };
    let sx = to.w as f64 / from.w as f64;
    let sy = to.h as f64 / from.h as f64;
    let fwd = Homography::affine(sx, 0.0, to.x as f64 - from.x as f64 * sx, 0.0, sy, to.y as f64 - from.y as f64 * sy);
    LiveEffect::warp(doc, scope, fwd, filter != ResizeFilter::Nearest)
}

/// Live preview of [`plan_warp`].
pub fn live_warp(doc: &Document, quad: [Vec2; 4], scope: Scope) -> Option<LiveEffect> {
    let pivot = scope_pivot(doc, scope);
    if pivot.is_empty() {
        return None;
    }
    let src = rect_corners(pivot.w as f32, pivot.h as f32).map(|p| p + Vec2::new(pivot.x as f32, pivot.y as f32));
    LiveEffect::warp(doc, scope, Homography::from_points(src, quad)?, true)
}
