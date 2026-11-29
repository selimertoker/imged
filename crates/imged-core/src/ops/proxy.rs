//! Proxies: small copies of a layer for work that doesn't need every pixel
//! (aligning photos, previews, thumbnails).
//!
//! A proxy is made by halving the layer (averaging 2×2 blocks in
//! premultiplied alpha, like the levels of a mipmap) until its longer side
//! is at most the size asked for. Each proxy pixel covers exactly
//! `factor`×`factor` layer pixels (fewer at the right and bottom edges when
//! a side isn't a multiple of `factor`), so positions map back exactly.
//!
//! The averaging is done in floats; the proxy then has the layer's depth
//! (8-bit, 16-bit or float), straight alpha.
//!
//! [`proxy`] asks the accelerator first (the GPU keeps the layer there and
//! halves it in a shader) and falls back to [`proxy_cpu`], which computes
//! the same thing. Results may differ by one 8-bit or 16-bit level of
//! rounding; the GPU keeps proxies of float layers as half floats, which
//! differ by about 1/1000.

use std::sync::Arc;

use rayon::prelude::*;

use crate::pixels::{Changes, Pixels};
use crate::{dispatch, Buffer};

/// A layer at reduced size.
#[derive(Clone, Debug)]
pub struct Proxy {
    /// The pixels, in the layer's depth, straight alpha.
    pub pixels: Pixels,
    /// How many layer pixels one proxy pixel covers along each axis (a
    /// power of two; 1 when the layer is already small enough).
    pub factor: u32,
}

impl Proxy {
    /// The layer position (top-left corner, layer coordinates) of proxy pixel `(x, y)`.
    pub fn to_layer(&self, x: u32, y: u32) -> (u32, u32) {
        (x * self.factor, y * self.factor)
    }
}

/// How many times a `w`×`h` image is halved for a proxy of at most
/// `max_side` px, and the proxy's size.
pub fn proxy_size(w: u32, h: u32, max_side: u32) -> (u32, (u32, u32)) {
    let max_side = max_side.max(1);
    let (mut w, mut h, mut factor) = (w.max(1), h.max(1), 1);
    while w.max(h) > max_side {
        w = w.div_ceil(2);
        h = h.div_ceil(2);
        factor *= 2;
    }
    (factor, (w, h))
}

/// A proxy of `px` at most `max_side` px on its longer side, on the GPU if
/// one is registered. `pending`: what changed in `px` in place since the
/// renderer last uploaded it ([`crate::Layer::changes`]); it is not cleared.
pub fn proxy(px: &Arc<Pixels>, pending: Option<Changes>, max_side: u32) -> Proxy {
    if let Some(p) = crate::accel::get().and_then(|a| a.proxy(px, pending, max_side)) {
        return p;
    }
    proxy_cpu(px, max_side)
}

/// [`proxy`] on the CPU.
pub fn proxy_cpu(px: &Pixels, max_side: u32) -> Proxy {
    let (factor, _) = proxy_size(px.width(), px.height(), max_side);
    // Premultiplied levels, halved until small enough.
    let (mut w, mut h) = (px.width().max(1), px.height().max(1));
    let mut level: Vec<[f32; 4]> = dispatch!(px, b => first_level(b, factor > 1));
    if factor > 1 {
        w = w.div_ceil(2);
        h = h.div_ceil(2);
    }
    let mut f = factor / 2;
    while f > 1 {
        level = halve(&level, w, h);
        w = w.div_ceil(2);
        h = h.div_ceil(2);
        f /= 2;
    }
    let pixels = dispatch!(px, b => finish(b, w, h, &level));
    Proxy { pixels, factor }
}

/// The last level, straight alpha, in the depth of `like`.
fn finish<T: crate::Channel>(_like: &Buffer<T>, w: u32, h: u32, level: &[[f32; 4]]) -> Pixels {
    Pixels::from_buffer(Buffer::<T>::from_fn(w, h, |x, y| unpremultiply(level[(y * w + x) as usize])))
}

fn premultiply(p: [f32; 4]) -> [f32; 4] {
    [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]]
}

/// Back to straight alpha (transparent pixels become all zero).
pub fn unpremultiply(p: [f32; 4]) -> [f32; 4] {
    if p[3] <= 1e-8 {
        return [0.0; 4];
    }
    [p[0] / p[3], p[1] / p[3], p[2] / p[3], p[3]]
}

/// The layer premultiplied, halved once if `halve`.
fn first_level<T: crate::Channel>(b: &Buffer<T>, halve: bool) -> Vec<[f32; 4]> {
    let (w, h) = (b.width.max(1), b.height.max(1));
    if b.width == 0 || b.height == 0 {
        return vec![[0.0; 4]; (w * h) as usize];
    }
    if !halve {
        return (0..b.height).into_par_iter().flat_map_iter(|y| (0..b.width).map(move |x| premultiply(b.get(x, y)))).collect();
    }
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    (0..nh)
        .into_par_iter()
        .flat_map_iter(|y| {
            (0..nw).map(move |x| average(w, h, x, y, |sx, sy| premultiply(b.get(sx, sy))))
        })
        .collect()
}

fn halve(src: &[[f32; 4]], w: u32, h: u32) -> Vec<[f32; 4]> {
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    (0..nh)
        .into_par_iter()
        .flat_map_iter(|y| (0..nw).map(move |x| average(w, h, x, y, |sx, sy| src[(sy * w + sx) as usize])))
        .collect()
}

/// The average of the 2×2 block under `(x, y)` (only the pixels inside).
fn average(w: u32, h: u32, x: u32, y: u32, get: impl Fn(u32, u32) -> [f32; 4]) -> [f32; 4] {
    let mut acc = [0.0f32; 4];
    let mut n = 0.0;
    for sy in 2 * y..(2 * y + 2).min(h) {
        for sx in 2 * x..(2 * x + 2).min(w) {
            let p = get(sx, sy);
            for k in 0..4 {
                acc[k] += p[k];
            }
            n += 1.0;
        }
    }
    acc.map(|v| v / n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_values() {
        assert_eq!(proxy_size(5000, 4000, 2048), (4, (1250, 1000)));
        assert_eq!(proxy_size(100, 30, 2048), (1, (100, 30)));
        assert_eq!(proxy_size(5, 3, 2), (4, (2, 1)));

        // 3×1: [opaque red, transparent, opaque blue] halved once.
        let b = Buffer::<u8>::from_fn(3, 1, |x, _| match x {
            0 => [1.0, 0.0, 0.0, 1.0],
            1 => [0.0, 1.0, 0.0, 0.0],
            _ => [0.0, 0.0, 1.0, 1.0],
        });
        let p = proxy_cpu(&Pixels::U8(b.clone()), 2);
        assert_eq!(p.factor, 2);
        let Pixels::U8(out) = &p.pixels else { panic!("8-bit proxy of an 8-bit layer") };
        assert_eq!((out.width, out.height), (2, 1));
        // Red half covered (the transparent pixel adds no color), then the
        // edge pixel alone.
        assert_eq!(&out.data, &[255, 0, 0, 128, 0, 0, 255, 255]);
        let p = proxy_cpu(&Pixels::F32(b.convert::<f32>()), 2);
        assert_eq!(p.pixels.get(0, 0), [1.0, 0.0, 0.0, 0.5]);
    }
}
