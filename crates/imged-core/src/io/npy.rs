//! NumPy arrays (`.npy`): a short text header, then the pixels as they are
//! in memory. Nothing is compressed or converted, so it is fast and exact at
//! every depth (alpha and HDR floats included), and any program can read it
//! (`numpy.load`). imged exchanges images with `imged-stitch` this way.
//!
//! Saved as height × width × 4 (RGBA, straight alpha), `u1`, `<u2` or `<f4`.
//! Also reads gray (h × w or h × w × 1), gray + alpha and RGB, big-endian
//! values and `f8`.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::buffer::Buffer;
use crate::pixel::Channel;
use crate::pixels::Pixels;

pub const MAGIC: &[u8] = b"\x93NUMPY";

fn header(px: &Pixels) -> Vec<u8> {
    let descr = match px {
        Pixels::U8(_) => "|u1",
        Pixels::U16(_) => "<u2",
        Pixels::F32(_) => "<f4",
    };
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}, {}, 4), }}", px.height(), px.width());
    // The data starts at a multiple of 64 bytes.
    let used = MAGIC.len() + 4 + dict.len() + 1;
    dict.push_str(&" ".repeat(used.next_multiple_of(64) - used));
    dict.push('\n');
    let mut h = MAGIC.to_vec();
    h.extend([1, 0]);
    h.extend((dict.len() as u16).to_le_bytes());
    h.extend(dict.as_bytes());
    h
}

pub fn write(w: &mut impl Write, px: &Pixels) -> std::io::Result<()> {
    fn values<T: Copy, const N: usize>(w: &mut impl Write, d: &[T], to: impl Fn(T) -> [u8; N]) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(N << 16);
        for part in d.chunks(1 << 16) {
            buf.clear();
            buf.extend(part.iter().flat_map(|v| to(*v)));
            w.write_all(&buf)?;
        }
        Ok(())
    }
    w.write_all(&header(px))?;
    match px {
        Pixels::U8(b) => w.write_all(&b.data)?,
        Pixels::U16(b) => values(w, &b.data, u16::to_le_bytes)?,
        Pixels::F32(b) => values(w, &b.data, f32::to_le_bytes)?,
    }
    w.flush()
}

pub fn save(path: &Path, px: &Pixels) -> Result<(), String> {
    let f = File::create(path).map_err(|e| e.to_string())?;
    write(&mut BufWriter::new(f), px).map_err(|e| e.to_string())
}

/// The value after `'key':` in the header's dictionary.
fn field<'a>(dict: &'a str, key: &str) -> Option<&'a str> {
    let at = dict.find(&format!("'{key}'"))? + key.len() + 2;
    Some(dict[at..].trim_start().strip_prefix(':')?.trim_start())
}

/// Reads an array of at most `size` bytes (the file's length).
pub fn read(r: &mut impl Read, size: u64) -> Result<Pixels, String> {
    let bad = || "Not a NumPy array this can read".to_string();
    let mut head = [0u8; 8];
    r.read_exact(&mut head).map_err(|_| bad())?;
    if !head.starts_with(MAGIC) {
        return Err(bad());
    }
    // Version 1 has a 16-bit header length, later ones a 32-bit one.
    let mut len = [0u8; 4];
    r.read_exact(&mut len[..if head[6] == 1 { 2 } else { 4 }]).map_err(|_| bad())?;
    let len = u32::from_le_bytes(len);
    if len as u64 > size {
        return Err(bad());
    }
    let mut dict = vec![0u8; len as usize];
    r.read_exact(&mut dict).map_err(|_| bad())?;
    let dict = String::from_utf8(dict).map_err(|_| bad())?;

    if field(&dict, "fortran_order").is_none_or(|v| !v.starts_with("False")) {
        return Err("The NumPy array is stored column by column: save numpy.ascontiguousarray(a) instead".into());
    }
    let descr = field(&dict, "descr").and_then(|v| v.strip_prefix('\'')).and_then(|v| v.split('\'').next()).ok_or_else(bad)?;
    let shape = field(&dict, "shape").and_then(|v| v.strip_prefix('(')).and_then(|v| v.split(')').next()).ok_or_else(bad)?;
    let shape: Vec<u32> = shape
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| v.parse().map_err(|_| bad()))
        .collect::<Result<_, _>>()?;
    let (h, w, ch) = match shape[..] {
        [h, w] => (h, w, 1),
        [h, w, c @ 1..=4] => (h, w, c),
        _ => return Err(format!("A NumPy image must be height × width (× 1 to 4 channels), not {shape:?}")),
    };
    let (big, kind) = match descr.split_at_checked(1) {
        Some((">", k)) => (true, k),
        Some(("<" | "|" | "=", k)) => (false, k),
        _ => return Err(bad()),
    };
    let width = match kind {
        "u1" => 1,
        "u2" => 2,
        "f4" => 4,
        "f8" => 8,
        _ => return Err(format!("NumPy type '{descr}' isn't supported: use uint8, uint16, float32 or float64")),
    };
    let n = (w as u64 * h as u64).checked_mul(ch as u64 * width).filter(|n| *n <= size && *n > 0);
    let n = n.ok_or("The NumPy file is empty or cut short")?;
    let mut raw = Vec::with_capacity(n as usize);
    r.take(n).read_to_end(&mut raw).map_err(|e| e.to_string())?;
    if raw.len() as u64 != n {
        return Err("The NumPy file is cut short".into());
    }

    fn values<T: Send, const N: usize>(raw: &[u8], big: bool, from: impl Fn([u8; N]) -> T + Sync) -> Vec<T> {
        raw.par_chunks_exact(N)
            .map(|c| {
                let mut b: [u8; N] = c.try_into().expect("chunks of N bytes");
                if big {
                    b.reverse();
                }
                from(b)
            })
            .collect()
    }
    fn rgba<T: Channel>(d: Vec<T>, w: u32, h: u32, ch: u32) -> Pixels {
        let one = T::from_f32(1.0);
        let data = match ch {
            4 => d,
            3 => d.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], one]).collect(),
            2 => d.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
            _ => d.iter().flat_map(|v| [*v, *v, *v, one]).collect(),
        };
        Pixels::from_buffer(Buffer { width: w, height: h, data })
    }
    Ok(match kind {
        "u1" => rgba(raw, w, h, ch),
        "u2" => rgba(values(&raw, big, u16::from_le_bytes), w, h, ch),
        "f4" => rgba(values(&raw, big, f32::from_le_bytes), w, h, ch),
        _ => rgba(values(&raw, big, |b| f64::from_le_bytes(b) as f32), w, h, ch),
    })
}

pub fn load(path: &Path) -> Result<Pixels, String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let size = f.metadata().map_err(|e| e.to_string())?.len();
    read(&mut f, size)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(px: &Pixels) -> Pixels {
        let mut v = Vec::new();
        write(&mut v, px).unwrap();
        assert_eq!((v.len() - px.width() as usize * px.height() as usize * 4 * px.depth().bytes_per_channel()) % 64, 0);
        read(&mut &v[..], v.len() as u64).unwrap()
    }

    #[test]
    fn every_depth_is_exact() {
        let a = Pixels::U8(Buffer { width: 2, height: 1, data: vec![0, 1, 128, 255, 7, 8, 9, 10] });
        let b = Pixels::U16(Buffer { width: 1, height: 2, data: vec![0, 1, 32769, 65535, 7, 8, 9, 10] });
        let c = Pixels::F32(Buffer { width: 1, height: 1, data: vec![1.000_123, 7.5, -0.25, 0.1] });
        for px in [a, b, c] {
            assert_eq!(round(&px), px);
        }
    }

    #[test]
    fn other_layouts() {
        let file = |dict: &str, data: &[u8]| {
            let mut v = MAGIC.to_vec();
            v.extend([1, 0]);
            v.extend((dict.len() as u16).to_le_bytes());
            v.extend(dict.as_bytes());
            v.extend(data);
            let n = v.len() as u64;
            read(&mut &v[..], n)
        };
        let gray = file("{'descr': '>u2', 'fortran_order': False, 'shape': (1, 2), }\n", &[1, 0, 0, 2]).unwrap();
        assert_eq!(gray, Pixels::U16(Buffer { width: 2, height: 1, data: vec![256, 256, 256, 65535, 2, 2, 2, 65535] }));
        let rgb = file("{'descr': '|u1', 'fortran_order': False, 'shape': (1, 1, 3), }\n", &[1, 2, 3]).unwrap();
        assert_eq!(rgb, Pixels::U8(Buffer { width: 1, height: 1, data: vec![1, 2, 3, 255] }));
        for (dict, data) in [
            ("{'descr': '|u1', 'fortran_order': False, 'shape': (9, 9, 3), }\n", &[0u8; 5][..]), // cut short
            ("{'descr': '|u1', 'fortran_order': False, 'shape': (4000000000, 4000000000, 4), }\n", &[0; 5]),
            ("{'descr': '|u1', 'fortran_order': True, 'shape': (1, 1), }\n", &[0]),
            ("{'descr': '<c8', 'fortran_order': False, 'shape': (1, 1), }\n", &[0; 8]),
            ("{'descr': '|u1', 'fortran_order': False, 'shape': (1, 1, 5), }\n", &[0; 5]),
            ("nonsense", &[]),
        ] {
            assert!(file(dict, data).is_err(), "{dict}");
        }
    }
}
