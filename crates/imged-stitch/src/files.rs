//! The program's files: photos and results in every format imged-core knows,
//! and saved alignments.

use std::path::Path;
use std::sync::Arc;

use imged_core::composite::flatten;
use imged_core::{io, Depth, Document, Pixels};
use serde::{Deserialize, Serialize};

use crate::Alignment;

/// Opens a photo the way viewers show it (see [`io::load`]). The layers of a PSD are flattened.
pub fn load(path: &Path) -> Result<Arc<Pixels>, String> {
    let px = if io::is_project(path) {
        io::psd::load(path).map(|doc| Pixels::F32(flatten(&doc)).convert(doc.max_depth()))
    } else {
        io::load(path).map(|l| l.pixels)
    };
    px.map(Arc::new).map_err(|e| format!("Couldn't open {}: {e}", path.display()))
}

/// Fails if images can't be saved as `path`'s type (so that is known before
/// the work, not after it).
pub fn check_output(path: &Path) -> Result<(), String> {
    let ext = io::extension(path);
    if ext == "psd" || io::effective_depth(&ext, Depth::U8).is_some() {
        return Ok(());
    }
    let why = if ext.is_empty() { "it has no file extension".into() } else { format!("'.{ext}' isn't an image type it can write") };
    Err(format!("Can't save {}: {why} (one of: {})", path.display(), save_types()))
}

/// Saves an image in the type its extension says, at its own depth or the
/// nearest one the type has. Types without transparency get a white background.
pub fn save(path: &Path, px: Pixels) -> Result<(), String> {
    let depth = px.depth();
    match io::extension(path).as_str() {
        "npy" => io::npy::save(path, &px),
        "psd" => io::psd::save(&Document::from_pixels(px, "Stitched"), path).map(|_| ()),
        _ => io::save(path, &px.to_f32(), depth, [1.0; 4]).map(|_| ()),
    }
    .map_err(|e| format!("Couldn't save {}: {e}", path.display()))
}

fn list(mut v: Vec<&str>) -> String {
    v.sort_unstable();
    v.dedup();
    v.join(" ")
}

pub fn open_types() -> String {
    list(io::open_extensions())
}

pub fn save_types() -> String {
    let mut v = io::save_extensions();
    v.push("psd");
    list(v)
}

const VERSION: u32 = 1;

/// What `imged-stitch align` writes (JSON) and `merge` reads.
#[derive(Serialize, Deserialize)]
struct AlignmentFile {
    version: u32,
    /// Width and height of the photos it was made for.
    first: (u32, u32),
    second: (u32, u32),
    alignment: Alignment,
}

pub fn save_alignment(path: &Path, al: &Alignment, first: &Pixels, second: &Pixels) -> Result<(), String> {
    let size = |p: &Pixels| (p.width(), p.height());
    let file = AlignmentFile { version: VERSION, first: size(first), second: size(second), alignment: al.clone() };
    let text = serde_json::to_string(&file).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("Couldn't save {}: {e}", path.display()))
}

/// Reads an alignment made for these two photos.
pub fn load_alignment(path: &Path, first: &Pixels, second: &Pixels) -> Result<Alignment, String> {
    let err = |e: String| format!("Couldn't use the alignment {}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| err(e.to_string()))?;
    let file: AlignmentFile = serde_json::from_str(&text).map_err(|e| err(e.to_string()))?;
    if file.version != VERSION {
        return Err(err(format!("it has version {}, this program reads {VERSION}", file.version)));
    }
    for (name, was, px) in [("first", file.first, first), ("second", file.second, second)] {
        if was != (px.width(), px.height()) {
            return Err(err(format!("it was made for a {name} photo of {}x{}, not {}x{}", was.0, was.1, px.width(), px.height())));
        }
    }
    Ok(file.alignment)
}
