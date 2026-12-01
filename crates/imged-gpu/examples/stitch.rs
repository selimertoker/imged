//! Stitches two photos from the command line (the same code as the Stitch
//! tool), on the GPU when wgpu finds one (`--cpu` to compare).
//!
//! ```sh
//! cargo run --release -p imged-gpu --features stitch --example stitch -- \
//!     fixed.jpg moving.jpg FX FY MX MY out.png [--prefer-upper] [--projection] [--presentation] [--cpu]
//! ```
//! (FX, FY) and (MX, MY) are numbers: the pixel position of the same letter
//! on each photo (an image viewer, or imged's status bar, shows them).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use imged_core::composite::flatten;
use imged_core::ops::stitch::{self, source, MergeOptions, StitchMode};
use imged_core::{io, Depth, Document};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flags: Vec<&String> = args.iter().filter(|a| a.starts_with("--")).collect();
    // --warped=PATH also saves the moving photo warped into place.
    let warped_path = flags.iter().find_map(|f| f.strip_prefix("--warped="));
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if pos.len() != 7 {
        return Err("usage: stitch fixed moving FX FY MX MY out.png [--prefer-upper] [--projection] [--presentation] [--cpu]".into());
    }
    if !flags.iter().any(|f| *f == "--cpu") {
        match imged_gpu::Gpu::headless() {
            Some(g) => {
                println!("GPU: {}", g.adapter());
                g.register();
            }
            None => println!("no GPU found: running on the CPU"),
        }
    }
    let num = |s: &str| {
        s.parse::<f32>().map_err(|_| {
            format!("`{s}` is not a number: FX FY are the pixel position of a letter on the first photo, MX MY of the same letter on the second (e.g. 3470 1630 1965 1775)")
        })
    };
    let t = Instant::now();
    let fixed = Arc::new(io::load(Path::new(pos[0]))?.pixels);
    let moving = Arc::new(io::load(Path::new(pos[1]))?.pixels);
    println!("loaded {}x{} and {}x{} in {:.1}s", fixed.width(), fixed.height(), moving.width(), moving.height(), t.elapsed().as_secs_f32());
    let presentation = flags.iter().any(|f| *f == "--presentation");
    let mode = if presentation || flags.iter().any(|f| *f == "--projection") { StitchMode::Projection } else { StitchMode::Board };
    let progress = |f: f32, s: &str| {
        println!("  [{:3.0}%] {s} ({:.1}s)", f * 100.0, t.elapsed().as_secs_f32());
        true
    };
    let al = stitch::align(source(&fixed), source(&moving), [num(pos[2])?, num(pos[3])?], [num(pos[4])?, num(pos[5])?], mode, &progress)?;
    println!(
        "aligned: angle {:.1}°, scale {:.3}, seed match {:.0}%, {} matches, median error {:.2} px, field up to {:.1} px",
        al.angle,
        al.scale,
        al.seed_score * 100.0,
        al.matches.len(),
        al.residual,
        al.field.max_abs()
    );
    let opt = MergeOptions { prefer_upper: flags.iter().any(|f| *f == "--prefer-upper"), fixed_on_top: true, want_warped: warped_path.is_some(), presentation };
    let out = stitch::merge(source(&fixed), source(&moving), &al, opt, &progress)?;
    println!("merged {}x{}, {} conflicting regions, {:.1}s", out.merged_rect.w, out.merged_rect.h, out.conflicts, t.elapsed().as_secs_f32());
    if let (Some(p), Some((px, _))) = (warped_path, &out.warped) {
        let doc = Document::from_pixels(px.clone(), "warped");
        io::save(Path::new(p), &flatten(&doc), px.depth().min(Depth::U16), [0.0; 4])?;
    }
    let depth = out.merged.depth().min(Depth::U16);
    let doc = Document::from_pixels(out.merged, "stitched");
    io::save(Path::new(pos[6]), &flatten(&doc), depth, [0.0; 4])?;
    println!("saved in {:.1}s", t.elapsed().as_secs_f32());
    Ok(())
}
