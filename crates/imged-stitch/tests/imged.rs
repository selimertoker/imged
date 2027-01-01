//! imged and this program together: the code imged runs the program with
//! (crates/imged/src/tools/stitch_run.rs, compiled in here as it is) against
//! the program as just built. Fails when the command line, the JSON or the
//! image files of one side no longer fit the other.

#[path = "../../imged/src/tools/stitch_run.rs"]
#[allow(dead_code)]
mod stitch_run;

use std::path::Path;
use std::sync::{Arc, Mutex};

use imged_core::ops::transform::Homography;
use imged_core::{Buffer, Depth, Pixels, Px, Rect};
use stitch_run::{align, merge, AlignOptions, Alignment, MergeOptions, Merged, Photos, Stop};

const PROGRAM: &str = env!("CARGO_BIN_EXE_imged-stitch");
const INK: Px = [0.1, 0.1, 0.15, 1.0];

/// A white area with rows of random "letters".
fn writing(w: u32, h: u32) -> Buffer<u8> {
    let mut b = Buffer::<u8>::filled(w, h, [0.93, 0.93, 0.9, 1.0]);
    let mut seed = 2027u64;
    let mut rnd = move |n: f32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f32 / (1u64 << 31) as f32 * n
    };
    for y in (30..h - 65).step_by(58) {
        for x in (25..w - 65).step_by(42) {
            // Not on a strict grid, as in handwriting.
            let (x, y) = (x as f32 + rnd(14.0), y as f32 + rnd(18.0));
            let mut p = (rnd(22.0), rnd(28.0));
            for _ in 0..4 {
                let q = (rnd(22.0), rnd(28.0));
                for k in 0..=80 {
                    let t = k as f32 / 80.0;
                    let (cx, cy) = (x + p.0 + (q.0 - p.0) * t, y + p.1 + (q.1 - p.1) * t);
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (1, 2)] {
                        b.set(cx as u32 + dx, cy as u32 + dy, INK);
                    }
                }
                p = q;
            }
        }
    }
    b
}

fn run_align(photos: &Photos, points: ([f32; 2], [f32; 2]), projection: bool) -> Result<Alignment, String> {
    let steps = Mutex::new(0);
    let al = align(Path::new(PROGRAM), photos, &AlignOptions { projection, points }, &Stop::default(), &|f, what| {
        assert!((0.0..=1.0).contains(&f) && !what.is_empty());
        *steps.lock().unwrap() += 1;
    });
    assert!(al.is_err() || *steps.lock().unwrap() > 1, "no progress was understood");
    al
}

fn run_merge(photos: &Photos, prefer: &'static str, presentation: bool, cpu: bool) -> Merged {
    merge(Path::new(PROGRAM), photos, &MergeOptions { prefer, presentation, cpu }, &Stop::default(), &|_, _| ()).unwrap()
}

#[test]
fn whiteboard() {
    // The second photo shows the right part, turned 5°, with a new "X".
    let board = writing(1300, 800);
    let (sin, cos) = 5f64.to_radians().sin_cos();
    let to_board = Homography([cos, -sin, 400.0, sin, cos, 10.0, 0.0, 0.0, 1.0]);
    let mut second = Buffer::<u8>::from_fn(800, 760, |x, y| {
        let (bx, by) = to_board.project(x as f64, y as f64).unwrap();
        board.sample_bilinear(bx as f32 + 0.5, by as f32 + 0.5)
    });
    let new_ink = (640, 420);
    let at = to_board.inverse().unwrap();
    let (x, y) = at.project(new_ink.0 as f64, new_ink.1 as f64).unwrap();
    for t in -22i32..=22 {
        for w in -2..=2 {
            for dy in [t + w, w - t] {
                second.set((x as i32 + t) as u32, (y as i32 + dy) as u32, INK);
            }
        }
    }
    let first = Pixels::U8(board.crop(Rect::new(0, 0, 800, 800)));
    // Every depth goes through the files; the result has the deeper one.
    let photos = Photos::new(Arc::new(first.convert(Depth::U16)), Arc::new(Pixels::U8(second)));

    let (px, py) = at.project(700.0, 250.0).unwrap();
    let al = run_align(&photos, ([700.0, 250.0], [px as f32 + 2.0, py as f32 - 2.0]), false).unwrap();
    assert!((al.angle.abs() - 5.0).abs() < 1.0 && (al.scale - 1.0).abs() < 0.03, "{} {}", al.angle, al.scale);
    assert!(al.matches.len() > 20 && al.residual < 2.0 && al.quad_fixed.is_none() && al.quad_moving.is_none());
    for (f, m) in &al.matches {
        let (bx, by) = to_board.project(m[0] as f64, m[1] as f64).unwrap();
        assert!((bx as f32 - f[0]).hypot(by as f32 - f[1]) < 6.0, "{m:?} is not at {f:?}");
    }

    // Every choice, on the CPU and (if there is one) the GPU.
    for (prefer, cpu, inked) in [("ink", true, true), ("ink", false, true), ("first", true, false), ("second", true, true)] {
        let out = run_merge(&photos, prefer, false, cpu);
        assert_eq!(out.pixels.depth(), Depth::U16);
        assert!(out.conflicts >= 1 && out.pixels.width() > 1150, "{prefer}: {} {}", out.conflicts, out.pixels.width());
        // `offset` places the result on the first photo.
        let value = |x: i32, y: i32| out.pixels.get((x - out.offset.0) as u32, (y - out.offset.1) as u32)[0];
        assert_eq!(value(new_ink.0, new_ink.1) < 0.4, inked, "{prefer}, cpu {cpu}: {}", value(new_ink.0, new_ink.1));
        let off: f32 = (20..300).map(|i| (value(i, i) - photos.pixels.0.get(i as u32, i as u32)[0]).abs()).sum::<f32>() / 280.0;
        assert!(off < 0.03, "{prefer}: the first photo moved ({off})");
    }
}

#[test]
fn projected_document() {
    // A document on a screen, scrolled by 220 px; the wall doesn't move.
    let doc = writing(800, 1000);
    let photo = |scroll: u32| {
        Arc::new(Pixels::U8(Buffer::<u8>::from_fn(1000, 760, |x, y| match (x.checked_sub(100), y.checked_sub(80)) {
            (Some(x), Some(y)) if x < 800 && y < 600 => doc.get(x, y + scroll),
            _ => [0.3, 0.28, 0.25, 1.0],
        })))
    };
    let photos = Photos::new(photo(0), photo(220));
    let al = run_align(&photos, ([500.0, 480.0], [500.0, 260.0]), true).unwrap();
    for quad in [al.quad_fixed, al.quad_moving] {
        let quad = quad.expect("the screen is outlined");
        for c in [[100.0, 80.0], [900.0, 80.0], [900.0, 680.0], [100.0, 680.0]] {
            assert!(quad.iter().any(|p| (p[0] - c[0]).hypot(p[1] - c[1]) < 12.0), "{c:?} is not in {quad:?}");
        }
    }
    for presentation in [false, true] {
        let out = run_merge(&photos, "ink", presentation, true);
        assert!(out.pixels.height() > 800, "{}", out.pixels.height());
        // Around the document: nothing, or its background.
        let filled = (0..out.pixels.width()).all(|x| out.pixels.get(x, 0)[3] == 1.0);
        assert!(!presentation || filled);
    }
}

#[test]
fn errors_reach_the_user() {
    let blank = Arc::new(Pixels::filled(Depth::U8, 300, 300, [1.0; 4]));
    let photos = Photos::new(blank.clone(), blank);
    let e = run_align(&photos, ([150.0; 2], [150.0; 2]), false).err().unwrap();
    // The program's own message, not "failed (exit status…)".
    assert!(!e.contains("imged-stitch") && e.len() > 10, "{e}");
    let e = run_align(&photos, ([150.0; 2], [900.0; 2]), false).err().unwrap();
    assert!(e.contains("outside the second photo"), "{e}");
}
