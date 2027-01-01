//! imged-stitch: stitches two photos from the command line. imged's Stitch
//! tool runs it too (`align`, then `merge`, with `--json`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::thread::JoinHandle;

use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use imged_core::Pixels;
use imged_stitch::{align, files, gpu, merge, Alignment, MergeOptions, Prefer, StitchMode};
use serde_json::json;

const ABOUT: &str = "Stitches two photos of a whiteboard, or of a projected document, into one";

const EXAMPLES: &str = "\
Examples:
  Stitch two photos, given where the same letter is on each:
    imged-stitch left.jpg right.jpg -p 3470,1630 1965,1775 -o board.png
  Slides scrolled between the photos, without the window's bars in the middle:
    imged-stitch a.heic b.heic -p 1190,892 1095,555 --presentation -o slides.jxl
  In two steps, to merge in different ways without aligning again:
    imged-stitch align a.png b.png -p 1190,892 1095,555 -o ab.json
    imged-stitch merge a.png b.png ab.json --prefer first -o ab.png";

#[derive(Parser)]
#[command(name = "imged-stitch", version, args_conflicts_with_subcommands = true, subcommand_negates_reqs = true, arg_required_else_help = true)]
struct Cli {
    #[command(subcommand)]
    step: Option<Step>,
}

#[derive(Subcommand)]
enum Step {
    /// Only find how the second photo fits onto the first, and save that (JSON)
    Align {
        #[command(flatten)]
        photos: Photos,
        #[command(flatten)]
        how: AlignArgs,
        /// Where to save the alignment
        #[arg(short, long, value_name = "FILE.json")]
        output: PathBuf,
        #[command(flatten)]
        report: Report,
    },
    /// Stitch with an alignment saved by `align`
    Merge {
        #[command(flatten)]
        photos: Photos,
        /// The alignment
        #[arg(value_name = "FILE.json")]
        alignment: PathBuf,
        #[command(flatten)]
        how: MergeArgs,
        #[command(flatten)]
        report: Report,
    },
}

// The arguments without a subcommand: both steps at once.
#[derive(Args)]
struct Whole {
    #[command(flatten)]
    photos: Photos,
    #[command(flatten)]
    align: AlignArgs,
    #[command(flatten)]
    merge: MergeArgs,
    #[command(flatten)]
    report: Report,
}

#[derive(Args)]
struct Photos {
    /// The photo that stays in place
    first: PathBuf,
    /// The photo that is fitted onto it
    second: PathBuf,
}

type Point = [f32; 2];

#[derive(Args)]
struct AlignArgs {
    /// The pixel position of the same letter or symbol on the first and on
    /// the second photo, as image viewers show it (within a few pixels)
    #[arg(short, long, num_args = 2, value_names = ["X,Y", "X,Y"], value_parser = point, required = true)]
    points: Vec<Point>,
    /// A document projected onto the board and scrolled between the photos:
    /// align and keep only the projected area (around the points)
    #[arg(long)]
    projection: bool,
}

#[derive(Args)]
struct MergeArgs {
    /// The stitched image; the extension says the type
    #[arg(short, long, value_name = "IMAGE")]
    output: PathBuf,
    /// Which photo to show where they differ (something was written or erased
    /// in between)
    #[arg(long, value_enum, default_value_t = PreferArg::Ink)]
    prefer: PreferArg,
    /// Try to remove borders, for a projected document (turns on --projection): keep one
    /// photo's title bar and taskbar out of the other's document, and fill
    /// around the document with its background color
    #[arg(long)]
    presentation: bool,
    /// Also save the second photo as it was fitted onto the first
    #[arg(long, value_name = "IMAGE")]
    warped: Option<PathBuf>,
    /// Don't use the GPU
    #[arg(long)]
    cpu: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum PreferArg {
    /// The one with ink there
    Ink,
    First,
    Second,
}

#[derive(Args)]
struct Report {
    /// Print nothing but errors
    #[arg(short, long)]
    quiet: bool,
    /// For programs: print the progress and the result to the standard output,
    /// a JSON object per line
    #[arg(long, conflicts_with = "quiet")]
    json: bool,
}

fn point(s: &str) -> Result<Point, String> {
    let mut it = s.split(',').map(|v| v.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    match (it.next().flatten(), it.next().flatten(), it.next()) {
        (Some(x), Some(y), None) => Ok([x, y]),
        _ => Err("expected a pixel position like 1190,892".into()),
    }
}

impl Report {
    fn say(&self, text: impl FnOnce() -> String) {
        if !self.quiet && !self.json {
            eprintln!("{}", text());
        }
    }

    /// Reports the progress of a step that is the part from..to of the work.
    fn progress(&self, from: f32, to: f32) -> impl Fn(f32, &str) + Sync + '_ {
        move |f, what| {
            let f = from + f * (to - from);
            if self.json {
                println!("{}", json!({ "progress": f, "doing": what }));
            } else {
                self.say(|| format!("[{:3.0}%] {what}", f * 100.0));
            }
        }
    }
}

impl Photos {
    fn load(&self) -> Result<(Arc<Pixels>, Arc<Pixels>), String> {
        let (a, b) = rayon::join(|| files::load(&self.first), || files::load(&self.second));
        Ok((a?, b?))
    }
}

/// The GPU, starting in the background while the photos are read and aligned.
struct GpuStart(Option<JoinHandle<Option<String>>>);

impl GpuStart {
    fn new(cpu: bool) -> GpuStart {
        GpuStart((!cpu).then(|| std::thread::spawn(gpu::init)))
    }

    /// Waits until it has started; its name. (If starting it crashed, there
    /// is none, and the CPU does the work.)
    fn wait(&mut self) -> Option<String> {
        self.0.take()?.join().ok()?
    }
}

impl Drop for GpuStart {
    /// Exiting while the drivers are still loading can crash in them, which
    /// would hide the error the program exits with.
    fn drop(&mut self) {
        self.wait();
    }
}

fn run_align(a: &Arc<Pixels>, b: &Arc<Pixels>, how: &AlignArgs, projection: bool, r: &Report, part: (f32, f32)) -> Result<Alignment, String> {
    for (which, p, px) in [("first", how.points[0], a), ("second", how.points[1], b)] {
        if !(0.0..px.width() as f32).contains(&p[0]) || !(0.0..px.height() as f32).contains(&p[1]) {
            return Err(format!("The point {},{} is outside the {which} photo ({}x{})", p[0], p[1], px.width(), px.height()));
        }
    }
    let mode = if projection { StitchMode::Projection } else { StitchMode::Board };
    let al = align(a, b, how.points[0], how.points[1], mode, &r.progress(part.0, part.1))?;
    r.say(|| {
        let n = al.matches.len();
        format!("{n} matching points, median error {:.1} px, turned {:.1}°, scaled {:.2}x", al.residual, al.angle, al.scale)
    });
    Ok(al)
}

fn check_outputs(how: &MergeArgs) -> Result<(), String> {
    files::check_output(&how.output)?;
    how.warped.as_deref().map_or(Ok(()), files::check_output)
}

fn run_merge(
    a: &Arc<Pixels>,
    b: &Arc<Pixels>,
    al: &Alignment,
    how: &MergeArgs,
    mut gpu: GpuStart,
    r: &Report,
    part: (f32, f32),
) -> Result<(), String> {
    if !how.cpu {
        let name = gpu.wait();
        r.say(|| name.map_or("No usable GPU: running on the CPU".into(), |n| format!("GPU: {n}")));
    }
    let opt = MergeOptions {
        prefer: match how.prefer {
            PreferArg::Ink => Prefer::Ink,
            PreferArg::First => Prefer::First,
            PreferArg::Second => Prefer::Second,
        },
        want_warped: how.warped.is_some(),
        presentation: how.presentation,
    };
    let out = merge(a, b, al, opt, &r.progress(part.0, part.1))?;
    let rect = out.merged_rect;
    if let (Some(path), Some((px, _))) = (&how.warped, out.warped) {
        files::save(path, px)?;
    }
    files::save(&how.output, out.merged)?;
    if r.json {
        // The offset is the image's top left corner on the first photo.
        println!("{}", json!({ "done": { "offset": [rect.x, rect.y], "size": [rect.w, rect.h], "conflicts": out.conflicts } }));
    }
    r.say(|| {
        let differed = match out.conflicts {
            0 => String::new(),
            1 => "; the photos differed in 1 place".into(),
            n => format!("; the photos differed in {n} places"),
        };
        format!("Saved {} ({}x{}{differed})", how.output.display(), rect.w, rect.h)
    });
    Ok(())
}

fn run_step(step: Step) -> Result<(), String> {
    match step {
        Step::Align { photos, how, output, report } => {
            if output.extension().is_none_or(|e| !e.eq_ignore_ascii_case("json")) {
                return Err(format!("The alignment is a JSON file: name it {}", output.with_extension("json").display()));
            }
            let (a, b) = photos.load()?;
            let al = run_align(&a, &b, &how, how.projection, &report, (0.0, 1.0))?;
            files::save_alignment(&output, &al, &a, &b)?;
            if report.json {
                println!("{}", json!({ "done": {} }));
            }
            report.say(|| format!("Saved {}", output.display()));
            Ok(())
        }
        Step::Merge { photos, alignment, how, report } => {
            check_outputs(&how)?;
            let gpu = GpuStart::new(how.cpu);
            let (a, b) = photos.load()?;
            let al = files::load_alignment(Path::new(&alignment), &a, &b)?;
            if how.presentation && al.mode != StitchMode::Projection {
                return Err("--presentation needs photos aligned with --projection".into());
            }
            run_merge(&a, &b, &al, &how, gpu, &report, (0.0, 1.0))
        }
    }
}

fn run_whole(w: Whole) -> Result<(), String> {
    check_outputs(&w.merge)?;
    let gpu = GpuStart::new(w.merge.cpu);
    let (a, b) = w.photos.load()?;
    let al = run_align(&a, &b, &w.align, w.align.projection || w.merge.presentation, &w.report, (0.0, 0.5))?;
    run_merge(&a, &b, &al, &w.merge, gpu, &w.report, (0.5, 1.0))
}

fn main() -> ExitCode {
    let formats = format!("{EXAMPLES}\n\nOpens: {}\nSaves: {}", files::open_types(), files::save_types());
    let args = Whole::augment_args(Cli::command()).about(ABOUT).after_help(formats).get_matches();
    let result = match Cli::from_arg_matches(&args).unwrap_or_else(|e| e.exit()).step {
        Some(step) => run_step(step),
        None => run_whole(Whole::from_arg_matches(&args).unwrap_or_else(|e| e.exit())),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
