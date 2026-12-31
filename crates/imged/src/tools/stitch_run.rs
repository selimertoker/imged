//! Runs the stitching program, `imged-stitch` (crates/imged-stitch), for the
//! Stitch tool. The photos and the result go through uncompressed files
//! (NumPy arrays, see `imged_core::io::npy`) in a private folder, in memory
//! (`/dev/shm`) where there is one; the alignment is a JSON file there. The
//! program reports on its standard output, one JSON object per line.

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use imged_core::io::npy;
use imged_core::Pixels;
use serde::Deserialize;

const NAME: &str = "imged-stitch";

/// The program: next to imged itself, in PATH, or where `cargo install`
/// puts it.
pub fn find() -> Option<PathBuf> {
    let file = format!("{NAME}{}", std::env::consts::EXE_SUFFIX);
    let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.to_path_buf()));
    let path = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default();
    let cargo = std::env::var_os("HOME").map(|h| Path::new(&h).join(".cargo/bin"));
    beside.into_iter().chain(path).chain(cargo).map(|d| d.join(&file)).find(|p| p.is_file())
}

/// The two photos (fixed, moving), and the folder they are handed over in
/// (deleted when this is dropped).
pub struct Photos {
    pub pixels: (Arc<Pixels>, Arc<Pixels>),
    dir: OnceLock<PathBuf>,
}

impl Drop for Photos {
    fn drop(&mut self) {
        if let Some(d) = self.dir.get() {
            std::fs::remove_dir_all(d).ok();
        }
    }
}

impl Photos {
    pub fn new(fixed: Arc<Pixels>, moving: Arc<Pixels>) -> Photos {
        Photos { pixels: (fixed, moving), dir: OnceLock::new() }
    }

    /// The folder, with the photos written into it.
    fn dir(&self) -> Result<&Path, String> {
        if let Some(d) = self.dir.get() {
            return Ok(d);
        }
        let mut error = String::new();
        for base in [PathBuf::from("/dev/shm"), std::env::temp_dir()] {
            if !base.is_dir() {
                continue;
            }
            remove_leftovers(&base);
            let written = make_dir(&base).and_then(|d| {
                let save = |name: &str, px: &Pixels| npy::save(&d.join(name), px);
                let (a, b) = std::thread::scope(|s| {
                    let a = s.spawn(|| save("fixed.npy", &self.pixels.0));
                    (a.join().unwrap_or_else(|_| Err("stopped unexpectedly".into())), save("moving.npy", &self.pixels.1))
                });
                a.and(b).map(|()| d.clone()).inspect_err(|_| {
                    std::fs::remove_dir_all(&d).ok();
                })
            });
            match written {
                Ok(d) => return Ok(self.dir.get_or_init(|| d)),
                Err(e) => error = format!("Couldn't write the photos in {}: {e}", base.display()),
            }
        }
        Err(error)
    }
}

/// Makes a folder only this user can look into.
fn make_dir(base: &Path) -> Result<PathBuf, String> {
    let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();
    let dir = base.join(format!("{NAME}-{}-{:x}", std::process::id(), now.as_nanos()));
    #[allow(unused_mut)]
    let mut b = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
    b.create(&dir).map_err(|e| e.to_string())?;
    Ok(dir)
}

/// Deletes folders left by an imged that was killed: files in `/dev/shm`
/// would take up memory until the next restart.
fn remove_leftovers(base: &Path) {
    let old = |p: &Path| p.metadata().and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|e| e > Duration::from_secs(3600)));
    for entry in std::fs::read_dir(base).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(pid) = name.strip_prefix(NAME).and_then(|n| n.strip_prefix('-')?.split('-').next()?.parse::<u32>().ok()) else { continue };
        if Path::new("/proc/self").exists() && !Path::new(&format!("/proc/{pid}")).exists() && old(&entry.path()) {
            std::fs::remove_dir_all(entry.path()).ok();
        }
    }
}

/// Stops a running program from another thread.
#[derive(Clone, Default)]
pub struct Stop(Arc<Mutex<Running>>);

#[derive(Default)]
struct Running {
    stopped: bool,
    child: Option<Child>,
}

impl Stop {
    pub fn stop(&self) {
        let mut r = self.0.lock().unwrap_or_else(|e| e.into_inner());
        r.stopped = true;
        if let Some(c) = &mut r.child {
            c.kill().ok();
        }
    }
}

type Report<'a> = &'a dyn Fn(f32, &str);

/// Runs `program` and returns what it says when done.
fn run(program: &Path, args: &[OsString], dir: &Path, stop: &Stop, report: Report) -> Result<serde_json::Value, String> {
    let lock = || stop.0.lock().unwrap_or_else(|e| e.into_inner());
    let log = dir.join("errors.txt");
    let out = {
        let mut r = lock();
        if r.stopped {
            return Err("Stopped".into());
        }
        let mut child = File::create(&log)
            .and_then(|log| Command::new(program).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(log).spawn())
            .map_err(|e| format!("Couldn't run {}: {e}", program.display()))?;
        let out = child.stdout.take();
        r.child = Some(child);
        out
    };
    let mut done = None;
    for line in out.into_iter().flat_map(|o| BufReader::new(o).lines()).map_while(Result::ok) {
        let Ok(mut v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
        if let (Some(f), Some(what)) = (v["progress"].as_f64(), v["doing"].as_str()) {
            report(f as f32, what);
        } else if let Some(d) = v.get_mut("done") {
            done = Some(d.take());
        }
    }
    let child = lock().child.take();
    let status = child.map(|mut c| c.wait());
    match (status, done) {
        (Some(Ok(s)), Some(d)) if s.success() => Ok(d),
        (status, _) => {
            let said = std::fs::read_to_string(&log).unwrap_or_default();
            let error = said.lines().rev().find_map(|l| l.strip_prefix("error: "));
            Err(match (error, status) {
                (Some(e), _) => e.to_string(),
                (None, Some(Ok(s))) if !s.success() => format!("{NAME} failed ({s}) {}", said.trim()),
                _ => format!("{NAME} stopped without a result (is it as new as imged?)"),
            })
        }
    }
}

/// How the second photo fits onto the first: what the tool shows of it.
#[derive(Deserialize)]
pub struct Alignment {
    /// Matched points (fixed, moving), as pixel centers on each photo.
    pub matches: Vec<([f32; 2], [f32; 2])>,
    pub angle: f32,
    pub scale: f32,
    /// Median distance between matched points.
    pub residual: f32,
    pub quad_fixed: Option<[[f32; 2]; 4]>,
    pub quad_moving: Option<[[f32; 2]; 4]>,
}

pub struct AlignOptions {
    pub projection: bool,
    pub points: ([f32; 2], [f32; 2]),
}

pub struct MergeOptions {
    /// `--prefer`: ink, first or second.
    pub prefer: &'static str,
    pub presentation: bool,
    pub cpu: bool,
}

pub struct Merged {
    pub pixels: Pixels,
    /// Its top left corner on the fixed photo.
    pub offset: (i32, i32),
    /// In how many places the photos differed.
    pub conflicts: usize,
}

pub fn align(program: &Path, photos: &Photos, opt: &AlignOptions, stop: &Stop, report: Report) -> Result<Alignment, String> {
    #[derive(Deserialize)]
    struct Saved {
        alignment: Alignment,
    }
    let dir = photos.dir()?;
    // (Clicks on the outer half of the first pixels are just below 0.)
    let point = |p: [f32; 2]| format!("{},{}", p[0].max(0.0), p[1].max(0.0)).into();
    let mut args: Vec<OsString> = vec!["align".into(), dir.join("fixed.npy").into(), dir.join("moving.npy").into()];
    args.extend(["--json".into(), "-p".into(), point(opt.points.0), point(opt.points.1)]);
    args.extend(["-o".into(), dir.join("alignment.json").into()]);
    if opt.projection {
        args.push("--projection".into());
    }
    run(program, &args, dir, stop, report)?;
    let text = std::fs::read_to_string(dir.join("alignment.json")).map_err(|e| format!("Couldn't read the alignment: {e}"))?;
    let saved: Saved = serde_json::from_str(&text).map_err(|e| format!("Couldn't read the alignment: {e}"))?;
    Ok(saved.alignment)
}

/// Stitches photos that were aligned before (the alignment is in their folder).
pub fn merge(program: &Path, photos: &Photos, opt: &MergeOptions, stop: &Stop, report: Report) -> Result<Merged, String> {
    #[derive(Deserialize)]
    struct Done {
        offset: (i32, i32),
        conflicts: usize,
    }
    let dir = photos.dir()?;
    let out = dir.join("stitched.npy");
    let mut args: Vec<OsString> = vec!["merge".into(), dir.join("fixed.npy").into(), dir.join("moving.npy").into()];
    args.extend([dir.join("alignment.json").into(), "--json".into(), "--prefer".into(), opt.prefer.into()]);
    args.extend(["-o".into(), out.clone().into()]);
    if opt.presentation {
        args.push("--presentation".into());
    }
    if opt.cpu {
        args.push("--cpu".into());
    }
    let result = run(program, &args, dir, stop, report).and_then(|d| {
        let done: Done = serde_json::from_value(d).map_err(|e| format!("Couldn't read {NAME}'s answer: {e}"))?;
        let pixels = npy::load(&out).map_err(|e| format!("Couldn't read the stitched image: {e}"))?;
        Ok(Merged { pixels, offset: done.offset, conflicts: done.conflicts })
    });
    std::fs::remove_file(&out).ok();
    result
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use imged_core::Depth;

    fn photos() -> Photos {
        let px = Arc::new(Pixels::filled(Depth::U16, 3, 2, [0.5; 4]));
        Photos::new(px.clone(), px)
    }

    fn sh(script: &str, dir: &Path, stop: &Stop, report: Report) -> Result<serde_json::Value, String> {
        run(Path::new("/bin/sh"), &["-c".into(), script.into()], dir, stop, report)
    }

    #[test]
    fn photos_are_handed_over_and_deleted() {
        let p = photos();
        let dir = p.dir().unwrap().to_path_buf();
        assert_eq!(npy::load(&dir.join("moving.npy")).unwrap(), *p.pixels.1);
        let mode = std::os::unix::fs::PermissionsExt::mode(&dir.metadata().unwrap().permissions());
        assert_eq!(mode & 0o777, 0o700);
        assert_eq!(p.dir().unwrap(), dir, "written once");
        drop(p);
        assert!(!dir.exists());
    }

    #[test]
    fn reads_progress_results_and_errors() {
        let p = photos();
        let dir = p.dir().unwrap();
        let seen = Mutex::new(Vec::new());
        let report = |f: f32, s: &str| seen.lock().unwrap().push((f, s.to_string()));
        let script = r#"echo '{"progress":0.5,"doing":"Working"}'; echo noise; echo '{"done":{"conflicts":2}}'"#;
        assert_eq!(sh(script, dir, &Stop::default(), &report).unwrap()["conflicts"], 2);
        assert_eq!(*seen.lock().unwrap(), [(0.5, "Working".to_string())]);
        let e = sh("echo 'error: no match' >&2; exit 1", dir, &Stop::default(), &report).unwrap_err();
        assert_eq!(e, "no match");
        let e = sh("kill -SEGV $$", dir, &Stop::default(), &report).unwrap_err();
        assert!(e.contains("failed"), "{e}");
        assert!(run(Path::new("/no/such/program"), &[], dir, &Stop::default(), &report).is_err());
    }

    #[test]
    fn stops_the_program() {
        let p = photos();
        let dir = p.dir().unwrap();
        let stop = Stop::default();
        let s2 = stop.clone();
        let start = std::time::Instant::now();
        // Stopped as soon as it reports that it runs.
        let r = sh(r#"echo '{"progress":0,"doing":"x"}'; exec sleep 30"#, dir, &stop, &move |_, _| s2.stop());
        assert!(r.is_err() && start.elapsed() < Duration::from_secs(10));
        // Stopped before it started.
        assert!(sh("exit 0", dir, &stop, &|_, _| ()).is_err());
    }
}
