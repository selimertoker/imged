# imged

A small, layer-based image editor for Linux, written in Rust. It aims to sit
between MS Paint and GIMP: quick to understand, but with real layers,
per-layer color depth (8-bit, 16-bit, 32-bit float), transparency
everywhere and HDR support.

## Build and run

Requires Rust 1.95 or newer.

```sh
cargo build --release      # imged and imged-stitch, in target/release
cargo run --release -- [image] [more images as layers…]
```

`imged-stitch` does the photo stitching and needs OpenCV. To leave it out, put
a `#` before its line in `default-members` in `Cargo.toml`. `cargo run` alone
doesn't build it.

| For | Debian/Ubuntu | Fedora | Arch |
|---|---|---|---|
| HEIC/HEIF | `libheif-dev` | `libheif-devel` | `libheif` |
| Opening AVIF | `libdav1d-dev` | `libdav1d-devel` | `dav1d` |
| imged-stitch (also needs the two above) | `libopencv-dev clang libclang-dev` | `opencv-devel clang-devel` | `opencv clang` |

* Without `imged-stitch`, opening AVIF needs `--features avif-decode`.
* To build without HEIC support, use `--no-default-features --features jxl`.
  If HEIC files don't open or save, install libheif's `libde265` and `x265`
  plugins (`libheif-plugin-*`).
* Programs are built for your own CPU and may not run on older ones; remove
  `.cargo/config.toml` to build portable ones.
* `WGPU_BACKEND=gl` forces OpenGL instead of Vulkan, and `IMGED_RENDERER=cpu`
  composites the canvas on the CPU.
* Settings are kept in `~/.local/share/imged/settings.json`.

## Features

Press F1 for all keyboard shortcuts.

* **Formats:** PNG, JPEG, GIF, WebP, TIFF, BMP, ICO, TGA, QOI, PNM, farbfeld,
  OpenEXR, Radiance HDR, PFM, AVIF, HEIC, JPEG XL (saved lossless), NumPy
  arrays (`.npy`) and headerless raw pixels (**File → Import raw…**).
* **Projects** are layered `.psd` files that other editors can open. Masks,
  blend modes and effects made in other editors are not applied. All layers
  are saved at the depth of the deepest one. Changed projects are autosaved
  every minute to `/tmp/imged-autosave-…/` (the File menu shows where).
* **Transparent paint erases:** painting replaces pixels, alpha included.
  Choose **Blend over** for the usual behavior.
* **Every layer has its own depth**, and float layers keep HDR values. The
  exposure and sRGB controls in the status bar only change the view.
* **Shapes and text stay editable** in their own layers until you rasterize
  them or edit their pixels.
* **Filter layers** apply color filters to everything below them, where they
  are painted, without changing those pixels.
* **Apply to** sets whether transforms and filters change the layer, the whole
  image or the selection. Painting isn't limited to the selection yet.
* **Resize → To rectangle** straightens something photographed at an angle:
  put the corner markers on the corners of a page or a screen, and it becomes
  the whole picture. The rest is cut off.
* **Edit with ImageMagick…** runs any ImageMagick or GraphicsMagick command on
  the chosen layers or the image.
* **Stitch photos** joins overlapping photos of a whiteboard or of a projected
  document (see below).

## Stitching photos

Click the same letter on two photos in the Stitch tool, or use `imged-stitch`
on its own:

```sh
imged-stitch left.jpg right.jpg -p 3470,1630 1965,1775 -o board.png
```

`-p` is the pixel position of the same letter on the first and on the second
photo, as image viewers show them (turned as their metadata says). It opens
and saves the same formats as imged, except headerless raw.

| Option | In imged | |
|---|---|---|
| `--projection` | Projection | For a projected document scrolled between the photos: uses only the projected area |
| `--presentation` | Try to remove borders | Also keeps title bars and taskbars out of the document |
| `--prefer first` / `second` | Prefer upper layer where they differ | Which photo to show where they differ (default: the one with writing there) |
| `--cpu` | | Don't use the GPU |

`imged-stitch align` and `imged-stitch merge` do the two steps separately.
`--help` lists everything.

imged looks for `imged-stitch` next to its own program, in `PATH` and in
`~/.cargo/bin`.

## Development

| Crate | |
|---|---|
| `imged-core` | Documents, edits (`Command`), filters and file formats; no window or GPU |
| `imged-gpu` | Layer textures and compute shaders (wgpu); no window |
| `imged` | The editor (egui) |
| `imged-stitch` | The stitching program (OpenCV); imged runs it as a separate process |

Run the tests with:

```sh
cargo test
```

`imged-stitch` uses `imged-core` and `imged-gpu`. If you left it out of the
build, test with `cargo test --workspace` after changing those.

`vendor/ag-psd` is the `ag-psd` crate with a small fix, so other programs
accept 16 and 32-bit projects.
