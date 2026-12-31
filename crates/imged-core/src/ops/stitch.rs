//! Adding a stitched photo to the document. The stitching itself is done by
//! a separate program, `imged-stitch` (crates/imged-stitch), which the Stitch
//! tool runs.

use std::sync::Arc;

use rayon::prelude::*;

use crate::document::Document;
use crate::geom::Rect;
use crate::layer::{Layer, LayerId};
use crate::pixel::Channel;
use crate::pixels::Pixels;

/// The result of a stitch, ready to go into the document as one undo step.
#[derive(Clone, Debug, PartialEq)]
pub struct StitchApply {
    pub fixed: LayerId,
    pub moving: LayerId,
    pub merged: Arc<Pixels>,
    /// Canvas position of the merged layer.
    pub merged_offset: (i32, i32),
    /// Keep both photos, unchanged and hidden; otherwise they are removed.
    pub keep_sources: bool,
}

/// Adds the stitched layer above the two photos, hides (or removes) them,
/// leaving their pixels as they are, and fits the canvas. One undo step.
pub fn apply(doc: &mut Document, a: &StitchApply) -> bool {
    let (Some(fi), Some(mi)) = (doc.index_of(a.fixed), doc.index_of(a.moving)) else {
        return false;
    };
    let id = doc.alloc_id();
    let top = fi.max(mi);
    doc.structural("Stitch", |d| {
        let mut l = Layer::new(id, "Stitched", (*a.merged).clone(), a.merged_offset);
        l.group = d.layers[top].group;
        d.layers.insert(top + 1, l);
        if a.keep_sources {
            for l in d.layers.iter_mut().filter(|l| l.id == a.fixed || l.id == a.moving) {
                l.visible = false;
            }
        } else {
            d.layers.retain(|l| l.id != a.fixed && l.id != a.moving);
        }
        d.active = id;
        d.selected.retain(|s| *s != a.fixed && *s != a.moving);
        // Fit the canvas to the visible layers that have something in them
        // (the stitched one included), so nothing visible is cut off and an
        // empty background left over from tiling the photos doesn't count.
        let u = d
            .layers
            .iter()
            .filter(|l| l.visible && (l.id == id || has_content(&l.pixels)))
            .fold(Rect::default(), |u, l| u.union(&l.bounds()));
        if u != d.canvas_rect() {
            d.width = u.w;
            d.height = u.h;
            for l in &mut d.layers {
                l.offset = (l.offset.0 - u.x, l.offset.1 - u.y);
            }
            if let Some(sel) = d.selection.take() {
                d.selection = Some(Arc::new((*sel).clone().translated(-u.x, -u.y)));
            }
        }
        true
    })
}

fn has_content(p: &Pixels) -> bool {
    crate::dispatch!(p, b => b.data.par_chunks(4 * 4096).any(|c| c.chunks(4).any(|px| px[3].to_f32() > 0.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_adds_layer_and_grows_canvas() {
        let mut doc = Document::from_pixels(Pixels::new(crate::Depth::U8, 10, 10), "a");
        let a = doc.layers[0].id;
        let b = doc.add_layer_from("b", Pixels::new(crate::Depth::U8, 10, 10), (0, 0));
        let ap = StitchApply {
            fixed: a,
            moving: b,
            merged: Arc::new(Pixels::filled(crate::Depth::U8, 25, 10, [1.0; 4])),
            merged_offset: (-5, 0),
            keep_sources: true,
        };
        assert!(apply(&mut doc, &ap));
        assert_eq!((doc.width, doc.height), (25, 10));
        assert_eq!(doc.layers.len(), 3);
        let top = doc.layers.last().unwrap();
        assert_eq!(top.name, "Stitched");
        assert_eq!(top.offset, (0, 0));
        assert!(!doc.layer(a).unwrap().visible && !doc.layer(b).unwrap().visible);
        // The photos are untouched, only moved with the canvas.
        assert_eq!(doc.layer(b).unwrap().offset, (5, 0));
        assert_eq!(doc.layer(b).unwrap().pixels.width(), 10);
        doc.undo();
        assert_eq!(doc.layers.len(), 2);
        assert_eq!(doc.width, 10);
    }
}
