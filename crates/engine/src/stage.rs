//! One match stage: pick the tracks and detections it takes, score the pairs
//! worth looking at, and solve the assignment.

use tracky_core::assignment::Assigner;
use tracky_core::boxes::{Boxes, BoxesRef};
use tracky_core::candidates::Candidates;
use tracky_core::overlap::{Gating, OverlapScratch, iou_candidates};
use tracky_core::pairs::{DirectionScratch, add_direction, bbsi};
use tracky_core::tracks::Tracks;

use crate::plan::{CompiledStage, Factor, Measure};

/// What the stages of one frame read.
#[derive(Clone, Copy)]
pub(crate) struct Sides<'a> {
    pub(crate) tracks: &'a Tracks,
    /// Predicted box of each track.
    pub(crate) track_boxes: BoxesRef<'a>,
    /// Last observed box of each track, only filled if some stage reads it.
    pub(crate) last_boxes: BoxesRef<'a>,
    pub(crate) track_class: &'a [i32],
    pub(crate) det_boxes: BoxesRef<'a>,
    pub(crate) det_score: &'a [f32],
    pub(crate) det_class: &'a [i32],
    /// Whether any pair could differ in class, under `same_class`.
    pub(crate) check_class: bool,
}

impl<'a> Sides<'a> {
    /// The box of each track that `measure` compares detections with.
    fn track_side(&self, measure: Measure) -> BoxesRef<'a> {
        match measure {
            Measure::Iou {
                last_seen: true, ..
            } => self.last_boxes,
            _ => self.track_boxes,
        }
    }
}

/// Buffers of the match stages.
#[derive(Default)]
pub(crate) struct Matcher {
    tracks: Subset,
    dets: Subset,
    overlap: OverlapScratch,
    candidates: Candidates,
    direction: DirectionScratch,
    assigner: Assigner,
    pairs: Vec<(u32, u32)>,
}

/// The part of the tracks or detections that a stage takes, when not all.
#[derive(Default)]
struct Subset {
    /// Position of each member in the full arrays.
    index: Vec<u32>,
    boxes: Boxes,
    /// Classes, only filled when they are checked.
    class_id: Vec<i32>,
    /// Scores, only filled when a term needs them.
    score: Vec<f32>,
}

/// Which members of one side a stage takes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Take {
    None,
    /// All, so the full arrays are used and nothing is gathered.
    All,
    Some,
}

impl Subset {
    /// Find the members with a bit of `mask` set and gather their boxes.
    fn select(&mut self, bits: &[u8], mask: u8, boxes: BoxesRef<'_>) -> Take {
        let count: usize = bits.iter().map(|&b| usize::from(b & mask != 0)).sum();
        if count == 0 {
            return Take::None;
        }
        if count == bits.len() {
            return Take::All;
        }
        self.index.clear();
        self.index
            .extend((0..bits.len() as u32).filter(|&i| bits[i as usize] & mask != 0));
        gather(boxes.x1, &self.index, &mut self.boxes.x1);
        gather(boxes.y1, &self.index, &mut self.boxes.y1);
        gather(boxes.x2, &self.index, &mut self.boxes.x2);
        gather(boxes.y2, &self.index, &mut self.boxes.y2);
        Take::Some
    }
}

fn gather<T: Copy>(from: &[T], index: &[u32], to: &mut Vec<T>) {
    to.clear();
    to.extend(index.iter().map(|&i| from[i as usize]));
}

impl Matcher {
    /// Run one stage over the tracks and detections that still have a bit of
    /// the stage set. Each match is appended to `rows` and `cols`, and both of
    /// its bits are cleared, so later stages do not see it. `min` is the
    /// stage's minimum similarity for this frame.
    #[allow(clippy::too_many_arguments)] // Each is a different buffer.
    pub(crate) fn run(
        &mut self,
        stage: &CompiledStage,
        min: f32,
        sides: Sides<'_>,
        track_bits: &mut [u8],
        det_bits: &mut [u8],
        rows: &mut Vec<u32>,
        cols: &mut Vec<u32>,
    ) {
        let source = sides.track_side(stage.measure);
        let take_tracks = self.tracks.select(track_bits, stage.tracks, source);
        if take_tracks == Take::None {
            return;
        }
        let take_dets = self.dets.select(det_bits, stage.dets, sides.det_boxes);
        if take_dets == Take::None {
            return;
        }
        let all_tracks = take_tracks == Take::All;
        let all_dets = take_dets == Take::All;
        let track_boxes = if all_tracks {
            source
        } else {
            self.tracks.boxes.as_ref()
        };
        let det_boxes = if all_dets {
            sides.det_boxes
        } else {
            self.dets.boxes.as_ref()
        };
        let replaced = find_pairs(
            stage.measure,
            min,
            track_boxes,
            det_boxes,
            &mut self.overlap,
            &mut self.candidates,
        );

        for &factor in &stage.factors {
            match factor {
                Factor::Score => {
                    let score = if all_dets {
                        sides.det_score
                    } else {
                        gather(sides.det_score, &self.dets.index, &mut self.dets.score);
                        &self.dets.score
                    };
                    let c = &mut self.candidates;
                    for (gain, &col) in c.gain.iter_mut().zip(&c.col) {
                        *gain *= score[col as usize];
                    }
                }
            }
        }

        // The candidates are already above the minimum unless their value was
        // replaced or a factor has lowered it.
        let lowered = replaced || !stage.factors.is_empty();
        if sides.check_class {
            let track_class = if all_tracks {
                sides.track_class
            } else {
                gather(
                    sides.track_class,
                    &self.tracks.index,
                    &mut self.tracks.class_id,
                );
                &self.tracks.class_id
            };
            let det_class = if all_dets {
                sides.det_class
            } else {
                gather(sides.det_class, &self.dets.index, &mut self.dets.class_id);
                &self.dets.class_id
            };
            prune(&mut self.candidates, |row, col, gain| {
                track_class[row] == det_class[col] && gain > min
            });
        } else if lowered {
            prune(&mut self.candidates, |_, _, gain| gain > min);
        }

        // Only now: the penalty changes the values of the allowed pairs, never which pairs are allowed.
        if let Some(direction) = stage.prefer {
            add_direction(
                sides.tracks,
                (!all_tracks).then_some(&self.tracks.index[..]),
                det_boxes,
                direction,
                &mut self.direction,
                &mut self.candidates,
            );
        }

        self.assigner.solve(&self.candidates, &mut self.pairs);
        for &(row, col) in &self.pairs {
            let row = if all_tracks {
                row
            } else {
                self.tracks.index[row as usize]
            };
            let col = if all_dets {
                col
            } else {
                self.dets.index[col as usize]
            };
            track_bits[row as usize] = 0;
            det_bits[col as usize] = 0;
            rows.push(row);
            cols.push(col);
        }
    }
}

/// Fill `out` with the pairs worth looking at and their `IoU` or `BBSI`. An
/// `IoU` below `min` is already left out; `true` means that the values were
/// replaced and still have to be compared with it.
fn find_pairs(
    measure: Measure,
    min: f32,
    tracks: BoxesRef<'_>,
    dets: BoxesRef<'_>,
    scratch: &mut OverlapScratch,
    out: &mut Candidates,
) -> bool {
    match measure {
        Measure::Iou { buffer, .. } => {
            iou_candidates(tracks, dets, min, buffer, Gating::Auto, scratch, out);
            false
        }
        // `BBSI` looks at every overlapping pair.
        Measure::Bbsi => {
            iou_candidates(tracks, dets, 0.0, 0.0, Gating::Auto, scratch, out);
            bbsi(tracks, dets, out);
            true
        }
    }
}

/// Keep the pairs for which `keep(row, col, gain)` is true.
fn prune(c: &mut Candidates, keep: impl Fn(usize, usize, f32) -> bool) {
    let (mut start, mut kept) = (0, 0);
    for row in 0..c.rows() {
        let end = c.row_start[row + 1] as usize;
        for k in start..end {
            let (col, gain) = (c.col[k], c.gain[k]);
            c.col[kept] = col;
            c.gain[kept] = gain;
            kept += usize::from(keep(row, col as usize, gain));
        }
        start = end;
        c.row_start[row + 1] = kept as u32;
    }
    c.col.truncate(kept);
    c.gain.truncate(kept);
}
