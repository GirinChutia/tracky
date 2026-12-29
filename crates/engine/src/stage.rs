//! One match stage: pick the tracks and detections it takes, score the pairs
//! worth looking at, and solve the assignment.

use tracky_core::assignment::Assigner;
use tracky_core::boxes::{Boxes, BoxesRef};
use tracky_core::candidates::Candidates;
use tracky_core::overlap::{Gating, OverlapScratch, iou_candidates};

use crate::plan::{CompiledStage, Factor};

/// What the stages of one frame read.
#[derive(Clone, Copy)]
pub(crate) struct Sides<'a> {
    pub(crate) track_boxes: BoxesRef<'a>,
    pub(crate) track_class: &'a [i32],
    pub(crate) det_boxes: BoxesRef<'a>,
    pub(crate) det_score: &'a [f32],
    pub(crate) det_class: &'a [i32],
    /// Whether any pair could differ in class, under `same_class`.
    pub(crate) check_class: bool,
}

/// Buffers of the match stages.
#[derive(Default)]
pub(crate) struct Matcher {
    tracks: Subset,
    dets: Subset,
    overlap: OverlapScratch,
    candidates: Candidates,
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
    /// its bits are cleared, so later stages do not see it.
    pub(crate) fn run(
        &mut self,
        stage: &CompiledStage,
        sides: Sides<'_>,
        track_bits: &mut [u8],
        det_bits: &mut [u8],
        rows: &mut Vec<u32>,
        cols: &mut Vec<u32>,
    ) {
        let take_tracks = self
            .tracks
            .select(track_bits, stage.tracks, sides.track_boxes);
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
            sides.track_boxes
        } else {
            self.tracks.boxes.as_ref()
        };
        let det_boxes = if all_dets {
            sides.det_boxes
        } else {
            self.dets.boxes.as_ref()
        };
        iou_candidates(
            track_boxes,
            det_boxes,
            stage.min_similarity,
            stage.buffer,
            Gating::Auto,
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

        // The candidates are already above the minimum unless a factor has
        // lowered them.
        let min = stage.min_similarity;
        let lowered = !stage.factors.is_empty();
        if sides.check_class {
            let track_class = if all_tracks {
                sides.track_class
            } else {
                let t = &mut self.tracks;
                gather(sides.track_class, &t.index, &mut t.class_id);
                &t.class_id
            };
            let det_class = if all_dets {
                sides.det_class
            } else {
                let d = &mut self.dets;
                gather(sides.det_class, &d.index, &mut d.class_id);
                &d.class_id
            };
            prune(&mut self.candidates, |row, col, gain| {
                track_class[row] == det_class[col] && gain > min
            });
        } else if lowered {
            prune(&mut self.candidates, |_, _, gain| gain > min);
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
