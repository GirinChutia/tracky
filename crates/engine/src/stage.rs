//! One match stage: pick the tracks and detections it takes, score the pairs
//! worth looking at, and solve the assignment.

use tracky_core::appearance::{
    BonusScratch, Rows, TrackVectors, Vectors, add_bonus, add_floor, appearance_candidates,
    floor_raises,
};
use tracky_core::assignment::Assigner;
use tracky_core::boxes::{Boxes, BoxesRef, OrientedBoxes, OrientedBoxesRef};
use tracky_core::candidates::Candidates;
use tracky_core::filter::Noise;
use tracky_core::oriented::{OrientedOverlapScratch, oriented_iou_candidates};
use tracky_core::overlap::{Gating, OverlapScratch, iou_candidates};
use tracky_core::pairs::{
    CueScratch, DirectionScratch, add_confidence, add_direction, add_direction_oriented,
    add_mahalanobis, add_mahalanobis_oriented, add_shape, add_shape_oriented, bbsi, bbsi_oriented,
    multiply_height_overlap,
};
use tracky_core::tracks::{TrackState, Tracks};

use crate::custom::{CustomDetections, CustomFactor, CustomPairs, CustomTracks};
use crate::error::Error;
use crate::plan::{CompiledStage, Factor, FadeMode, Geometry, Measure};

/// What the stages of one frame read.
#[derive(Clone, Copy)]
pub(crate) struct Sides<'a> {
    pub(crate) tracks: &'a Tracks,
    pub(crate) geometry: Geometry,
    /// Predicted box of each track.
    pub(crate) track_boxes: BoxesRef<'a>,
    /// Predicted oriented box of each track, when geometry is oriented.
    pub(crate) track_oriented: Option<OrientedBoxesRef<'a>>,
    /// Last observed box of each track, only filled if some stage reads it.
    pub(crate) last_boxes: BoxesRef<'a>,
    /// Last observed oriented box of each track, when geometry is oriented.
    pub(crate) last_oriented: Option<OrientedBoxesRef<'a>>,
    pub(crate) track_class: &'a [i32],
    /// Class-group key of each track, when class groups are set.
    pub(crate) track_class_keys: Option<&'a [u64]>,
    pub(crate) det_boxes: BoxesRef<'a>,
    /// Oriented detection boxes, when geometry is oriented.
    pub(crate) det_oriented: Option<OrientedBoxesRef<'a>>,
    pub(crate) det_score: &'a [f32],
    pub(crate) det_class: &'a [i32],
    /// Class-group key of each detection, when class groups are set.
    pub(crate) det_class_keys: Option<&'a [u64]>,
    /// Whether any pair could differ in class, under `same_class`.
    pub(crate) check_class: bool,
    /// Appearance vector of each track, in its slot.
    pub(crate) track_vectors: TrackVectors<'a>,
    /// Appearance vector of each detection, empty if the frame has none.
    pub(crate) det_vectors: &'a Vectors,
    /// Fading of lost tracks.
    pub(crate) fade: &'a FadeMode,
    /// Time of this frame, which the fading of lost tracks is measured to.
    pub(crate) now: f64,
    /// Noise of the Kalman filter, all 0 without one.
    pub(crate) noise: Noise,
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

    /// The oriented box of each track that `measure` compares detections with.
    fn track_side_oriented(&self, measure: Measure) -> OrientedBoxesRef<'a> {
        match measure {
            Measure::Iou {
                last_seen: true, ..
            } => self.last_oriented.expect("oriented sides have last boxes"),
            _ => self
                .track_oriented
                .expect("oriented sides have track boxes"),
        }
    }
}

/// Buffers of the match stages.
#[derive(Default)]
pub(crate) struct Matcher {
    tracks: Subset,
    dets: Subset,
    overlap: OverlapScratch,
    oriented_overlap: OrientedOverlapScratch,
    candidates: Candidates,
    direction: DirectionScratch,
    cue: CueScratch,
    /// Vectors of the stage's tracks and detections, copied in its order.
    track_vectors: Vectors,
    det_vectors: Vectors,
    bonus: BonusScratch,
    /// Values the floor would raise each candidate to, from the similarity before fading.
    floor: Vec<f32>,
    /// Track row of each candidate pair, for a custom factor.
    custom_rows: Vec<u32>,
    /// Factors returned by a custom factor, one per candidate pair.
    custom_factors: Vec<f32>,
    assigner: Assigner,
    pairs: Vec<(u32, u32)>,
}

/// The part of the tracks or detections that a stage takes, when not all.
#[derive(Default)]
struct Subset {
    /// Position of each member in the full arrays.
    index: Vec<u32>,
    boxes: Boxes,
    oriented_boxes: OrientedBoxes,
    /// Classes, only filled when they are checked.
    class_id: Vec<i32>,
    /// Class-group keys, only filled when classes are checked with groups.
    class_key: Vec<u64>,
    /// Scores, only filled when a term needs them.
    score: Vec<f32>,
    /// Ids, only filled for a custom factor.
    id: Vec<i64>,
    /// States as bytes, only filled for a custom factor.
    states: Vec<u8>,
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

    /// Find the members with a bit of `mask` set and gather their oriented boxes.
    fn select_oriented(&mut self, bits: &[u8], mask: u8, boxes: OrientedBoxesRef<'_>) -> Take {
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
        let subset = &mut self.oriented_boxes;
        gather(boxes.cx, &self.index, &mut subset.cx);
        gather(boxes.cy, &self.index, &mut subset.cy);
        gather(boxes.w, &self.index, &mut subset.w);
        gather(boxes.h, &self.index, &mut subset.h);
        gather(boxes.angle, &self.index, &mut subset.angle);
        gather(boxes.x1, &self.index, &mut subset.x1);
        gather(boxes.y1, &self.index, &mut subset.y1);
        gather(boxes.x2, &self.index, &mut subset.x2);
        gather(boxes.y2, &self.index, &mut subset.y2);
        Take::Some
    }
}

fn gather<T: Copy>(from: &[T], index: &[u32], to: &mut Vec<T>) {
    to.clear();
    to.extend(index.iter().map(|&i| from[i as usize]));
}

impl Matcher {
    /// Drop the candidate pairs of other classes, and those no longer above the minimum
    /// after a factor or a replaced value. `lowered` tells whether a value may have dropped.
    fn prune_pairs(
        &mut self,
        sides: &Sides<'_>,
        all: (bool, bool),
        min: f32,
        lowered: bool,
        compact_floor: bool,
    ) {
        let (all_tracks, all_dets) = all;
        if sides.check_class {
            if let (Some(track_keys), Some(det_keys)) =
                (sides.track_class_keys, sides.det_class_keys)
            {
                let track_key = if all_tracks {
                    track_keys
                } else {
                    gather(track_keys, &self.tracks.index, &mut self.tracks.class_key);
                    &self.tracks.class_key
                };
                let det_key = if all_dets {
                    det_keys
                } else {
                    gather(det_keys, &self.dets.index, &mut self.dets.class_key);
                    &self.dets.class_key
                };
                prune(
                    &mut self.candidates,
                    compact_floor.then_some(&mut self.floor),
                    |row, col, gain| track_key[row] == det_key[col] && gain > min,
                );
            } else {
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
                prune(
                    &mut self.candidates,
                    compact_floor.then_some(&mut self.floor),
                    |row, col, gain| track_class[row] == det_class[col] && gain > min,
                );
            }
        } else if lowered {
            prune(
                &mut self.candidates,
                compact_floor.then_some(&mut self.floor),
                |_, _, gain| gain > min,
            );
        }
    }

    /// Store what the floor would raise each candidate to, from the pre-fade similarity.
    fn prepare_floor(
        &mut self,
        stage: &CompiledStage,
        sides: &Sides<'_>,
        all_tracks: bool,
        all_dets: bool,
    ) {
        let floor = stage.floor.expect("a stage with a floor");
        floor_raises(
            &sides.track_vectors,
            (!all_tracks).then_some(&self.tracks.index[..]),
            sides.det_vectors,
            (!all_dets).then_some(&self.dets.index[..]),
            floor,
            &self.candidates,
            &mut self.floor,
        );
    }

    /// The appearance steps of a stage: the floor, then the bonus. They only raise the values of
    /// the allowed pairs, so which pairs are allowed does not change.
    fn appearance(
        &mut self,
        stage: &CompiledStage,
        sides: &Sides<'_>,
        all_tracks: bool,
        all_dets: bool,
        floor_before_fade: bool,
    ) {
        let track_rows = (!all_tracks).then_some(&self.tracks.index[..]);
        let det_rows = (!all_dets).then_some(&self.dets.index[..]);
        if let Some(floor) = stage.floor {
            if floor_before_fade {
                // The floor was applied before fading and compacted with the candidates.
                for (gain, &raised) in self.candidates.gain.iter_mut().zip(&self.floor) {
                    *gain = gain.max(raised);
                }
            } else {
                add_floor(
                    &sides.track_vectors,
                    track_rows,
                    sides.det_vectors,
                    det_rows,
                    floor,
                    &mut self.candidates,
                );
            }
        }
        if let Some(bonus) = stage.bonus {
            // Needs every pair of the stage, not only the candidates, so the stage's
            // vectors are copied in its order, see `add_bonus`.
            let track_count = if all_tracks {
                sides.track_vectors.count()
            } else {
                self.tracks.index.len()
            };
            gather_vectors(
                &sides.track_vectors,
                track_rows,
                track_count,
                &mut self.track_vectors,
            );
            let det_count = if all_dets {
                sides.det_vectors.len()
            } else {
                self.dets.index.len()
            };
            gather_vectors(
                sides.det_vectors,
                det_rows,
                det_count,
                &mut self.det_vectors,
            );
            add_bonus(
                &self.track_vectors,
                &self.det_vectors,
                bonus,
                &mut self.bonus,
                &mut self.candidates,
            );
        }
    }

    /// Run one stage over the tracks and detections that still have a bit of
    /// the stage set. Each match is appended to `rows` and `cols`, and both of
    /// its bits are cleared, so later stages do not see it. `min` is the
    /// stage's minimum similarity for this frame.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)] // Each is a different buffer.
    pub(crate) fn run<'custom, 'object>(
        &mut self,
        stage_index: usize,
        stage: &CompiledStage,
        min: f32,
        sides: &Sides<'_>,
        track_bits: &mut [u8],
        det_bits: &mut [u8],
        rows: &mut Vec<u32>,
        cols: &mut Vec<u32>,
        mut custom: Option<&'custom mut (dyn CustomFactor + 'object)>,
    ) -> Result<(), Error> {
        let oriented = sides.geometry == Geometry::Oriented;
        let source = sides.track_side(stage.measure);
        let source_oriented = oriented.then(|| sides.track_side_oriented(stage.measure));
        let take_tracks = match source_oriented {
            Some(boxes) => self.tracks.select_oriented(track_bits, stage.tracks, boxes),
            None => self.tracks.select(track_bits, stage.tracks, source),
        };
        if take_tracks == Take::None {
            return Ok(());
        }
        let take_dets = match sides.det_oriented {
            Some(boxes) if oriented => self.dets.select_oriented(det_bits, stage.dets, boxes),
            _ => self.dets.select(det_bits, stage.dets, sides.det_boxes),
        };
        if take_dets == Take::None {
            return Ok(());
        }
        let all_tracks = take_tracks == Take::All;
        let all_dets = take_dets == Take::All;
        let track_oriented = oriented.then(|| {
            if all_tracks {
                source_oriented.expect("oriented source")
            } else {
                self.tracks.oriented_boxes.as_ref()
            }
        });
        let det_oriented = oriented.then(|| {
            if all_dets {
                sides.det_oriented.expect("oriented detections")
            } else {
                self.dets.oriented_boxes.as_ref()
            }
        });
        let track_boxes = match track_oriented {
            Some(boxes) => oriented_aabb(boxes),
            None if all_tracks => source,
            None => self.tracks.boxes.as_ref(),
        };
        let det_boxes = match det_oriented {
            Some(boxes) => oriented_aabb(boxes),
            None if all_dets => sides.det_boxes,
            None => self.dets.boxes.as_ref(),
        };
        let replaced = if oriented {
            find_candidates_oriented(
                stage.measure,
                min,
                sides,
                &self.tracks.index,
                &self.dets.index,
                all_tracks,
                all_dets,
                track_oriented.expect("oriented track boxes"),
                det_oriented.expect("oriented detection boxes"),
                &mut self.oriented_overlap,
                &mut self.candidates,
            )
        } else {
            find_candidates(
                stage.measure,
                min,
                sides,
                &self.tracks.index,
                &self.dets.index,
                all_tracks,
                all_dets,
                track_boxes,
                det_boxes,
                &mut self.overlap,
                &mut self.candidates,
            )
        };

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
                Factor::HeightOverlap => {
                    multiply_height_overlap(track_boxes, det_boxes, &mut self.candidates);
                }
                Factor::Custom { index } => {
                    if self.candidates.gain.is_empty() {
                        continue;
                    }
                    let track_ids: &[i64] = if all_tracks {
                        sides.tracks.id()
                    } else {
                        gather(sides.tracks.id(), &self.tracks.index, &mut self.tracks.id);
                        &self.tracks.id
                    };
                    let track_scores: &[f32] = if all_tracks {
                        sides.tracks.score()
                    } else {
                        gather(
                            sides.tracks.score(),
                            &self.tracks.index,
                            &mut self.tracks.score,
                        );
                        &self.tracks.score
                    };
                    let track_classes: &[i32] = if all_tracks {
                        sides.tracks.class_id()
                    } else {
                        gather(
                            sides.tracks.class_id(),
                            &self.tracks.index,
                            &mut self.tracks.class_id,
                        );
                        &self.tracks.class_id
                    };
                    let states = sides.tracks.state();
                    self.tracks.states.clear();
                    if all_tracks {
                        self.tracks
                            .states
                            .extend(states.iter().map(|&state| state as u8));
                    } else {
                        self.tracks
                            .states
                            .extend(self.tracks.index.iter().map(|&i| states[i as usize] as u8));
                    }
                    let det_scores: &[f32] = if all_dets {
                        sides.det_score
                    } else {
                        gather(sides.det_score, &self.dets.index, &mut self.dets.score);
                        &self.dets.score
                    };
                    let det_classes: &[i32] = if all_dets {
                        sides.det_class
                    } else {
                        gather(sides.det_class, &self.dets.index, &mut self.dets.class_id);
                        &self.dets.class_id
                    };
                    self.custom_rows.clear();
                    for row in 0..self.candidates.rows() {
                        let start = self.candidates.row_start[row] as usize;
                        let end = self.candidates.row_start[row + 1] as usize;
                        self.custom_rows
                            .extend(std::iter::repeat_n(row as u32, end - start));
                    }
                    let count = self.candidates.gain.len();
                    self.custom_factors.resize(count, 0.0);
                    let Some(hook) = custom.as_deref_mut() else {
                        return Err(Error::CustomMissing {
                            stage: stage_index,
                            factor_index: index,
                        });
                    };
                    let tracks = CustomTracks {
                        ids: track_ids,
                        boxes: track_boxes,
                        oriented_boxes: track_oriented,
                        scores: track_scores,
                        class_ids: track_classes,
                        states: &self.tracks.states,
                    };
                    let dets = CustomDetections {
                        boxes: det_boxes,
                        oriented_boxes: det_oriented,
                        scores: det_scores,
                        class_ids: det_classes,
                    };
                    let pairs = CustomPairs {
                        tracks: &self.custom_rows,
                        dets: &self.candidates.col,
                    };
                    hook.evaluate(
                        stage_index,
                        index,
                        tracks,
                        dets,
                        pairs,
                        &mut self.custom_factors,
                    )
                    .map_err(|message| Error::Custom {
                        stage: stage_index,
                        factor_index: index,
                        message,
                    })?;
                    for (i, &value) in self.custom_factors.iter().enumerate() {
                        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                            return Err(Error::Custom {
                                stage: stage_index,
                                factor_index: index,
                                message: format!(
                                    "value {i} must be finite and between 0 and 1, got {value:?}"
                                ),
                            });
                        }
                    }
                    let factors = &self.custom_factors;
                    for (gain, &factor) in self.candidates.gain.iter_mut().zip(factors) {
                        *gain *= factor;
                    }
                }
            }
        }

        // Only spatial measures fade: an appearance match must not become less likely
        // because the track has been unseen.
        let fade_active = sides.fade.any() && stage.measure.fades();
        // When fading is on, the floor's test reads the similarity before fading. Compute
        // what it would raise each pair to now; apply it after pruning, so the minimum
        // still decides which pairs are allowed using the faded value.
        let floor_before_fade = fade_active && stage.floor.is_some();
        if floor_before_fade {
            self.prepare_floor(stage, sides, all_tracks, all_dets);
        }

        // Overlap pruning above used the value before fading. That is safe: a factor is at
        // most 1, so a pair below the minimum before fading stays below it after.
        if fade_active {
            let index = (!all_tracks).then_some(&self.tracks.index[..]);
            fade_pairs(
                &mut self.candidates,
                sides.fade,
                sides.now,
                sides.tracks,
                sides.track_class,
                index,
            );
        }

        let lowered = replaced || !stage.factors.is_empty() || fade_active;
        self.prune_pairs(
            sides,
            (all_tracks, all_dets),
            min,
            lowered,
            floor_before_fade,
        );

        self.appearance(stage, sides, all_tracks, all_dets, floor_before_fade);
        // Derived again: the appearance step borrows the matcher.
        let track_oriented = oriented.then(|| {
            if all_tracks {
                source_oriented.expect("oriented source")
            } else {
                self.tracks.oriented_boxes.as_ref()
            }
        });
        let det_oriented = oriented.then(|| {
            if all_dets {
                sides.det_oriented.expect("oriented detections")
            } else {
                self.dets.oriented_boxes.as_ref()
            }
        });
        let track_boxes = match track_oriented {
            Some(boxes) => oriented_aabb(boxes),
            None if all_tracks => source,
            None => self.tracks.boxes.as_ref(),
        };
        let det_boxes = match det_oriented {
            Some(boxes) => oriented_aabb(boxes),
            None if all_dets => sides.det_boxes,
            None => self.dets.boxes.as_ref(),
        };

        // Only now: the penalty changes the values of the allowed pairs, never which pairs are allowed.
        if let Some(direction) = stage.prefer {
            if oriented {
                add_direction_oriented(
                    sides.tracks,
                    (!all_tracks).then_some(&self.tracks.index[..]),
                    det_oriented.expect("oriented detection boxes"),
                    direction,
                    &mut self.direction,
                    &mut self.candidates,
                );
            } else {
                add_direction(
                    sides.tracks,
                    (!all_tracks).then_some(&self.tracks.index[..]),
                    det_boxes,
                    direction,
                    &mut self.direction,
                    &mut self.candidates,
                );
            }
        }
        if let Some(confidence) = stage.confidence {
            add_confidence(
                sides.tracks.score(),
                (!all_tracks).then_some(&self.tracks.index[..]),
                sides.det_score,
                (!all_dets).then_some(&self.dets.index[..]),
                confidence.weight,
                &mut self.candidates,
            );
        }
        if let Some(shape) = stage.shape {
            if oriented {
                add_shape_oriented(
                    track_oriented.expect("oriented track boxes"),
                    det_oriented.expect("oriented detection boxes"),
                    shape.weight,
                    &mut self.cue,
                    &mut self.candidates,
                );
            } else {
                add_shape(
                    track_boxes,
                    det_boxes,
                    shape.weight,
                    &mut self.cue,
                    &mut self.candidates,
                );
            }
        }
        if let Some(mahalanobis) = stage.mahalanobis {
            if oriented {
                add_mahalanobis_oriented(
                    sides.tracks,
                    sides.track_oriented.expect("oriented predicted boxes"),
                    (!all_tracks).then_some(&self.tracks.index[..]),
                    det_oriented.expect("oriented detection boxes"),
                    sides.noise.r,
                    mahalanobis.weight,
                    &mut self.cue,
                    &mut self.candidates,
                );
            } else {
                add_mahalanobis(
                    sides.tracks,
                    sides.track_boxes,
                    (!all_tracks).then_some(&self.tracks.index[..]),
                    det_boxes,
                    sides.noise.r,
                    mahalanobis.weight,
                    &mut self.cue,
                    &mut self.candidates,
                );
            }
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
        Ok(())
    }
}

/// The cached axis-aligned bounds of borrowed oriented boxes.
fn oriented_aabb(boxes: OrientedBoxesRef<'_>) -> BoxesRef<'_> {
    BoxesRef {
        x1: boxes.x1,
        y1: boxes.y1,
        x2: boxes.x2,
        y2: boxes.y2,
    }
}

/// Oriented counterpart of [`find_candidates`].
#[allow(clippy::too_many_arguments)]
fn find_candidates_oriented(
    measure: Measure,
    min: f32,
    sides: &Sides<'_>,
    track_index: &[u32],
    det_index: &[u32],
    all_tracks: bool,
    all_dets: bool,
    track_boxes: OrientedBoxesRef<'_>,
    det_boxes: OrientedBoxesRef<'_>,
    overlap: &mut OrientedOverlapScratch,
    out: &mut Candidates,
) -> bool {
    match measure {
        Measure::Appearance => {
            appearance_candidates(
                &sides.track_vectors,
                (!all_tracks).then_some(track_index),
                sides.det_vectors,
                (!all_dets).then_some(det_index),
                min,
                out,
            );
            false
        }
        Measure::Iou { buffer, .. } => {
            oriented_iou_candidates(
                track_boxes,
                det_boxes,
                min,
                buffer,
                Gating::Auto,
                overlap,
                out,
            );
            false
        }
        Measure::Bbsi => {
            oriented_iou_candidates(track_boxes, det_boxes, 0.0, 0.0, Gating::Auto, overlap, out);
            bbsi_oriented(track_boxes, det_boxes, out);
            true
        }
    }
}

/// Fill `out` with the candidate pairs of a stage, from boxes or appearance vectors.
#[allow(clippy::too_many_arguments)] // Each is a different side or buffer.
fn find_candidates(
    measure: Measure,
    min: f32,
    sides: &Sides<'_>,
    track_index: &[u32],
    det_index: &[u32],
    all_tracks: bool,
    all_dets: bool,
    track_boxes: BoxesRef<'_>,
    det_boxes: BoxesRef<'_>,
    overlap: &mut OverlapScratch,
    out: &mut Candidates,
) -> bool {
    match measure {
        Measure::Appearance => {
            appearance_candidates(
                &sides.track_vectors,
                (!all_tracks).then_some(track_index),
                sides.det_vectors,
                (!all_dets).then_some(det_index),
                min,
                out,
            );
            false
        }
        measure => find_pairs(measure, min, track_boxes, det_boxes, overlap, out),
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
        // Appearance pairs come from the vectors, not the boxes; see `Matcher::run`.
        Measure::Appearance => unreachable!("appearance pairs are found from the vectors"),
    }
}

/// Copy the vectors of `count` members of a side, in the stage's order. `index` gives the
/// position in `source` of each member, or nothing if the stage takes all of them.
fn gather_vectors(source: &impl Rows, index: Option<&[u32]>, count: usize, out: &mut Vectors) {
    let dim = source.dim();
    out.dim = dim;
    out.values.clear();
    out.present.clear();
    for i in 0..count {
        let j = index.map_or(i, |index| index[i] as usize);
        if let Some(vector) = source.get(j) {
            out.present.push(true);
            out.values.extend_from_slice(vector);
        } else {
            out.present.push(false);
            out.values.resize(out.values.len() + dim, 0.0);
        }
    }
}

/// Multiply the pairs of each lost track by its factor. `index` gives the track of each
/// row, or nothing if the stage takes all tracks. Allocates nothing.
fn fade_pairs(
    c: &mut Candidates,
    fade: &FadeMode,
    now: f64,
    tracks: &Tracks,
    track_class: &[i32],
    index: Option<&[u32]>,
) {
    match fade {
        FadeMode::Off => {}
        FadeMode::Uniform(fade) => {
            let (state, last_seen) = (tracks.state(), tracks.last_seen());
            for row in 0..c.rows() {
                let track = index.map_or(row, |index| index[row] as usize);
                if state[track] != TrackState::Lost {
                    continue;
                }
                let factor = fade.factor(now - last_seen[track]);
                let (start, end) = (c.row_start[row] as usize, c.row_start[row + 1] as usize);
                for gain in &mut c.gain[start..end] {
                    *gain *= factor;
                }
            }
        }
        FadeMode::PerClass(_) => {
            let (state, last_seen) = (tracks.state(), tracks.last_seen());
            for row in 0..c.rows() {
                let track = index.map_or(row, |index| index[row] as usize);
                if state[track] != TrackState::Lost {
                    continue;
                }
                let Some(fade) = fade.for_class(track_class[track]) else {
                    continue;
                };
                let factor = fade.factor(now - last_seen[track]);
                let (start, end) = (c.row_start[row] as usize, c.row_start[row + 1] as usize);
                for gain in &mut c.gain[start..end] {
                    *gain *= factor;
                }
            }
        }
    }
}

/// Keep the pairs for which `keep(row, col, gain)` is true. `extra`, when given, holds one
/// value per candidate and is compacted the same way.
fn prune(
    c: &mut Candidates,
    extra: Option<&mut Vec<f32>>,
    keep: impl Fn(usize, usize, f32) -> bool,
) {
    if let Some(values) = extra {
        prune_with(c, values, keep);
    } else {
        prune_plain(c, keep);
    }
}

fn prune_plain(c: &mut Candidates, keep: impl Fn(usize, usize, f32) -> bool) {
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

fn prune_with(c: &mut Candidates, values: &mut Vec<f32>, keep: impl Fn(usize, usize, f32) -> bool) {
    let (mut start, mut kept) = (0, 0);
    for row in 0..c.rows() {
        let end = c.row_start[row + 1] as usize;
        for k in start..end {
            let (col, gain) = (c.col[k], c.gain[k]);
            c.col[kept] = col;
            c.gain[kept] = gain;
            values[kept] = values[k];
            kept += usize::from(keep(row, col as usize, gain));
        }
        start = end;
        c.row_start[row + 1] = kept as u32;
    }
    c.col.truncate(kept);
    c.gain.truncate(kept);
    values.truncate(kept);
}
