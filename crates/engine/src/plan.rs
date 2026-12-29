//! The config as plain data, and its checked, resolved form.

use tracky_core::filter::Noise;
use tracky_core::pairs;

use crate::error::Error;

/// Detection kinds, as bits.
pub mod dets {
    /// Score above the strong level.
    pub const STRONG: u8 = 1;
    /// Score above the weak level and at most the strong level.
    pub const WEAK: u8 = 2;
}

/// Track states, as bits: `1 << TrackState as u8`.
pub mod states {
    /// New and not yet confirmed.
    pub const TENTATIVE: u8 = 1;
    /// Confirmed and matched in the previous frame.
    pub const CONFIRMED: u8 = 2;
    /// Confirmed and unmatched in the previous frame.
    pub const LOST: u8 = 4;
}

/// Largest motion noise and `IoU` buffer. Far beyond any use, and small enough
/// that variances and enlarged areas stay finite in `f32`.
const LARGEST: f32 = 1e6;
/// Smallest detection noise. Below it the measurement variance of the smallest
/// box would underflow to 0.
const SMALLEST_DETECTION_NOISE: f32 = 1e-6;
/// Largest `max_tracks`. The storage is allocated up front.
const MOST_TRACKS: usize = 1_000_000;
/// Most observations a velocity or a direction may span. Each track keeps them.
const MOST_STEPS: u32 = 30;
/// Largest `per_radian`. A larger penalty would only drown the similarity.
const LARGEST_PER_RADIAN: f32 = 10.0;
/// Largest `min_shift`, in box sizes.
const LARGEST_SHIFT: f32 = 100.0;
/// Two boxes without overlap have a `BBSI` of at most this, so a stage that asks
/// for more only needs to look at overlapping ones.
const BBSI_WITHOUT_OVERLAP: f32 = 1.0 / 3.0;
/// The largest `f32` below 1.
pub(crate) const BELOW_ONE: f32 = 1.0 - f32::EPSILON / 2.0;

/// A tracker config as plain data. [`Plan::new`] checks it.
#[derive(Clone, Debug)]
pub struct Spec {
    /// Which scores count as strong and weak.
    pub scores: ScoreLevels,
    /// How a track is expected to move between frames.
    pub motion: Motion,
    /// Match stages, run in order. At least one.
    pub stages: Vec<Stage>,
    /// When tracks are confirmed and removed.
    pub lifecycle: Lifecycle,
    /// A track only matches detections of the class of its latest match.
    pub same_class: bool,
    /// Width and height of the image in pixels. Needed with an edge margin.
    pub image_size: Option<(f64, f64)>,
}

/// Score limits, each in 0 to 1. Every limit means "above".
#[derive(Clone, Copy, Debug)]
pub struct ScoreLevels {
    /// Above this a detection is strong.
    pub strong: f32,
    /// Above this it is weak, at or below it is ignored. At most `strong`.
    pub weak: f32,
    /// An unmatched strong detection above this starts a track. Below `strong`
    /// only if one of the steps below is set.
    pub new_track: f32,
    /// Added to `strong` for every tenfold increase in the number of objects in
    /// the frame, -1 to 1.
    pub strong_per_tenfold: f32,
    /// The same for `new_track`.
    pub new_track_per_tenfold: f32,
}

/// How a track is expected to move.
#[derive(Clone, Copy, Debug)]
pub enum Motion {
    /// A Kalman filter with constant velocity.
    ConstantVelocity(ConstantVelocity),
    /// The average velocity of the latest observations, without a filter.
    AverageVelocity {
        /// Observations the average spans, 1 to 30.
        steps: u32,
    },
    /// The track stays where it was last seen.
    Stationary,
}

/// Standard deviations in box sizes (width for x and w, height for y and h),
/// each at most 1e6.
#[derive(Clone, Copy, Debug)]
pub struct ConstantVelocity {
    /// How far the position drifts in one second. 0 or more.
    pub position_noise: f32,
    /// How much the speed changes in one second. 0 or more.
    pub velocity_noise: f32,
    /// Error of a detected box. At least 1e-6.
    pub detection_noise: f32,
    /// Position uncertainty of a new track. 0 or more.
    pub start_position_noise: f32,
    /// Velocity uncertainty of a new track, per second. 0 or more.
    pub start_velocity_noise: f32,
    /// A track matched after missed frames first runs its filter again through
    /// them, on a straight path to the new detection.
    pub replay_gaps: bool,
}

/// One match stage.
#[derive(Clone, Debug)]
pub struct Stage {
    /// Which detections, as [`dets`] bits.
    pub dets: u8,
    /// Which tracks, as [`states`] bits, by their state when the frame began.
    pub tracks: u8,
    /// Terms that are multiplied. Exactly one must be an `IoU` or `BBSI`.
    pub similarity: Vec<Term>,
    /// A pair must be above this, in `[0, 1)`, and at least 1/3 with `BBSI`.
    pub min_similarity: f32,
    /// Added to `min_similarity` for every tenfold increase in the number of
    /// objects in the frame, -1 to 1.
    pub min_similarity_per_tenfold: f32,
    /// Changes which allowed pairs are chosen, never which are allowed. At most
    /// one.
    pub prefer: Vec<Direction>,
}

/// Prefer a pair that moves on in the direction of the track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Direction {
    /// Subtracted per radian of the angle between the directions, 0 to 10.
    pub per_radian: f32,
    /// Observations that the directions span, 1 to 30.
    pub steps: u32,
    /// Directions shorter than this many box sizes are ignored, 0 to 100.
    pub min_shift: f32,
}

/// One factor of a similarity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Term {
    /// Overlap of the two boxes, each first enlarged by `buffer` times its
    /// width and height on every side.
    Iou {
        /// 0 or more, at most 1e6.
        buffer: f32,
    },
    /// The same, with the box where the track was last seen instead of where it
    /// is predicted to be.
    IouLastSeen {
        /// 0 or more, at most 1e6.
        buffer: f32,
    },
    /// Score of the detection.
    Score,
    /// Overlap, distance and shape of the predicted box and the detection.
    Bbsi,
}

/// When tracks are confirmed and removed.
#[derive(Clone, Copy, Debug)]
pub struct Lifecycle {
    /// Matches, counting the first detection, before a track is confirmed. At
    /// least 1.
    pub confirm_hits: u32,
    /// A lost track is removed once unseen for more than this, in seconds. 0
    /// removes it at its first miss.
    pub max_unseen_s: f64,
    /// Fixed capacity, 1 to 1,000,000.
    pub max_tracks: usize,
    /// A lost track whose last box has its centre within this fraction of the
    /// image from a side is removed by `edge_unseen_s` instead. In `[0, 0.5)`,
    /// 0 for no such rule.
    pub edge_margin: f64,
    /// `max_unseen_s` of those tracks.
    pub edge_unseen_s: f64,
}

/// A checked [`Spec`] with everything resolved that does not depend on a frame.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)] // Independent switches.
pub struct Plan {
    pub(crate) scores: ScoreLevels,
    pub(crate) motion: CompiledMotion,
    /// Noise of the Kalman filter, all 0 without one.
    pub(crate) noise: Noise,
    pub(crate) stages: Vec<CompiledStage>,
    pub(crate) lifecycle: Lifecycle,
    pub(crate) same_class: bool,
    /// Observations to keep of each track, 0 if nothing reads them.
    pub(crate) history: usize,
    pub(crate) replay: bool,
    /// Whether some stage reads the last observed boxes.
    pub(crate) last_seen: bool,
    /// Whether some level depends on the number of objects.
    pub(crate) scaled: bool,
    pub(crate) edge: Option<Edge>,
}

/// [`Motion`] without what is only needed to check it.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CompiledMotion {
    Kalman,
    /// The average over `steps` observations.
    Average {
        steps: usize,
    },
    Stationary,
}

/// The part of the image where lost tracks have their own time limit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Edge {
    width: f64,
    height: f64,
    margin: f64,
    pub(crate) unseen_s: f64,
}

impl Edge {
    /// Whether the centre of a box is close to a side of the image.
    pub(crate) fn near(&self, bbox: [f32; 4]) -> bool {
        let [x1, y1, x2, y2] = bbox.map(f64::from);
        let close = |at: f64, size: f64| at < self.margin * size || size - at < self.margin * size;
        close(f64::midpoint(x1, x2), self.width) || close(f64::midpoint(y1, y2), self.height)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledStage {
    pub(crate) dets: u8,
    pub(crate) tracks: u8,
    /// The one `IoU` or `BBSI` term.
    pub(crate) measure: Measure,
    /// The other terms. Each is at most 1, so a pair that is not above
    /// `min_similarity` without them cannot pass, and they only lower it.
    pub(crate) factors: Vec<Factor>,
    pub(crate) min_similarity: f32,
    pub(crate) per_tenfold: f32,
    pub(crate) prefer: Option<pairs::Direction>,
}

/// The term that finds the candidate pairs and gives their value.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Measure {
    Iou { buffer: f32, last_seen: bool },
    Bbsi,
}

impl CompiledStage {
    /// The lowest minimum this stage may be given.
    pub(crate) fn lowest_minimum(&self) -> f32 {
        match self.measure {
            Measure::Iou { .. } => 0.0,
            Measure::Bbsi => BBSI_WITHOUT_OVERLAP,
        }
    }
}

/// A term that only rescales candidate pairs.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Factor {
    Score,
}

impl Plan {
    /// Check `spec` and resolve it.
    ///
    /// # Errors
    ///
    /// The first value that the engine could not work with.
    pub fn new(spec: &Spec) -> Result<Self, Error> {
        let ScoreLevels {
            strong,
            weak,
            new_track,
            strong_per_tenfold,
            new_track_per_tenfold,
        } = spec.scores;
        for (name, value) in [("strong", strong), ("weak", weak), ("new_track", new_track)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::ScoreLevel { name, value });
            }
        }
        if weak > strong {
            return Err(Error::ScoreOrder { weak, strong });
        }
        for (name, value) in [
            ("strong_per_tenfold", strong_per_tenfold),
            ("new_track_per_tenfold", new_track_per_tenfold),
        ] {
            if !(-1.0..=1.0).contains(&value) {
                return Err(Error::ScoreStep { name, value });
            }
        }
        let scores_scaled = strong_per_tenfold != 0.0 || new_track_per_tenfold != 0.0;
        if !scores_scaled && new_track < strong {
            return Err(Error::NewTrackOrder { new_track, strong });
        }

        let (motion, noise, replay) = compile_motion(spec.motion)?;

        if spec.stages.is_empty() {
            return Err(Error::NoStages);
        }
        let stages: Vec<CompiledStage> = spec
            .stages
            .iter()
            .enumerate()
            .map(|(i, s)| compile(i, s))
            .collect::<Result<_, _>>()?;

        let life = spec.lifecycle;
        if life.confirm_hits == 0 {
            return Err(Error::ConfirmHits);
        }
        if life.max_unseen_s.is_nan() || life.max_unseen_s < 0.0 {
            return Err(Error::MaxUnseen {
                value: life.max_unseen_s,
            });
        }
        if !(1..=MOST_TRACKS).contains(&life.max_tracks) {
            return Err(Error::MaxTracks {
                value: life.max_tracks,
            });
        }
        let edge = compile_edge(life, spec.image_size)?;

        let last_seen = stages.iter().any(|s| {
            matches!(
                s.measure,
                Measure::Iou {
                    last_seen: true,
                    ..
                }
            )
        });
        // A span of `n` steps takes `n + 1` observations.
        let history = stages
            .iter()
            .filter_map(|s| s.prefer.map(|d| d.steps + 1))
            .chain(match motion {
                CompiledMotion::Average { steps } => Some(steps + 1),
                CompiledMotion::Stationary => Some(1),
                CompiledMotion::Kalman => None,
            })
            .chain((replay || last_seen || edge.is_some()).then_some(1))
            .max()
            .unwrap_or(0);
        let scaled = scores_scaled || stages.iter().any(|s| s.per_tenfold != 0.0);

        Ok(Self {
            scores: spec.scores,
            motion,
            noise,
            stages,
            lifecycle: life,
            same_class: spec.same_class,
            history,
            replay,
            last_seen,
            scaled,
            edge,
        })
    }
}

/// The motion model, the noise of its filter and whether it replays.
fn compile_motion(motion: Motion) -> Result<(CompiledMotion, Noise, bool), Error> {
    let none = Noise {
        q_pos: 0.0,
        q_vel: 0.0,
        r: 0.0,
        var_pos: 0.0,
        var_vel: 0.0,
    };
    Ok(match motion {
        Motion::ConstantVelocity(m) => {
            let variance = |name, value: f32, min: f32| {
                if (min..=LARGEST).contains(&value) {
                    Ok(value * value)
                } else {
                    Err(Error::Noise { name, value, min })
                }
            };
            let noise = Noise {
                q_pos: variance("position_noise", m.position_noise, 0.0)?,
                q_vel: variance("velocity_noise", m.velocity_noise, 0.0)?,
                r: variance(
                    "detection_noise",
                    m.detection_noise,
                    SMALLEST_DETECTION_NOISE,
                )?,
                var_pos: variance("start_position_noise", m.start_position_noise, 0.0)?,
                var_vel: variance("start_velocity_noise", m.start_velocity_noise, 0.0)?,
            };
            (CompiledMotion::Kalman, noise, m.replay_gaps)
        }
        Motion::AverageVelocity { steps } => {
            if !(1..=MOST_STEPS).contains(&steps) {
                return Err(Error::VelocitySteps { value: steps });
            }
            let steps = steps as usize;
            (CompiledMotion::Average { steps }, none, false)
        }
        Motion::Stationary => (CompiledMotion::Stationary, none, false),
    })
}

fn compile_edge(life: Lifecycle, image_size: Option<(f64, f64)>) -> Result<Option<Edge>, Error> {
    if !(0.0..0.5).contains(&life.edge_margin) {
        return Err(Error::EdgeMargin {
            value: life.edge_margin,
        });
    }
    if life.edge_unseen_s.is_nan() || life.edge_unseen_s < 0.0 {
        return Err(Error::EdgeUnseen {
            value: life.edge_unseen_s,
        });
    }
    if let Some((width, height)) = image_size {
        if ![width, height].iter().all(|&v| v > 0.0 && v.is_finite()) {
            return Err(Error::ImageSize { width, height });
        }
    }
    if life.edge_margin == 0.0 {
        return Ok(None);
    }
    let (width, height) = image_size.ok_or(Error::NoImageSize)?;
    Ok(Some(Edge {
        width,
        height,
        margin: life.edge_margin,
        unseen_s: life.edge_unseen_s,
    }))
}

/// The `Direction` of a stage, checked, or none. A stage has at most one.
fn compile_direction(
    stage: usize,
    prefer: &[Direction],
) -> Result<Option<pairs::Direction>, Error> {
    if prefer.len() > 1 {
        return Err(Error::Directions {
            stage,
            count: prefer.len(),
        });
    }
    match prefer.first() {
        None => Ok(None),
        Some(&Direction {
            per_radian,
            steps,
            min_shift,
        }) => {
            if !(0.0..=LARGEST_PER_RADIAN).contains(&per_radian) {
                return Err(Error::PerRadian {
                    stage,
                    value: per_radian,
                });
            }
            if !(1..=MOST_STEPS).contains(&steps) {
                return Err(Error::DirectionSteps {
                    stage,
                    value: steps,
                });
            }
            if !(0.0..=LARGEST_SHIFT).contains(&min_shift) {
                return Err(Error::DirectionShift {
                    stage,
                    value: min_shift,
                });
            }
            Ok(Some(pairs::Direction {
                per_radian,
                steps: steps as usize,
                min_shift,
            }))
        }
    }
}

fn compile(stage: usize, s: &Stage) -> Result<CompiledStage, Error> {
    if s.dets == 0 || s.dets & !(dets::STRONG | dets::WEAK) != 0 {
        return Err(Error::StageDets {
            stage,
            bits: s.dets,
        });
    }
    let all_states = states::TENTATIVE | states::CONFIRMED | states::LOST;
    if s.tracks == 0 || s.tracks & !all_states != 0 {
        return Err(Error::StageTracks {
            stage,
            bits: s.tracks,
        });
    }
    if !(0.0..1.0).contains(&s.min_similarity) {
        return Err(Error::MinSimilarity {
            stage,
            value: s.min_similarity,
        });
    }
    let (mut measure, mut measures, mut factors) = (Measure::Bbsi, 0, Vec::new());
    for &term in &s.similarity {
        match term {
            Term::Iou { buffer } | Term::IouLastSeen { buffer } => {
                if !(0.0..=LARGEST).contains(&buffer) {
                    return Err(Error::Buffer {
                        stage,
                        value: buffer,
                    });
                }
                let last_seen = matches!(term, Term::IouLastSeen { .. });
                measure = Measure::Iou { buffer, last_seen };
                measures += 1;
            }
            Term::Bbsi => {
                measure = Measure::Bbsi;
                measures += 1;
            }
            Term::Score => factors.push(Factor::Score),
        }
    }
    if measures != 1 {
        return Err(Error::SimilarityTerms {
            stage,
            count: measures,
        });
    }
    if matches!(measure, Measure::Bbsi) && s.min_similarity < BBSI_WITHOUT_OVERLAP {
        return Err(Error::BbsiMinimum {
            stage,
            value: s.min_similarity,
        });
    }
    let per_tenfold = s.min_similarity_per_tenfold;
    if !(-1.0..=1.0).contains(&per_tenfold) {
        return Err(Error::MinSimilarityStep {
            stage,
            value: per_tenfold,
        });
    }
    let prefer = compile_direction(stage, &s.prefer)?;
    Ok(CompiledStage {
        dets: s.dets,
        tracks: s.tracks,
        measure,
        factors,
        min_similarity: s.min_similarity,
        per_tenfold,
        prefer,
    })
}
