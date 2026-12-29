//! The config as plain data, and its checked, resolved form.

use tracky_core::filter::Noise;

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

/// A tracker config as plain data. [`Plan::new`] checks it.
#[derive(Clone, Debug)]
pub struct Spec {
    /// Which scores count as strong and weak.
    pub scores: ScoreLevels,
    /// Noise of the motion model.
    pub motion: Motion,
    /// Match stages, run in order. At least one.
    pub stages: Vec<Stage>,
    /// When tracks are confirmed and removed.
    pub lifecycle: Lifecycle,
    /// A track only matches detections of the class of its latest match.
    pub same_class: bool,
}

/// Score limits, each in 0 to 1. Every limit means "above".
#[derive(Clone, Copy, Debug)]
pub struct ScoreLevels {
    /// Above this a detection is strong.
    pub strong: f32,
    /// Above this it is weak, at or below it is ignored. At most `strong`.
    pub weak: f32,
    /// An unmatched strong detection above this starts a track.
    pub new_track: f32,
}

/// Standard deviations in box sizes (width for x and w, height for y and h),
/// each at most 1e6.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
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
}

/// One match stage.
#[derive(Clone, Debug)]
pub struct Stage {
    /// Which detections, as [`dets`] bits.
    pub dets: u8,
    /// Which tracks, as [`states`] bits, by their state when the frame began.
    pub tracks: u8,
    /// Terms that are multiplied. Exactly one must be an `IoU`.
    pub similarity: Vec<Term>,
    /// A pair must be above this, in `[0, 1)`.
    pub min_similarity: f32,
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
    /// Score of the detection.
    Score,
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
}

/// A checked [`Spec`] with everything resolved that does not depend on a frame.
#[derive(Clone, Debug)]
pub struct Plan {
    pub(crate) scores: ScoreLevels,
    pub(crate) noise: Noise,
    pub(crate) stages: Vec<CompiledStage>,
    pub(crate) lifecycle: Lifecycle,
    pub(crate) same_class: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledStage {
    pub(crate) dets: u8,
    pub(crate) tracks: u8,
    /// Buffer of the one `IoU` term, which finds the candidate pairs.
    pub(crate) buffer: f32,
    /// The other terms. Each is at most 1, so a pair whose `IoU` is not above
    /// `min_similarity` cannot pass, and is pruned before they are multiplied.
    pub(crate) factors: Vec<Factor>,
    pub(crate) min_similarity: f32,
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
        } = spec.scores;
        for (name, value) in [("strong", strong), ("weak", weak), ("new_track", new_track)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::ScoreLevel { name, value });
            }
        }
        if weak > strong {
            return Err(Error::ScoreOrder { weak, strong });
        }

        let m = spec.motion;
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

        if spec.stages.is_empty() {
            return Err(Error::NoStages);
        }
        let stages = spec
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

        Ok(Self {
            scores: spec.scores,
            noise,
            stages,
            lifecycle: life,
            same_class: spec.same_class,
        })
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
    let (mut buffer, mut ious, mut factors) = (0.0, 0, Vec::new());
    for &term in &s.similarity {
        match term {
            Term::Iou { buffer: b } => {
                if !(0.0..=LARGEST).contains(&b) {
                    return Err(Error::Buffer { stage, value: b });
                }
                buffer = b;
                ious += 1;
            }
            Term::Score => factors.push(Factor::Score),
        }
    }
    if ious != 1 {
        return Err(Error::IouTerms { stage, count: ious });
    }
    Ok(CompiledStage {
        dets: s.dets,
        tracks: s.tracks,
        buffer,
        factors,
        min_similarity: s.min_similarity,
    })
}
