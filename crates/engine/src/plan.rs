//! The config as plain data, and its checked, resolved form.

use tracky_core::appearance;
use tracky_core::filter::Noise;
use tracky_core::pairs;
use tracky_core::tracks::Affine;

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
    /// Lost at an image border while the camera was panning, kept for re-entry.
    pub const REENTRY: u8 = 8;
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
/// Largest `AppearanceFloor.max_distance`: a cosine distance, `1 - c` for `c` from -1 to 1.
const LARGEST_DISTANCE: f32 = 2.0;
/// Largest `AppearanceBonus.weight`, `Shape.weight` and `Mahalanobis.weight`.
const LARGEST_WEIGHT: f32 = 10.0;
/// Largest `AppearanceBonus.boost`: the gap between two cosines.
const LARGEST_BOOST: f32 = 2.0;
/// Largest `Confidence.weight`.
const LARGEST_CONFIDENCE: f32 = 1.0;
/// Largest absolute class ID accepted by the engine and its class groups.
const MOST_CLASS: i32 = 1 << 24;
/// Largest `confirm_hits` of a per-class override.
const MOST_HITS: u32 = 1_000_000;

/// Overrides of the tracker's settings for one class.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClassOverride {
    /// The class these overrides apply to.
    pub class_id: i32,
    /// Strong score level, 0 to 1.
    pub strong: Option<f32>,
    /// Weak score level, 0 to 1.
    pub weak: Option<f32>,
    /// New-track score level, 0 to 1.
    pub new_track: Option<f32>,
    /// Matches before confirmation, 1 to 1,000,000.
    pub confirm_hits: Option<u32>,
    /// Seconds a lost track stays unseen, finite and 0 or more.
    pub max_unseen_s: Option<f64>,
    /// Seconds a lost track near the edge stays unseen, finite and 0 or more.
    pub edge_unseen_s: Option<f64>,
    /// Seconds over which a lost track fades, finite and 0 or more.
    pub fade_s: Option<f64>,
    /// Lowest fading factor, 0 to 1.
    pub fade_to: Option<f32>,
    /// New-track suppression overlap, above 0 and at most 1.
    pub new_track_max_iou: Option<f32>,
}

/// The kind of box a tracker works with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Geometry {
    /// Axis-aligned boxes `[x1, y1, x2, y2]`.
    #[default]
    AxisAligned,
    /// Oriented boxes `[cx, cy, w, h, angle]`.
    Oriented,
}

/// A tracker config as plain data. [`Plan::new`] checks it.
#[derive(Clone, Debug)]
pub struct Spec {
    /// Which scores count as strong and weak.
    pub scores: ScoreLevels,
    /// The kind of box detections and tracks use.
    pub geometry: Geometry,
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
    /// The appearance memory. Needed if a stage uses appearance; ignored otherwise.
    pub memory: Option<Memory>,
    /// Overrides of settings for individual classes.
    pub per_class: Vec<ClassOverride>,
    /// Classes that may match across class IDs.
    pub class_groups: Vec<Vec<i32>>,
}

/// How each track keeps its appearance, a unit vector of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Memory {
    /// The weight of the old memory against a new embedding, 0 to 1.
    pub keep: f32,
    /// Whether the score of a strong detection changes the weight, as in Deep OC-SORT.
    /// The weight is then `keep` at the strong level and 1 at score 1 of `1 - keep`.
    pub by_score: bool,
    /// Seconds a stored appearance memory stays fresh. A detection overlapping a single
    /// track is embedded again once it is older than this. Finite, 0 or more.
    pub refresh_s: f64,
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            keep: 0.9,
            by_score: false,
            refresh_s: 1.0,
        }
    }
}

/// Pairs of similar appearance count at least as much as their similarity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppearanceFloor {
    /// Cosine distance below which the floor applies, 0 to 2.
    pub max_distance: f32,
    /// Similarity before fading above which the floor applies, 0 to 1.
    pub min_iou: f32,
}

/// Pairs of appearance that stands out have a bonus, as in Deep OC-SORT. A pair is lowered
/// by what it lacks to the largest bonus among the pairs of its track and its detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppearanceBonus {
    /// The constant part, 0 to 10.
    pub weight: f32,
    /// Largest gap that counts, 0 to 2.
    pub boost: f32,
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
    /// Scale the measurement variance of each match by its detection's score.
    pub noise_by_score: bool,
    /// Multiplier of `1 - score` in the measurement variance, above 0 and finite.
    pub noise_score_scale: f32,
    /// Lowest factor of the measurement variance, above 0 and finite.
    pub noise_score_floor: f32,
    /// Stop the width and height velocities of tracks missed on the previous frame.
    pub freeze_lost_size: bool,
}

/// One match stage.
#[derive(Clone, Debug)]
pub struct Stage {
    /// Which detections, as [`dets`] bits.
    pub dets: u8,
    /// Which tracks, as [`states`] bits, by their state when the frame began.
    pub tracks: u8,
    /// Terms that are multiplied. Exactly one must be an `IoU`, `BBSI` or
    /// `Appearance`. `HeightOverlap` can appear once with a spatial measure, and
    /// `Custom` factors lower the value by their factor in `0..=1`.
    pub similarity: Vec<Term>,
    /// A pair must be above this, in `[0, 1)`, and at least 1/3 with `BBSI`.
    pub min_similarity: f32,
    /// Added to `min_similarity` for every tenfold increase in the number of
    /// objects in the frame, -1 to 1.
    pub min_similarity_per_tenfold: f32,
    /// Changes which allowed pairs are chosen, never which are allowed. At most
    /// one.
    pub prefer: Vec<Direction>,
    /// Prefers detections whose score is close to the track's latest matched
    /// detection. Changes which allowed pairs are chosen, never which are allowed.
    pub confidence: Option<Confidence>,
    /// Raises pairs of similar appearance. Needs [`Spec::memory`].
    pub floor: Option<AppearanceFloor>,
    /// Raises pairs of appearance that stands out. Needs [`Spec::memory`].
    pub bonus: Option<AppearanceBonus>,
    /// Prefers pairs whose boxes have similar shapes.
    pub shape: Option<Shape>,
    /// Prefers pairs close in the Kalman filter's Mahalanobis distance. Needs
    /// [`Motion::ConstantVelocity`].
    pub mahalanobis: Option<Mahalanobis>,
}

/// Prefer a detection whose box has a similar width and height ratio to the track's box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// The cue of two boxes with the same width and height; 0 to 10.
    pub weight: f32,
}

/// Prefer a detection close to the track's predicted box relative to the filter's
/// position uncertainty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mahalanobis {
    /// The cue of a detection exactly at the predicted box; 0 to 10.
    pub weight: f32,
}

/// Prefer a detection whose score is close to the track's latest matched detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Confidence {
    /// How much a score difference of 1 lowers a pair; 0 to 1.
    pub weight: f32,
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
    /// Cosine similarity of the track's appearance memory and the detection's
    /// embedding, clamped to 0 to 1. A pair without a vector on either side never
    /// matches.
    Appearance,
    /// Vertical overlap of the two boxes, 0 to 1. A factor of a spatial stage.
    HeightOverlap,
    /// A custom similarity factor, indexing the caller's custom hook.
    Custom {
        /// Index passed back to the [`crate::CustomFactor`] hook.
        index: usize,
    },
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
    /// A new track is suppressed when its box overlaps a non-lost track more
    /// than this, in `(0, 1]`; 1 turns suppression off.
    pub new_track_max_iou: f32,
    /// Fixed capacity, 1 to 1,000,000.
    pub max_tracks: usize,
    /// A lost track whose last box has its centre within this fraction of the
    /// image from a side is removed by `edge_unseen_s` instead. In `[0, 0.5)`,
    /// 0 for no such rule.
    pub edge_margin: f64,
    /// `max_unseen_s` of those tracks.
    pub edge_unseen_s: f64,
    /// Seconds over which a lost track fades: its similarities count for
    /// `exp(-unseen_s / fade_s)` times, see `Fade` below. 0 turns fading off. Finite,
    /// 0 or more.
    pub fade_s: f64,
    /// The lowest factor of fading, 0 to 1.
    pub fade_to: f32,
    /// Seconds a lost track carried out of view by the camera stays unseen.
    /// Finite and 0 or more; 0 turns border re-entry off.
    /// It also needs `image_size`, and a camera matrix in `Engine::update`.
    pub reentry_unseen_s: f64,
    /// Fraction of the image width and height that counts as the border,
    /// in `[0, 0.5)`.
    pub reentry_margin: f64,
    /// Camera pan speed above which a border loss becomes a re-entry, in box
    /// heights per second. Finite and 0 or more.
    pub reentry_min_pan: f32,
    /// Time constant of the pan speed EMA, in seconds. Above 0 and finite.
    pub reentry_pan_tau_s: f32,
}

/// A checked [`Spec`] with everything resolved that does not depend on a frame.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)] // Independent switches.
pub struct Plan {
    pub(crate) scores: ScoreLevels,
    /// The kind of box the tracker works with.
    pub geometry: Geometry,
    pub(crate) motion: CompiledMotion,
    /// Noise of the Kalman filter, all 0 without one.
    pub(crate) noise: Noise,
    pub(crate) stages: Vec<CompiledStage>,
    pub(crate) lifecycle: Lifecycle,
    pub(crate) same_class: bool,
    /// The memory, if some stage uses appearance. Otherwise nothing is stored.
    pub(crate) memory: Option<Memory>,
    /// Observations to keep of each track, 0 if nothing reads them.
    pub(crate) history: usize,
    pub(crate) replay: bool,
    /// Whether some stage reads the last observed boxes.
    pub(crate) last_seen: bool,
    /// Whether some level depends on the number of objects.
    pub(crate) scaled: bool,
    pub(crate) edge: Option<Edge>,
    /// Fading of lost tracks.
    pub(crate) fade: FadeMode,
    /// Per-class overrides, or none when no class overrides a setting.
    pub(crate) per_class: Option<PerClass>,
    /// Class groups, or none when classes only match themselves.
    pub(crate) class_groups: Option<ClassGroups>,
    /// Whether new-track suppression can apply to any class.
    pub(crate) track_aware: bool,
    /// Whether any stage has a custom similarity factor.
    pub(crate) custom: bool,
    /// Whether matched detections scale their measurement variance by score.
    pub(crate) noise_by_score: bool,
    /// Multiplier of `1 - score` when `noise_by_score`.
    pub(crate) noise_score_scale: f32,
    /// Lowest factor of the measurement variance when `noise_by_score`.
    pub(crate) noise_score_floor: f32,
    /// Whether width and height velocities freeze while a track is lost.
    pub(crate) freeze_lost_size: bool,
    /// Border re-entry, if enabled with a known image size.
    pub(crate) reentry: Option<Reentry>,
}

/// The checked overrides of each class, sorted by class ID.
#[derive(Clone, Debug)]
pub(crate) struct PerClass {
    entries: Vec<CompiledOverride>,
}

/// One checked per-class override.
#[derive(Clone, Debug)]
pub(crate) struct CompiledOverride {
    pub(crate) class_id: i32,
    pub(crate) strong: Option<f32>,
    pub(crate) weak: Option<f32>,
    pub(crate) new_track: Option<f32>,
    pub(crate) confirm_hits: Option<u32>,
    pub(crate) max_unseen_s: Option<f64>,
    pub(crate) edge_unseen_s: Option<f64>,
    pub(crate) new_track_max_iou: Option<f32>,
}

impl PerClass {
    fn find(&self, class_id: i32) -> Option<&CompiledOverride> {
        self.entries
            .binary_search_by_key(&class_id, |entry| entry.class_id)
            .ok()
            .map(|i| &self.entries[i])
    }
}

/// Class IDs in groups and their group numbers, sorted by class ID.
#[derive(Clone, Debug)]
pub(crate) struct ClassGroups {
    entries: Vec<(i32, u32)>,
}

impl ClassGroups {
    /// The key of a class: its group's key, or the class itself when ungrouped.
    pub(crate) fn key(&self, class_id: i32) -> u64 {
        match self.entries.binary_search_by_key(&class_id, |&(id, _)| id) {
            Ok(i) => (1_u64 << 32) | u64::from(self.entries[i].1),
            Err(_) => u64::from(class_id as u32),
        }
    }
}

/// Fading of lost tracks, uniform or chosen per class.
#[derive(Clone, Debug)]
pub(crate) enum FadeMode {
    /// Fading is off.
    Off,
    /// Every class fades alike.
    Uniform(Fade),
    /// Classes with an override fade as set, and the rest use the default.
    PerClass(FadeTable),
}

/// Effective fading of each overridden class and the default.
#[derive(Clone, Debug)]
pub(crate) struct FadeTable {
    default: Option<Fade>,
    entries: Vec<(i32, Option<Fade>)>,
}

impl FadeMode {
    /// Whether any class fades at all.
    pub(crate) fn any(&self) -> bool {
        match self {
            Self::Off => false,
            Self::Uniform(_) => true,
            Self::PerClass(table) => {
                table.default.is_some() || table.entries.iter().any(|(_, fade)| fade.is_some())
            }
        }
    }

    /// The fading of a track of `class_id`, or none if that class does not fade.
    pub(crate) fn for_class(&self, class_id: i32) -> Option<Fade> {
        match self {
            Self::Off => None,
            Self::Uniform(fade) => Some(*fade),
            Self::PerClass(table) => {
                match table.entries.binary_search_by_key(&class_id, |&(id, _)| id) {
                    Ok(i) => table.entries[i].1,
                    Err(_) => table.default,
                }
            }
        }
    }
}

/// Lost tracks count for less the longer they are unseen, but never for less than
/// `to`. See `docs/decisions/0006-tracky-preset.md`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fade {
    seconds: f64,
    to: f32,
}

impl Fade {
    /// The factor of a lost track unseen for `unseen_s`, from `to` up to 1. Computed in
    /// f64 and rounded to f32 once, so the reference can do the same.
    pub(crate) fn factor(self, unseen_s: f64) -> f32 {
        (-unseen_s / self.seconds).exp().max(f64::from(self.to)) as f32
    }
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

/// Border re-entry, resolved for an image of a known size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reentry {
    width: f64,
    height: f64,
    margin: f64,
    /// Seconds a track flagged away stays unseen.
    pub(crate) unseen_s: f64,
    /// Lowest pan speed, in box heights per second, that marks a border loss.
    pub(crate) min_pan: f32,
    /// Time constant of the pan speed EMA, in seconds.
    pub(crate) tau_s: f32,
}

impl Reentry {
    /// How far `camera` moves the centre of the image, in pixels. Its translation is the
    /// shift of the top left corner, which is large for a zoom or a roll about the centre
    /// although the camera does not pan.
    pub(crate) fn shift(&self, camera: &Affine) -> (f32, f32) {
        let (x, y) = (0.5 * self.width, 0.5 * self.height);
        let dx = (camera.a - 1.0) * x + camera.b * y + camera.tx;
        let dy = camera.c * x + (camera.d - 1.0) * y + camera.ty;
        (dx as f32, dy as f32)
    }

    /// Whether the box `[x1, y1, x2, y2]` crosses the outer border of the image.
    pub(crate) fn outside(&self, bbox: [f32; 4]) -> bool {
        let [x1, y1, x2, y2] = bbox.map(f64::from);
        let side = self.margin * self.width;
        let top = self.margin * self.height;
        x1 < side || x2 > self.width - side || y1 < top || y2 > self.height - top
    }
}

/// The part of the image where lost tracks have their own time limit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Edge {
    width: f64,
    height: f64,
    margin: f64,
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
    /// The one `IoU`, `BBSI` or `Appearance` term.
    pub(crate) measure: Measure,
    /// The other terms. Each is at most 1, so a pair that is not above
    /// `min_similarity` without them cannot pass, and they only lower it.
    pub(crate) factors: Vec<Factor>,
    pub(crate) min_similarity: f32,
    pub(crate) per_tenfold: f32,
    pub(crate) prefer: Option<pairs::Direction>,
    pub(crate) confidence: Option<Confidence>,
    pub(crate) floor: Option<appearance::Floor>,
    pub(crate) bonus: Option<appearance::Bonus>,
    pub(crate) shape: Option<Shape>,
    pub(crate) mahalanobis: Option<Mahalanobis>,
}

/// The term that finds the candidate pairs and gives their value.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Measure {
    Iou { buffer: f32, last_seen: bool },
    Bbsi,
    Appearance,
}

impl Measure {
    /// Whether lost tracks fade for a stage with this measure. Only spatial measures
    /// do: an appearance match is not tied to a position and must not become less
    /// likely as a track stays unseen.
    #[allow(clippy::trivially_copy_pass_by_ref)] // Kept by value in the design; cheap either way.
    pub(crate) fn fades(&self) -> bool {
        !matches!(self, Measure::Appearance)
    }
}

impl CompiledStage {
    /// The lowest minimum this stage may be given.
    pub(crate) fn lowest_minimum(&self) -> f32 {
        match self.measure {
            Measure::Iou { .. } | Measure::Appearance => 0.0,
            Measure::Bbsi => BBSI_WITHOUT_OVERLAP,
        }
    }
}

/// A term that only rescales candidate pairs.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Factor {
    Score,
    HeightOverlap,
    Custom { index: usize },
}

impl Plan {
    /// Check `spec` and resolve it.
    ///
    /// # Errors
    ///
    /// The first value that the engine could not work with.
    #[allow(clippy::too_many_lines)] // The checks are read in order, one value each.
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

        let (noise_by_score, noise_score_scale, noise_score_floor, freeze_lost_size) =
            match spec.motion {
                Motion::ConstantVelocity(m) => {
                    if !(m.noise_score_scale.is_finite() && m.noise_score_scale > 0.0) {
                        return Err(Error::NoiseScoreScale {
                            value: m.noise_score_scale,
                        });
                    }
                    if !(m.noise_score_floor.is_finite() && m.noise_score_floor > 0.0) {
                        return Err(Error::NoiseScoreFloor {
                            value: m.noise_score_floor,
                        });
                    }
                    (
                        m.noise_by_score,
                        m.noise_score_scale,
                        m.noise_score_floor,
                        m.freeze_lost_size,
                    )
                }
                Motion::AverageVelocity { .. } | Motion::Stationary => (false, 2.5, 0.25, false),
            };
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
        if let Some(stage) = stages
            .iter()
            .position(|s| s.mahalanobis.is_some())
            .filter(|_| !matches!(motion, CompiledMotion::Kalman))
        {
            return Err(Error::MahalanobisMotion { stage });
        }

        let life = spec.lifecycle;
        if life.confirm_hits == 0 {
            return Err(Error::ConfirmHits);
        }
        if life.max_unseen_s.is_nan() || life.max_unseen_s < 0.0 {
            return Err(Error::MaxUnseen {
                value: life.max_unseen_s,
            });
        }
        if !(life.new_track_max_iou > 0.0 && life.new_track_max_iou <= 1.0) {
            return Err(Error::NewTrackMaxIou {
                value: life.new_track_max_iou,
            });
        }
        if !(1..=MOST_TRACKS).contains(&life.max_tracks) {
            return Err(Error::MaxTracks {
                value: life.max_tracks,
            });
        }
        let edge = compile_edge(life, spec.image_size)?;
        if !(life.reentry_unseen_s.is_finite() && life.reentry_unseen_s >= 0.0) {
            return Err(Error::ReentryUnseen {
                value: life.reentry_unseen_s,
            });
        }
        if !(life.reentry_margin.is_finite() && (0.0..0.5).contains(&life.reentry_margin)) {
            return Err(Error::ReentryMargin {
                value: life.reentry_margin,
            });
        }
        if !(life.reentry_min_pan.is_finite() && life.reentry_min_pan >= 0.0) {
            return Err(Error::ReentryMinPan {
                value: life.reentry_min_pan,
            });
        }
        if !(life.reentry_pan_tau_s.is_finite() && life.reentry_pan_tau_s > 0.0) {
            return Err(Error::ReentryPanTau {
                value: life.reentry_pan_tau_s,
            });
        }
        let reentry = compile_reentry(life, spec.image_size);
        let global_fade = compile_fade(life)?;
        let (per_class, fade) = compile_overrides(spec, global_fade, scores_scaled)?;
        let class_groups = compile_class_groups(spec)?;
        let track_aware = life.new_track_max_iou < 1.0
            || per_class.as_ref().is_some_and(|classes| {
                classes
                    .entries
                    .iter()
                    .any(|entry| entry.new_track_max_iou.is_some_and(|value| value < 1.0))
            });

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
        let uses_appearance = stages.iter().any(|s| {
            matches!(s.measure, Measure::Appearance) || s.floor.is_some() || s.bonus.is_some()
        });
        let custom = stages
            .iter()
            .any(|s| s.factors.iter().any(|f| matches!(f, Factor::Custom { .. })));
        if let Some(memory) = spec.memory {
            if !(0.0..=1.0).contains(&memory.keep) {
                return Err(Error::Keep { value: memory.keep });
            }
            if !(memory.refresh_s.is_finite() && memory.refresh_s >= 0.0) {
                return Err(Error::RefreshSeconds {
                    value: memory.refresh_s,
                });
            }
        }
        let memory = match (uses_appearance, spec.memory) {
            (false, _) => None,
            (true, Some(memory)) => Some(memory),
            (true, None) => return Err(Error::NoMemory),
        };

        Ok(Self {
            scores: spec.scores,
            geometry: spec.geometry,
            motion,
            noise,
            stages,
            lifecycle: life,
            same_class: spec.same_class,
            memory,
            history,
            replay,
            last_seen,
            scaled,
            edge,
            fade,
            per_class,
            class_groups,
            track_aware,
            custom,
            noise_by_score,
            noise_score_scale,
            noise_score_floor,
            freeze_lost_size,
            reentry,
        })
    }

    /// The override of `class_id`, if it has one.
    pub(crate) fn class_override(&self, class_id: i32) -> Option<&CompiledOverride> {
        self.per_class.as_ref()?.find(class_id)
    }

    /// Matches before a track of `class_id` is confirmed.
    pub(crate) fn confirm_hits_for(&self, class_id: i32) -> u32 {
        self.class_override(class_id)
            .and_then(|entry| entry.confirm_hits)
            .unwrap_or(self.lifecycle.confirm_hits)
    }

    /// Seconds a lost track of `class_id` stays unseen.
    pub(crate) fn max_unseen_for(&self, class_id: i32) -> f64 {
        self.class_override(class_id)
            .and_then(|entry| entry.max_unseen_s)
            .unwrap_or(self.lifecycle.max_unseen_s)
    }

    /// Seconds a lost track of `class_id` near the edge stays unseen.
    pub(crate) fn edge_unseen_for(&self, class_id: i32) -> f64 {
        self.class_override(class_id)
            .and_then(|entry| entry.edge_unseen_s)
            .unwrap_or(self.lifecycle.edge_unseen_s)
    }

    /// The overlap above which a new track of `class_id` is suppressed.
    pub(crate) fn new_track_max_iou_for(&self, class_id: i32) -> f32 {
        self.class_override(class_id)
            .and_then(|entry| entry.new_track_max_iou)
            .unwrap_or(self.lifecycle.new_track_max_iou)
    }
}

/// Check and compile the per-class overrides, and resolve fading.
#[allow(clippy::too_many_lines)] // The checks are read in order, one value each.
fn compile_overrides(
    spec: &Spec,
    global_fade: Option<Fade>,
    scores_scaled: bool,
) -> Result<(Option<PerClass>, FadeMode), Error> {
    let life = spec.lifecycle;
    let mut entries = Vec::with_capacity(spec.per_class.len());
    let mut fade_entries: Vec<(i32, Option<Fade>)> = Vec::new();
    for ov in &spec.per_class {
        let class_id = ov.class_id;
        if !(-MOST_CLASS..=MOST_CLASS).contains(&class_id) {
            return Err(Error::ClassId { value: class_id });
        }
        if ov.strong.is_none()
            && ov.weak.is_none()
            && ov.new_track.is_none()
            && ov.confirm_hits.is_none()
            && ov.max_unseen_s.is_none()
            && ov.edge_unseen_s.is_none()
            && ov.fade_s.is_none()
            && ov.fade_to.is_none()
            && ov.new_track_max_iou.is_none()
        {
            return Err(Error::ClassOverrideEmpty { class_id });
        }
        for (name, value) in [
            ("strong", ov.strong),
            ("weak", ov.weak),
            ("new_track", ov.new_track),
        ] {
            if let Some(value) = value {
                if !(0.0..=1.0).contains(&value) {
                    return Err(Error::ClassOverrideScoreLevel {
                        class_id,
                        name,
                        value,
                    });
                }
            }
        }
        if let Some(value) = ov.confirm_hits {
            if !(1..=MOST_HITS).contains(&value) {
                return Err(Error::ClassOverrideConfirmHits { class_id, value });
            }
        }
        if let Some(value) = ov.max_unseen_s {
            if !(value.is_finite() && value >= 0.0) {
                return Err(Error::ClassOverrideMaxUnseen { class_id, value });
            }
        }
        if let Some(value) = ov.edge_unseen_s {
            if !(value.is_finite() && value >= 0.0) {
                return Err(Error::ClassOverrideEdgeUnseen { class_id, value });
            }
        }
        if let Some(value) = ov.fade_s {
            if !(value.is_finite() && value >= 0.0) {
                return Err(Error::ClassOverrideFadeSeconds { class_id, value });
            }
        }
        if let Some(value) = ov.fade_to {
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::ClassOverrideFadeTo { class_id, value });
            }
        }
        if let Some(value) = ov.new_track_max_iou {
            if !(value > 0.0 && value <= 1.0) {
                return Err(Error::ClassOverrideNewTrackMaxIou { class_id, value });
            }
        }
        let weak = ov.weak.unwrap_or(spec.scores.weak);
        let strong = ov.strong.unwrap_or(spec.scores.strong);
        if weak > strong {
            return Err(Error::ClassScoreOrder {
                class_id,
                weak,
                strong,
            });
        }
        let new_track = ov.new_track.unwrap_or(spec.scores.new_track);
        if !scores_scaled && new_track < strong {
            return Err(Error::ClassNewTrackOrder {
                class_id,
                new_track,
                strong,
            });
        }
        if ov.fade_s.is_some() || ov.fade_to.is_some() {
            let fade_s = ov.fade_s.unwrap_or(life.fade_s);
            let fade_to = ov.fade_to.unwrap_or(life.fade_to);
            fade_entries.push((
                class_id,
                (fade_s > 0.0).then_some(Fade {
                    seconds: fade_s,
                    to: fade_to,
                }),
            ));
        }
        entries.push(CompiledOverride {
            class_id,
            strong: ov.strong,
            weak: ov.weak,
            new_track: ov.new_track,
            confirm_hits: ov.confirm_hits,
            max_unseen_s: ov.max_unseen_s,
            edge_unseen_s: ov.edge_unseen_s,
            new_track_max_iou: ov.new_track_max_iou,
        });
    }
    entries.sort_by_key(|entry| entry.class_id);
    for pair in entries.windows(2) {
        if pair[0].class_id == pair[1].class_id {
            return Err(Error::ClassOverrideDuplicate {
                class_id: pair[0].class_id,
            });
        }
    }
    fade_entries.sort_by_key(|&(class_id, _)| class_id);
    let fade = if fade_entries.is_empty() {
        match global_fade {
            Some(fade) => FadeMode::Uniform(fade),
            None => FadeMode::Off,
        }
    } else {
        FadeMode::PerClass(FadeTable {
            default: global_fade,
            entries: fade_entries,
        })
    };
    let per_class = (!entries.is_empty()).then_some(PerClass { entries });
    Ok((per_class, fade))
}

/// Check and compile the class groups.
fn compile_class_groups(spec: &Spec) -> Result<Option<ClassGroups>, Error> {
    if spec.class_groups.is_empty() {
        return Ok(None);
    }
    if !spec.same_class {
        return Err(Error::ClassGroupsSameClass);
    }
    let mut groups = Vec::with_capacity(spec.class_groups.len());
    let mut seen = std::collections::HashMap::new();
    for (number, group) in spec.class_groups.iter().enumerate() {
        if group.len() < 2 {
            return Err(Error::ClassGroupSize {
                group: number,
                len: group.len(),
            });
        }
        let mut ids = group.clone();
        for &class_id in &ids {
            if !(-MOST_CLASS..=MOST_CLASS).contains(&class_id) {
                return Err(Error::ClassGroupId {
                    group: number,
                    value: class_id,
                });
            }
        }
        ids.sort_unstable();
        for pair in ids.windows(2) {
            if pair[0] == pair[1] {
                return Err(Error::ClassGroupDuplicate {
                    group: number,
                    class_id: pair[0],
                });
            }
        }
        for &class_id in &ids {
            if seen.insert(class_id, number).is_some() {
                return Err(Error::ClassGroupOverlap { class_id });
            }
        }
        groups.push(ids);
    }
    groups.sort_by_key(|group| group[0]);
    let mut entries = Vec::new();
    for (number, group) in groups.into_iter().enumerate() {
        let index = u32::try_from(number).expect("fewer groups than u32");
        for class_id in group {
            entries.push((class_id, index));
        }
    }
    entries.sort_by_key(|&(class_id, _)| class_id);
    Ok(Some(ClassGroups { entries }))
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
    }))
}

/// Border re-entry, or none when it is off or the image size is unknown.
fn compile_reentry(life: Lifecycle, image_size: Option<(f64, f64)>) -> Option<Reentry> {
    if life.reentry_unseen_s <= 0.0 {
        return None;
    }
    let (width, height) = image_size?;
    Some(Reentry {
        width,
        height,
        margin: life.reentry_margin,
        unseen_s: life.reentry_unseen_s,
        min_pan: life.reentry_min_pan,
        tau_s: life.reentry_pan_tau_s,
    })
}

/// The fading of lost tracks, checked, or none when `fade_s` is 0.
fn compile_fade(life: Lifecycle) -> Result<Option<Fade>, Error> {
    if !(life.fade_s.is_finite() && life.fade_s >= 0.0) {
        return Err(Error::FadeSeconds { value: life.fade_s });
    }
    if !(0.0..=1.0).contains(&life.fade_to) {
        return Err(Error::FadeTo {
            value: life.fade_to,
        });
    }
    Ok((life.fade_s > 0.0).then_some(Fade {
        seconds: life.fade_s,
        to: life.fade_to,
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

#[allow(clippy::too_many_lines)] // The checks are read in order, one value each.
fn compile(stage: usize, s: &Stage) -> Result<CompiledStage, Error> {
    if s.dets == 0 || s.dets & !(dets::STRONG | dets::WEAK) != 0 {
        return Err(Error::StageDets {
            stage,
            bits: s.dets,
        });
    }
    let all_states = states::TENTATIVE | states::CONFIRMED | states::LOST | states::REENTRY;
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
    let mut height_overlaps = 0;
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
            Term::Appearance => {
                measure = Measure::Appearance;
                measures += 1;
            }
            Term::HeightOverlap => {
                height_overlaps += 1;
                factors.push(Factor::HeightOverlap);
            }
            Term::Score => factors.push(Factor::Score),
            Term::Custom { index } => factors.push(Factor::Custom { index }),
        }
    }
    if measures != 1 {
        return Err(Error::SimilarityTerms {
            stage,
            count: measures,
        });
    }
    if matches!(measure, Measure::Appearance) && height_overlaps > 0 {
        return Err(Error::HeightOverlapAppearance { stage });
    }
    if height_overlaps > 1 {
        return Err(Error::HeightOverlapDuplicate { stage });
    }
    if matches!(measure, Measure::Bbsi) && s.min_similarity < BBSI_WITHOUT_OVERLAP {
        return Err(Error::BbsiMinimum {
            stage,
            value: s.min_similarity,
        });
    }
    if matches!(measure, Measure::Appearance) && (s.floor.is_some() || s.bonus.is_some()) {
        return Err(Error::AppearancePreference { stage });
    }
    let per_tenfold = s.min_similarity_per_tenfold;
    if !(-1.0..=1.0).contains(&per_tenfold) {
        return Err(Error::MinSimilarityStep {
            stage,
            value: per_tenfold,
        });
    }
    let prefer = compile_direction(stage, &s.prefer)?;
    let confidence = s
        .confidence
        .map(|c| compile_confidence(stage, c))
        .transpose()?;
    let floor = s.floor.map(|f| compile_floor(stage, f)).transpose()?;
    let bonus = s.bonus.map(|b| compile_bonus(stage, b)).transpose()?;
    let shape = s
        .shape
        .map(|shape| compile_shape(stage, shape))
        .transpose()?;
    let mahalanobis = s
        .mahalanobis
        .map(|mahalanobis| compile_mahalanobis(stage, mahalanobis))
        .transpose()?;
    Ok(CompiledStage {
        dets: s.dets,
        tracks: s.tracks,
        measure,
        factors,
        min_similarity: s.min_similarity,
        per_tenfold,
        prefer,
        confidence,
        floor,
        bonus,
        shape,
        mahalanobis,
    })
}

/// The shape preference of a stage, checked.
fn compile_shape(stage: usize, shape: Shape) -> Result<Shape, Error> {
    if !(0.0..=LARGEST_WEIGHT).contains(&shape.weight) {
        return Err(Error::ShapeWeight {
            stage,
            value: shape.weight,
        });
    }
    Ok(shape)
}

/// The Mahalanobis preference of a stage, checked.
fn compile_mahalanobis(stage: usize, mahalanobis: Mahalanobis) -> Result<Mahalanobis, Error> {
    if !(0.0..=LARGEST_WEIGHT).contains(&mahalanobis.weight) {
        return Err(Error::MahalanobisWeight {
            stage,
            value: mahalanobis.weight,
        });
    }
    Ok(mahalanobis)
}

/// The confidence preference of a stage, checked.
fn compile_confidence(stage: usize, confidence: Confidence) -> Result<Confidence, Error> {
    if !(0.0..=LARGEST_CONFIDENCE).contains(&confidence.weight) {
        return Err(Error::ConfidenceWeight {
            stage,
            value: confidence.weight,
        });
    }
    Ok(confidence)
}

/// The appearance floor of a stage, checked.
fn compile_floor(stage: usize, floor: AppearanceFloor) -> Result<appearance::Floor, Error> {
    if !(0.0..=LARGEST_DISTANCE).contains(&floor.max_distance) {
        return Err(Error::FloorDistance {
            stage,
            value: floor.max_distance,
        });
    }
    if !(0.0..1.0).contains(&floor.min_iou) {
        return Err(Error::FloorIou {
            stage,
            value: floor.min_iou,
        });
    }
    Ok(appearance::Floor {
        max_distance: floor.max_distance,
        min_iou: floor.min_iou,
    })
}

/// The appearance bonus of a stage, checked.
fn compile_bonus(stage: usize, bonus: AppearanceBonus) -> Result<appearance::Bonus, Error> {
    if !(0.0..=LARGEST_WEIGHT).contains(&bonus.weight) {
        return Err(Error::BonusWeight {
            stage,
            value: bonus.weight,
        });
    }
    if !(0.0..=LARGEST_BOOST).contains(&bonus.boost) {
        return Err(Error::BonusBoost {
            stage,
            value: bonus.boost,
        });
    }
    Ok(appearance::Bonus {
        weight: bonus.weight,
        boost: bonus.boost,
    })
}

#[cfg(test)]
mod tests {
    use super::Fade;

    #[test]
    fn factor_after_one_frame_after_a_second_and_far_beyond() {
        // With the floor at 0, the exponential itself: e^-0.1 after one frame at 10 per second,
        // e^-1 after one second.
        let fade = Fade {
            seconds: 1.0,
            to: 0.0,
        };
        assert!((fade.factor(0.0) - 1.0).abs() < 1e-7);
        assert!((fade.factor(0.1) - 0.904_837_4).abs() < 1e-6);
        assert!((fade.factor(1.0) - 0.367_879_4).abs() < 1e-6);
        // With the floor at 0.5, a second is already at the floor and far beyond stays there.
        let floored = Fade {
            seconds: 1.0,
            to: 0.5,
        };
        assert!((floored.factor(0.1) - 0.904_837_4).abs() < 1e-6);
        assert_eq!(floored.factor(1.0), 0.5);
        assert_eq!(floored.factor(1e9), 0.5);
    }
}
