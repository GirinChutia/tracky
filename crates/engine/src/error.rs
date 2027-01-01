//! Everything the engine can refuse.

use std::fmt;

/// Largest number of numbers per embedding row, as in the input.
const MOST_WIDTH: usize = crate::input::MOST_WIDTH;

/// A rejected config value or a rejected frame. A rejected frame changes
/// nothing.
///
/// `stage` counts from 0, `row` is a row of the input.
#[derive(Clone, Debug, PartialEq)]
#[allow(missing_docs)] // The variant docs and `Display` say what the fields are.
pub enum Error {
    /// A score level outside 0 to 1.
    ScoreLevel { name: &'static str, value: f32 },
    /// The weak level is above the strong level.
    ScoreOrder { weak: f32, strong: f32 },
    /// A score step per tenfold outside -1 to 1.
    ScoreStep { name: &'static str, value: f32 },
    /// The new track level is below the strong level, and neither has a step.
    NewTrackOrder { new_track: f32, strong: f32 },
    /// `AverageVelocity.steps` outside its range.
    VelocitySteps { value: u32 },
    /// A motion noise value outside its range.
    Noise {
        name: &'static str,
        value: f32,
        min: f32,
    },
    /// There is no match stage.
    NoStages,
    /// A stage takes no detections, or unknown kinds.
    StageDets { stage: usize, bits: u8 },
    /// A stage takes no tracks, or unknown states.
    StageTracks { stage: usize, bits: u8 },
    /// A similarity without exactly one `IoU`, `BBSI` or `Appearance` term.
    SimilarityTerms { stage: usize, count: usize },
    /// A minimum similarity below 1/3 with `BBSI`.
    BbsiMinimum { stage: usize, value: f32 },
    /// `HeightOverlap` combined with `Appearance`.
    HeightOverlapAppearance { stage: usize },
    /// More than one `HeightOverlap` in one stage.
    HeightOverlapDuplicate { stage: usize },
    /// `Confidence.weight` outside its range.
    ConfidenceWeight { stage: usize, value: f32 },
    /// `Shape.weight` outside its range.
    ShapeWeight { stage: usize, value: f32 },
    /// `Mahalanobis.weight` outside its range.
    MahalanobisWeight { stage: usize, value: f32 },
    /// `Mahalanobis` used without `ConstantVelocity` motion.
    MahalanobisMotion { stage: usize },
    /// A step of the minimum similarity outside -1 to 1.
    MinSimilarityStep { stage: usize, value: f32 },
    /// More than one `Direction`.
    Directions { stage: usize, count: usize },
    /// `Direction.per_radian` outside its range.
    PerRadian { stage: usize, value: f32 },
    /// `Direction.steps` outside its range.
    DirectionSteps { stage: usize, value: u32 },
    /// `Direction.min_shift` outside its range.
    DirectionShift { stage: usize, value: f32 },
    /// An `IoU` buffer that is negative, not finite or too large.
    Buffer { stage: usize, value: f32 },
    /// A minimum similarity outside `[0, 1)`.
    MinSimilarity { stage: usize, value: f32 },
    /// `confirm_hits` is 0.
    ConfirmHits,
    /// `max_unseen_s` is negative or not a number.
    MaxUnseen { value: f64 },
    /// `new_track_max_iou` is not above 0 or at most 1.
    NewTrackMaxIou { value: f32 },
    /// `max_tracks` outside its range.
    MaxTracks { value: usize },
    /// `edge_margin` outside `[0, 0.5)`.
    EdgeMargin { value: f64 },
    /// `edge_unseen_s` is negative or not a number.
    EdgeUnseen { value: f64 },
    /// `fade_s` is negative, infinite or not a number.
    FadeSeconds { value: f64 },
    /// `fade_to` outside 0 to 1.
    FadeTo { value: f32 },
    /// `noise_score_scale` not above 0 or not finite.
    NoiseScoreScale { value: f32 },
    /// `noise_score_floor` not above 0 or not finite.
    NoiseScoreFloor { value: f32 },
    /// `reentry_unseen_s` is negative, infinite or not a number.
    ReentryUnseen { value: f64 },
    /// `reentry_margin` outside `[0, 0.5)`.
    ReentryMargin { value: f64 },
    /// `reentry_min_pan` is negative, infinite or not a number.
    ReentryMinPan { value: f32 },
    /// `reentry_pan_tau_s` is not above 0 or not finite.
    ReentryPanTau { value: f32 },
    /// A width or height of the image that is not positive and finite.
    ImageSize { width: f64, height: f64 },
    /// An edge margin without the size of the image.
    NoImageSize,
    /// Output states that cannot be asked for.
    Include { bits: u8 },
    /// The input is not a whole number of rows of 6, or has too many rows.
    Shape { values: usize },
    /// The input is not a whole number of rows of 7, or has too many rows.
    ShapeOriented { values: usize },
    /// The timestamp is infinite or not a number.
    TimeNotFinite { time: f64 },
    /// The timestamp does not move forward.
    TimeNotAfter { time: f64, previous: f64 },
    /// `camera` is not a `[2, 3]` array. `ndim` counts its dimensions and `dims`
    /// holds its first two sizes, 0 where there are none.
    CameraShape { ndim: usize, dims: [usize; 2] },
    /// The values of `camera` do not hold the six numbers of a `[2, 3]` matrix.
    CameraLength { len: usize },
    /// A value of `camera` is not finite.
    CameraValue { value: f64 },
    /// `a * d - b * c` of `camera` is not above 0: the image would be mirrored or
    /// flattened.
    CameraDeterminant { value: f64 },
    /// A stretch of `camera` outside its range. `axis` is `"x"` or `"y"`.
    CameraStretch { axis: &'static str, value: f64 },
    /// `tx` or `ty` of `camera` beyond its range.
    CameraShift { name: &'static str, value: f64 },
    /// The matrices of skipped frames since the last tracked frame, multiplied
    /// together, leave their range.
    CameraCombined,
    /// `Memory.keep` outside 0 to 1.
    Keep { value: f32 },
    /// `Memory.refresh_s` is negative, infinite or not a number.
    RefreshSeconds { value: f64 },
    /// A stage uses appearance but no `Memory` was given.
    NoMemory,
    /// The embedder failed.
    Embedder { message: String },
    /// `AppearanceFloor.max_distance` outside its range.
    FloorDistance { stage: usize, value: f32 },
    /// `AppearanceFloor.min_iou` outside its range.
    FloorIou { stage: usize, value: f32 },
    /// `AppearanceBonus.weight` outside its range.
    BonusWeight { stage: usize, value: f32 },
    /// `AppearanceBonus.boost` outside its range.
    BonusBoost { stage: usize, value: f32 },
    /// An `Appearance` stage with an `AppearanceFloor` or `AppearanceBonus`.
    AppearancePreference { stage: usize },
    /// Embeddings given to a config that uses none.
    EmbeddingsUnused,
    /// No embeddings given to a config that uses them.
    EmbeddingsMissing,
    /// The embeddings do not hold `rows * dim` numbers.
    EmbeddingRows { rows: usize, values: usize },
    /// The number of numbers per embedding row outside its range.
    EmbeddingWidth { value: usize },
    /// A later frame with another width, before `reset`.
    EmbeddingWidthChanged { expected: usize, got: usize },
    /// An embedding value that is not finite.
    EmbeddingValue { row: usize, value: f32 },
    /// A box with a non-finite or huge coordinate, or without positive size.
    InvalidBox { row: usize, values: [f32; 4] },
    /// An oriented box with a non-finite or huge coordinate, or without positive size.
    InvalidOrientedBox { row: usize, values: [f32; 5] },
    /// A score outside 0 to 1.
    InvalidScore { row: usize, score: f32 },
    /// A class that is not a whole number, or beyond 2^24.
    InvalidClass { row: usize, class: f32 },
    /// A per-class override has a class ID outside the allowed range.
    ClassId { value: i32 },
    /// A per-class override for this class appears more than once.
    ClassOverrideDuplicate { class_id: i32 },
    /// A per-class override sets no field at all.
    ClassOverrideEmpty { class_id: i32 },
    /// A score level of a per-class override is outside 0 to 1.
    ClassOverrideScoreLevel {
        class_id: i32,
        name: &'static str,
        value: f32,
    },
    /// `confirm_hits` of a per-class override is outside its range.
    ClassOverrideConfirmHits { class_id: i32, value: u32 },
    /// `max_unseen_s` of a per-class override is negative or not a number.
    ClassOverrideMaxUnseen { class_id: i32, value: f64 },
    /// `edge_unseen_s` of a per-class override is negative or not a number.
    ClassOverrideEdgeUnseen { class_id: i32, value: f64 },
    /// `fade_s` of a per-class override is negative, infinite or not a number.
    ClassOverrideFadeSeconds { class_id: i32, value: f64 },
    /// `fade_to` of a per-class override is outside 0 to 1.
    ClassOverrideFadeTo { class_id: i32, value: f32 },
    /// `new_track_max_iou` of a per-class override is not above 0 or at most 1.
    ClassOverrideNewTrackMaxIou { class_id: i32, value: f32 },
    /// The effective weak level of a class is above its effective strong level.
    ClassScoreOrder {
        class_id: i32,
        weak: f32,
        strong: f32,
    },
    /// The effective new-track level of a class is below its strong level, and
    /// neither strict score has a step.
    ClassNewTrackOrder {
        class_id: i32,
        new_track: f32,
        strong: f32,
    },
    /// A class ID in a class group is outside the allowed range.
    ClassGroupId { group: usize, value: i32 },
    /// Class groups without `same_class`.
    ClassGroupsSameClass,
    /// A class group with fewer than two class IDs.
    ClassGroupSize { group: usize, len: usize },
    /// A class ID repeated in one class group.
    ClassGroupDuplicate { group: usize, class_id: i32 },
    /// A class ID that appears in more than one class group.
    ClassGroupOverlap { class_id: i32 },
    /// A custom similarity factor failed or returned an invalid value.
    Custom {
        /// Stage number, counting from 0.
        stage: usize,
        /// Index of the custom factor in the stage's similarity.
        factor_index: usize,
        /// Why the custom factor failed.
        message: String,
    },
    /// A custom similarity factor is in the plan but no hook was given.
    CustomMissing {
        /// Stage number, counting from 0.
        stage: usize,
        /// Index of the custom factor in the stage's similarity.
        factor_index: usize,
    },
    /// A `reconfigure()` change that only a new tracker can make.
    NeedsNewTracker {
        /// The field that cannot change.
        field: &'static str,
        /// Why it cannot change on a live tracker.
        reason: &'static str,
    },
    /// A stream pool was asked for no worker threads.
    Workers,
    /// A stream with this id is already in the pool.
    DuplicateStream {
        /// The stream id that was given twice.
        id: String,
    },
    /// The pool has no stream with this id.
    UnknownStream {
        /// The stream id that is not in the pool.
        id: String,
    },
    /// A stream pool worker thread could not be started.
    Spawn {
        /// Why the thread could not be started.
        message: String,
    },
    /// The stream pool was shut down before a frame finished.
    PoolClosed,
    /// A stream pool worker panicked while running a frame.
    WorkerPanicked,
}

impl fmt::Display for Error {
    #[allow(clippy::too_many_lines)] // One message per variant.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const DROP: &str = "Use Tracker(..., invalid='drop') to ignore such boxes";
        match *self {
            Self::ScoreLevel { name, value } => {
                write!(
                    f,
                    "ScoreLevels.{name} must be between 0 and 1, got {value:?}"
                )
            }
            Self::ScoreOrder { weak, strong } => write!(
                f,
                "ScoreLevels.weak must not be above ScoreLevels.strong, got {weak:?} and {strong:?}"
            ),
            Self::ScoreStep { name, value } => write!(
                f,
                "ScoreLevels.{name} must be between -1 and 1, got {value:?}"
            ),
            Self::NewTrackOrder { new_track, strong } => write!(
                f,
                "ScoreLevels.new_track must not be below ScoreLevels.strong unless a \
                 per_tenfold step is set, got {new_track:?} and {strong:?}"
            ),
            Self::VelocitySteps { value } => write!(
                f,
                "AverageVelocity.steps must be between 1 and 30, got {value}"
            ),
            Self::Noise { name, value, min } => write!(
                f,
                "ConstantVelocity.{name} must be between {min:?} and 1000000, got {value:?}"
            ),
            Self::NoStages => f.write_str("Config.stages must hold at least one Match"),
            Self::StageDets { stage, bits } => write!(
                f,
                "stages[{stage}].dets must be strong (1), weak (2) or both (3), got {bits}"
            ),
            Self::StageTracks { stage, bits } => write!(
                f,
                "stages[{stage}].tracks must name tentative (1), confirmed (2), lost (4) or \
                 reentry (8), got {bits}"
            ),
            Self::SimilarityTerms { stage, count } => write!(
                f,
                "stages[{stage}].similarity needs exactly one IoU, BBSI or Appearance, got {count}"
            ),
            Self::BbsiMinimum { stage, value } => write!(
                f,
                "stages[{stage}].min_similarity must be at least 1/3 with BBSI, got {value:?}"
            ),
            Self::HeightOverlapAppearance { stage } => write!(
                f,
                "stages[{stage}].similarity cannot combine HeightOverlap with Appearance: an \
                 Appearance stage has no boxes"
            ),
            Self::HeightOverlapDuplicate { stage } => write!(
                f,
                "stages[{stage}].similarity may hold at most one HeightOverlap"
            ),
            Self::ConfidenceWeight { stage, value } => write!(
                f,
                "stages[{stage}].prefer: Confidence.weight must be between 0 and 1, got {value:?}"
            ),
            Self::ShapeWeight { stage, value } => write!(
                f,
                "stages[{stage}].prefer: Shape.weight must be between 0 and 10, got {value:?}"
            ),
            Self::MahalanobisWeight { stage, value } => write!(
                f,
                "stages[{stage}].prefer: Mahalanobis.weight must be between 0 and 10, got {value:?}"
            ),
            Self::MahalanobisMotion { stage } => write!(
                f,
                "stages[{stage}].prefer: Mahalanobis needs ConstantVelocity motion, because only \
                 the Kalman filter keeps a position variance"
            ),
            Self::MinSimilarityStep { stage, value } => write!(
                f,
                "stages[{stage}].min_similarity_per_tenfold must be between -1 and 1, \
                 got {value:?}"
            ),
            Self::Directions { stage, count } => write!(
                f,
                "stages[{stage}].prefer may hold at most one Direction, got {count}"
            ),
            Self::PerRadian { stage, value } => write!(
                f,
                "stages[{stage}].prefer: Direction.per_radian must be between 0 and 10, \
                 got {value:?}"
            ),
            Self::DirectionSteps { stage, value } => write!(
                f,
                "stages[{stage}].prefer: Direction.steps must be between 1 and 30, got {value}"
            ),
            Self::DirectionShift { stage, value } => write!(
                f,
                "stages[{stage}].prefer: Direction.min_shift must be between 0 and 100, \
                 got {value:?}"
            ),
            Self::Buffer { stage, value } => write!(
                f,
                "stages[{stage}]: IoU.buffer must be between 0 and 1000000, got {value:?}"
            ),
            Self::MinSimilarity { stage, value } => write!(
                f,
                "stages[{stage}].min_similarity must be at least 0 and below 1, got {value:?}"
            ),
            Self::ConfirmHits => f.write_str("Lifecycle.confirm_hits must be at least 1, got 0"),
            Self::MaxUnseen { value } => {
                write!(f, "Lifecycle.max_unseen_s must be 0 or more, got {value:?}")
            }
            Self::NewTrackMaxIou { value } => write!(
                f,
                "Lifecycle.new_track_max_iou must be above 0 and at most 1, got {value:?}"
            ),
            Self::MaxTracks { value } => write!(
                f,
                "Lifecycle.max_tracks must be between 1 and 1000000, got {value}"
            ),
            Self::EdgeMargin { value } => write!(
                f,
                "Lifecycle.edge_margin must be at least 0 and below 0.5, got {value:?}"
            ),
            Self::EdgeUnseen { value } => {
                write!(
                    f,
                    "Lifecycle.edge_unseen_s must be 0 or more, got {value:?}"
                )
            }
            Self::FadeSeconds { value } => write!(
                f,
                "Lifecycle.fade_s must be a finite number of seconds, 0 or more, got {value:?}"
            ),
            Self::FadeTo { value } => write!(
                f,
                "Lifecycle.fade_to must be between 0 and 1, got {value:?}"
            ),
            Self::NoiseScoreScale { value } => write!(
                f,
                "ConstantVelocity.noise_score_scale must be above 0 and finite, got {value:?}"
            ),
            Self::NoiseScoreFloor { value } => write!(
                f,
                "ConstantVelocity.noise_score_floor must be above 0 and finite, got {value:?}"
            ),
            Self::ReentryUnseen { value } => write!(
                f,
                "Lifecycle.reentry_unseen_s must be finite and 0 or more, got {value:?}"
            ),
            Self::ReentryMargin { value } => write!(
                f,
                "Lifecycle.reentry_margin must be at least 0 and below 0.5, got {value:?}"
            ),
            Self::ReentryMinPan { value } => write!(
                f,
                "Lifecycle.reentry_min_pan must be finite and 0 or more, got {value:?}"
            ),
            Self::ReentryPanTau { value } => write!(
                f,
                "Lifecycle.reentry_pan_tau_s must be above 0 and finite, got {value:?}"
            ),
            Self::ImageSize { width, height } => write!(
                f,
                "image_size must be a positive, finite width and height, got {width:?} and \
                 {height:?}"
            ),
            Self::NoImageSize => f.write_str(
                "Lifecycle.edge_margin above 0 needs Tracker(..., image_size=(width, height))",
            ),
            Self::Include { bits } => write!(
                f,
                "include may name tentative (1) and lost (4) only, got {bits}"
            ),
            Self::Shape { values } => write!(
                f,
                "dets must have shape [N, 6] with N below 2^31, got {values} values"
            ),
            Self::ShapeOriented { values } => write!(
                f,
                "dets must have shape [N, 7] with N below 2^31, got {values} values"
            ),
            Self::TimeNotFinite { time } => write!(f, "timestamp must be finite, got {time:?}"),
            Self::TimeNotAfter { time, previous } => write!(
                f,
                "timestamp {time:?} is not after the previous frame at {previous:?}. \
                 Use Tracker(..., on_bad_time='skip') to skip such frames"
            ),
            Self::CameraShape { ndim, dims } => {
                if ndim == 2 {
                    write!(
                        f,
                        "camera must have shape [2, 3], got [{}, {}]",
                        dims[0], dims[1]
                    )
                } else {
                    write!(f, "camera must have shape [2, 3], got {ndim} dimensions")
                }
            }
            Self::CameraLength { len } => {
                write!(f, "camera must hold 6 numbers, got {len}")
            }
            Self::CameraValue { value } => {
                write!(f, "camera must hold finite numbers, got {value:?}")
            }
            Self::CameraDeterminant { value } => write!(
                f,
                "camera must not mirror or collapse the image: a*d - b*c must be above 0, \
                 got {value:?}"
            ),
            Self::CameraStretch { axis, value } => write!(
                f,
                "camera stretch {axis} must be between 0.01 and 100, got {value:?}"
            ),
            Self::CameraShift { name, value } => write!(
                f,
                "camera {name} must be between -1000000 and 1000000, got {value:?}"
            ),
            Self::CameraCombined => f.write_str(
                "camera: the skipped frames since the last tracked frame combine to a matrix \
                 outside the limits, so this frame is refused and changes nothing. Send \
                 camera=None to track with the motion kept so far, or call reset()",
            ),
            Self::Keep { value } => {
                write!(f, "Memory.keep must be between 0 and 1, got {value:?}")
            }
            Self::RefreshSeconds { value } => write!(
                f,
                "Memory.refresh_s must be a finite number of seconds, 0 or more, got {value:?}"
            ),
            Self::NoMemory => f.write_str(
                "a stage uses appearance, so the config needs Config.appearance (Memory)",
            ),
            Self::Embedder { ref message } => write!(f, "embedder: {message}"),
            Self::FloorDistance { stage, value } => write!(
                f,
                "stages[{stage}].prefer: AppearanceFloor.max_distance must be between 0 and 2, \
                 got {value:?}"
            ),
            Self::FloorIou { stage, value } => write!(
                f,
                "stages[{stage}].prefer: AppearanceFloor.min_iou must be at least 0 and below 1, \
                 got {value:?}"
            ),
            Self::BonusWeight { stage, value } => write!(
                f,
                "stages[{stage}].prefer: AppearanceBonus.weight must be between 0 and 10, \
                 got {value:?}"
            ),
            Self::BonusBoost { stage, value } => write!(
                f,
                "stages[{stage}].prefer: AppearanceBonus.boost must be between 0 and 2, \
                 got {value:?}"
            ),
            Self::AppearancePreference { stage } => write!(
                f,
                "stages[{stage}] already matches by appearance, so AppearanceFloor and \
                 AppearanceBonus are not allowed with an Appearance similarity"
            ),
            Self::EmbeddingsUnused => {
                f.write_str("embeddings are not used: no stage of the config uses appearance")
            }
            Self::EmbeddingsMissing => {
                f.write_str("embeddings must be given: a stage of the config uses appearance")
            }
            Self::EmbeddingRows { rows, values } => write!(
                f,
                "embeddings must be [N, D] with one row per detection, got {values} numbers \
                 for {rows} detections"
            ),
            Self::EmbeddingWidth { value } => write!(
                f,
                "embeddings must have between 1 and {MOST_WIDTH} numbers per row, got {value}"
            ),
            Self::EmbeddingWidthChanged { expected, got } => write!(
                f,
                "embeddings must keep the width of the first frame until reset(), {expected}, \
                 got {got}"
            ),
            Self::EmbeddingValue { row, value } => write!(
                f,
                "embeddings must hold finite numbers, got {value:?} in row {row}"
            ),
            Self::InvalidBox { row, values } => {
                write!(f, "dets[{row}] is not a valid box: {values:?}. {DROP}")
            }
            Self::InvalidOrientedBox { row, values } => {
                write!(f, "dets[{row}] is not a valid box: {values:?}. {DROP}")
            }
            Self::InvalidScore { row, score } => {
                write!(f, "dets[{row}] has an invalid score: {score:?}. {DROP}")
            }
            Self::InvalidClass { row, class } => {
                write!(f, "dets[{row}] has an invalid class_id: {class:?}. {DROP}")
            }
            Self::ClassId { value } => write!(
                f,
                "per_class class IDs must be between -16777216 and 16777216, got {value}"
            ),
            Self::ClassOverrideDuplicate { class_id } => {
                write!(f, "per_class holds class {class_id} more than once")
            }
            Self::ClassOverrideEmpty { class_id } => write!(
                f,
                "per_class[{class_id}] must not be empty: set at least one override field"
            ),
            Self::ClassOverrideScoreLevel {
                class_id,
                name,
                value,
            } => write!(
                f,
                "per_class[{class_id}].{name} must be between 0 and 1, got {value:?}"
            ),
            Self::ClassOverrideConfirmHits { class_id, value } => write!(
                f,
                "per_class[{class_id}].confirm_hits must be between 1 and 1000000, got {value}"
            ),
            Self::ClassOverrideMaxUnseen { class_id, value } => write!(
                f,
                "per_class[{class_id}].max_unseen_s must be 0 or more, got {value:?}"
            ),
            Self::ClassOverrideEdgeUnseen { class_id, value } => write!(
                f,
                "per_class[{class_id}].edge_unseen_s must be 0 or more, got {value:?}"
            ),
            Self::ClassOverrideFadeSeconds { class_id, value } => write!(
                f,
                "per_class[{class_id}].fade_s must be a finite number of seconds, 0 or more, \
                 got {value:?}"
            ),
            Self::ClassOverrideFadeTo { class_id, value } => write!(
                f,
                "per_class[{class_id}].fade_to must be between 0 and 1, got {value:?}"
            ),
            Self::ClassOverrideNewTrackMaxIou { class_id, value } => write!(
                f,
                "per_class[{class_id}].new_track_max_iou must be above 0 and at most 1, got \
                 {value:?}"
            ),
            Self::ClassScoreOrder {
                class_id,
                weak,
                strong,
            } => write!(
                f,
                "per_class[{class_id}].weak_score must not be above its strong score, got \
                 {weak:?} and {strong:?}"
            ),
            Self::ClassNewTrackOrder {
                class_id,
                new_track,
                strong,
            } => write!(
                f,
                "per_class[{class_id}].new_track_score must not be below its strong score \
                 unless a per_tenfold step is set, got {new_track:?} and {strong:?}"
            ),
            Self::ClassGroupId { group, value } => write!(
                f,
                "class_groups[{group}] has a class ID outside -16777216 to 16777216, got {value}"
            ),
            Self::ClassGroupsSameClass => f.write_str(
                "Config.class_groups requires same_class=True; with same_class=False every \
                 class already matches",
            ),
            Self::ClassGroupSize { group, len } => write!(
                f,
                "class_groups[{group}] must hold at least 2 class IDs, got {len}"
            ),
            Self::ClassGroupDuplicate { group, class_id } => write!(
                f,
                "class_groups[{group}] holds class {class_id} more than once"
            ),
            Self::ClassGroupOverlap { class_id } => {
                write!(f, "class {class_id} appears in more than one class group")
            }
            Self::Custom {
                stage,
                factor_index,
                ref message,
            } => write!(f, "stages[{stage}] custom factor {factor_index}: {message}"),
            Self::CustomMissing {
                stage,
                factor_index,
            } => write!(
                f,
                "stages[{stage}] custom factor {factor_index} needs a custom hook: use \
                 Engine::update_with_custom"
            ),
            Self::NeedsNewTracker { field, reason } => {
                write!(f, "{field} needs a new tracker: {reason}")
            }
            Self::Workers => f.write_str("StreamPool needs at least 1 worker, got 0"),
            Self::DuplicateStream { ref id } => {
                write!(f, "stream pool already has a stream named {id:?}")
            }
            Self::UnknownStream { ref id } => {
                write!(f, "stream pool has no stream named {id:?}")
            }
            Self::Spawn { ref message } => {
                write!(f, "could not start a stream pool worker thread: {message}")
            }
            Self::PoolClosed => {
                f.write_str("the stream pool was shut down before this frame finished")
            }
            Self::WorkerPanicked => {
                f.write_str("a stream pool worker panicked while running a frame")
            }
        }
    }
}

impl std::error::Error for Error {}
