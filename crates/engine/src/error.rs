//! Everything the engine can refuse.

use std::fmt;

/// A rejected config value or a rejected frame. A rejected frame changes
/// nothing.
///
/// `stage` counts from 0, `row` is a row of the input.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)] // The variant docs and `Display` say what the fields are.
pub enum Error {
    /// A score level outside 0 to 1.
    ScoreLevel { name: &'static str, value: f32 },
    /// The weak level is above the strong level.
    ScoreOrder { weak: f32, strong: f32 },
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
    /// A similarity without exactly one `IoU` term.
    IouTerms { stage: usize, count: usize },
    /// An `IoU` buffer that is negative, not finite or too large.
    Buffer { stage: usize, value: f32 },
    /// A minimum similarity outside `[0, 1)`.
    MinSimilarity { stage: usize, value: f32 },
    /// `confirm_hits` is 0.
    ConfirmHits,
    /// `max_unseen_s` is negative or not a number.
    MaxUnseen { value: f64 },
    /// `max_tracks` outside its range.
    MaxTracks { value: usize },
    /// Output states that cannot be asked for.
    Include { bits: u8 },
    /// The input is not a whole number of rows of 6, or has too many rows.
    Shape { values: usize },
    /// The timestamp is infinite or not a number.
    TimeNotFinite { time: f64 },
    /// The timestamp does not move forward.
    TimeNotAfter { time: f64, previous: f64 },
    /// A box with a non-finite or huge coordinate, or without positive size.
    InvalidBox { row: usize, values: [f32; 4] },
    /// A score outside 0 to 1.
    InvalidScore { row: usize, score: f32 },
    /// A class that is not a whole number, or beyond 2^24.
    InvalidClass { row: usize, class: f32 },
}

impl fmt::Display for Error {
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
                "stages[{stage}].tracks must name tentative (1), confirmed (2) or lost (4), \
                 got {bits}"
            ),
            Self::IouTerms { stage, count } => write!(
                f,
                "stages[{stage}].similarity needs exactly one IoU, got {count}"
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
            Self::MaxTracks { value } => write!(
                f,
                "Lifecycle.max_tracks must be between 1 and 1000000, got {value}"
            ),
            Self::Include { bits } => write!(
                f,
                "include may name tentative (1) and lost (4) only, got {bits}"
            ),
            Self::Shape { values } => write!(
                f,
                "dets must have shape [N, 6] with N below 2^31, got {values} values"
            ),
            Self::TimeNotFinite { time } => write!(f, "timestamp must be finite, got {time:?}"),
            Self::TimeNotAfter { time, previous } => write!(
                f,
                "timestamp {time:?} is not after the previous frame at {previous:?}. \
                 Use Tracker(..., on_bad_time='skip') to skip such frames"
            ),
            Self::InvalidBox { row, values } => {
                write!(f, "dets[{row}] is not a valid box: {values:?}. {DROP}")
            }
            Self::InvalidScore { row, score } => {
                write!(f, "dets[{row}] has an invalid score: {score:?}. {DROP}")
            }
            Self::InvalidClass { row, class } => {
                write!(f, "dets[{row}] has an invalid class_id: {class:?}. {DROP}")
            }
        }
    }
}

impl std::error::Error for Error {}
