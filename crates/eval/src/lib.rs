//! Tracking metrics for tracky: HOTA, CLEAR MOT and IDF1.
//!
//! The evaluator follows the reference `TrackEval` implementations of the three
//! metrics. Input is a sequence of frames per sequence, each frame holding ids
//! and boxes. Axis-aligned boxes are `[x1, y1, x2, y2]` and oriented boxes are
//! `[cx, cy, w, h, angle]`. A frame's ids must be unique. Results are computed
//! in `f64`; assignment uses the exact linear solver in [`assign`].

pub mod assign;
pub mod geometry;
pub mod mot;

mod clear;
mod data;
mod hota;
mod identity;

pub use assign::{linear_sum_assignment, linear_sum_assignment_max};
pub use geometry::{Geometry, iou, similarity_matrix};
pub use mot::{MotRow, parse_mot_file, parse_mot_text};

use std::fmt;
use std::path::Path;

use data::{PreparedSequence, prepare_sequence};

/// Number of HOTA alpha thresholds.
pub const NUM_ALPHAS: usize = 19;

/// HOTA alpha thresholds: 0.05, 0.10, ..., 0.95.
pub const ALPHAS: [f64; NUM_ALPHAS] = [
    0.05,
    0.1,
    0.150_000_000_000_000_02,
    0.2,
    0.25,
    0.300_000_000_000_000_04,
    0.350_000_000_000_000_03,
    0.4,
    0.45,
    0.5,
    0.55,
    0.600_000_000_000_000_1,
    0.65,
    0.700_000_000_000_000_1,
    0.75,
    0.8,
    0.850_000_000_000_000_1,
    0.9,
    0.950_000_000_000_000_1,
];

/// Tolerance used when comparing similarities with thresholds, matching `NumPy`'s
/// `float64` epsilon.
pub const EPSILON: f64 = f64::EPSILON;

/// What can go wrong while reading or evaluating tracking results.
#[derive(Debug)]
pub enum Error {
    /// An input is malformed or out of range.
    Invalid(String),
    /// A file could not be read.
    Io(std::io::Error),
}

impl Error {
    /// Build an invalid-input error.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    /// The message without the variant wrapper.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::Invalid(message) => message.clone(),
            Self::Io(error) => error.to_string(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => formatter.write_str(message),
            Self::Io(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Invalid(_) => None,
            Self::Io(error) => Some(error),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// One frame of boxes and their ids.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    /// Id of each box, unique within the frame.
    pub ids: Vec<i64>,
    /// Boxes in order. Axis-aligned boxes use `[x1, y1, x2, y2]` (the fifth
    /// value is ignored); oriented boxes use `[cx, cy, w, h, angle]`.
    pub boxes: Vec<[f64; 5]>,
}

impl Frame {
    /// An empty frame.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A frame from `(id, [x1, y1, x2, y2])` axis-aligned boxes.
    #[must_use]
    pub fn axis_aligned<I>(boxes: I) -> Self
    where
        I: IntoIterator<Item = (i64, [f64; 4])>,
    {
        let mut frame = Self::default();
        for (id, b) in boxes {
            frame.ids.push(id);
            frame.boxes.push([b[0], b[1], b[2], b[3], 0.0]);
        }
        frame
    }

    /// A frame from `(id, [cx, cy, w, h, angle])` oriented boxes.
    #[must_use]
    pub fn oriented<I>(boxes: I) -> Self
    where
        I: IntoIterator<Item = (i64, [f64; 5])>,
    {
        let mut frame = Self::default();
        for (id, b) in boxes {
            frame.ids.push(id);
            frame.boxes.push(b);
        }
        frame
    }

    /// Number of boxes in the frame.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the frame has no boxes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Settings shared by every evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalConfig {
    /// Box layout: axis-aligned or oriented.
    pub geometry: Geometry,
    /// Minimum similarity for CLEAR MOT and IDF1 matches. HOTA uses its own 19
    /// thresholds. 0 to 1, default 0.5.
    pub iou_threshold: f64,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            geometry: Geometry::AxisAligned,
            iou_threshold: 0.5,
        }
    }
}

impl EvalConfig {
    /// Config for axis-aligned boxes with the default 0.5 threshold.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the box layout.
    #[must_use]
    pub fn with_geometry(mut self, geometry: Geometry) -> Self {
        self.geometry = geometry;
        self
    }

    /// Set the CLEAR/IDF1 similarity threshold.
    #[must_use]
    pub fn with_iou_threshold(mut self, iou_threshold: f64) -> Self {
        self.iou_threshold = iou_threshold;
        self
    }

    /// Check the threshold.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `iou_threshold` is not finite or outside
    /// `0..=1`.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.iou_threshold.is_finite() || !(0.0..=1.0).contains(&self.iou_threshold) {
            return Err(Error::Invalid(format!(
                "iou_threshold must be between 0 and 1, got {}",
                self.iou_threshold
            )));
        }
        Ok(())
    }
}

/// Combined HOTA, CLEAR MOT and IDF1 results.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalResult {
    /// Mean HOTA over the 19 alpha thresholds.
    pub hota: f64,
    /// Mean detection accuracy, `DetA`, over the 19 alpha thresholds.
    pub deta: f64,
    /// Mean association accuracy, `AssA`, over the 19 alpha thresholds.
    pub assa: f64,
    /// Mean localisation accuracy, `LocA`, over the 19 alpha thresholds.
    pub loca: f64,
    /// CLEAR MOTA.
    pub mota: f64,
    /// CLEAR MOTP: mean `IoU` of matched pairs.
    pub motp: f64,
    /// IDF1.
    pub idf1: f64,
    /// ID precision.
    pub idp: f64,
    /// ID recall.
    pub idr: f64,
    /// Identity switches.
    pub idsw: u64,
    /// False positives.
    pub fp: u64,
    /// False negatives.
    pub fn_: u64,
    /// True positives.
    pub tp: u64,
    /// Track fragmentations.
    pub frag: u64,
    /// Mostly tracked ground-truth tracks (over 80% matched).
    pub mt: u64,
    /// Partially tracked ground-truth tracks (20% to 80% matched).
    pub pt: u64,
    /// Mostly lost ground-truth tracks (under 20% matched).
    pub ml: u64,
    /// Ground-truth detections.
    pub gt_dets: u64,
    /// Predicted detections.
    pub pred_dets: u64,
    /// Distinct ground-truth ids.
    pub gt_ids: u64,
    /// Distinct predicted ids.
    pub pred_ids: u64,
    /// HOTA true positives at each alpha.
    pub hota_tp: [f64; NUM_ALPHAS],
    /// HOTA false negatives at each alpha.
    pub hota_fn: [f64; NUM_ALPHAS],
    /// HOTA false positives at each alpha.
    pub hota_fp: [f64; NUM_ALPHAS],
    /// HOTA at each alpha.
    pub hota_per_alpha: [f64; NUM_ALPHAS],
    /// `DetA` at each alpha.
    pub deta_per_alpha: [f64; NUM_ALPHAS],
    /// `AssA` at each alpha.
    pub assa_per_alpha: [f64; NUM_ALPHAS],
    /// `LocA` at each alpha.
    pub loca_per_alpha: [f64; NUM_ALPHAS],
    /// Identity true positives.
    pub idtp: u64,
    /// Identity false positives.
    pub idfp: u64,
    /// Identity false negatives.
    pub idfn: u64,
}

impl EvalResult {
    /// The nine summary floats, in Python field order:
    /// `hota, deta, assa, loca, mota, motp, idf1, idp, idr`.
    #[must_use]
    pub fn summary_floats(&self) -> [f64; 9] {
        [
            self.hota, self.deta, self.assa, self.loca, self.mota, self.motp, self.idf1, self.idp,
            self.idr,
        ]
    }

    /// The twelve summary counts, in Python field order:
    /// `idsw, fp, fn, tp, frag, mt, pt, ml, gt_dets, pred_dets, gt_ids, pred_ids`.
    #[must_use]
    pub fn summary_counts(&self) -> [u64; 12] {
        [
            self.idsw,
            self.fp,
            self.fn_,
            self.tp,
            self.frag,
            self.mt,
            self.pt,
            self.ml,
            self.gt_dets,
            self.pred_dets,
            self.gt_ids,
            self.pred_ids,
        ]
    }
}

/// Per-sequence raw values, combined across sequences at the end.
struct SequenceMetrics {
    hota: hota::HotaSequence,
    clear: clear::ClearSequence,
    identity: identity::IdentitySequence,
    gt_dets: usize,
    pred_dets: usize,
    gt_ids: usize,
    pred_ids: usize,
}

/// Evaluate one sequence of ground-truth and predicted frames.
///
/// # Errors
///
/// Returns [`Error::Invalid`] if `gt` and `pred` have different numbers of
/// frames, a frame has mismatched ids and boxes, duplicate ids, non-finite
/// coordinates or malformed boxes, or the config is out of range.
pub fn evaluate(gt: &[Frame], pred: &[Frame], config: EvalConfig) -> Result<EvalResult, Error> {
    config.validate()?;
    let sequence = prepare_sequence(gt, pred, config.geometry)?;
    let metrics = run_sequence(&sequence, config.iou_threshold);
    let mut result = combine(&[metrics]);
    // TrackEval's CLEAR `eval_sequence` returns early when there is no ground
    // truth, leaving MOTA at 0, while its `combine_sequences` computes the
    // formula from the summed counts. Mirror both so single-sequence and
    // combined results match TrackEval on the same files.
    if sequence.gt_dets == 0 {
        result.mota = 0.0;
    }
    Ok(result)
}

/// Evaluate several `(gt, pred)` sequences and combine them as `TrackEval`'s
/// combined summary does.
///
/// # Errors
///
/// Returns [`Error::Invalid`] for malformed frames or config, as in
/// [`evaluate`].
pub fn evaluate_sequences(
    sequences: &[(&[Frame], &[Frame])],
    config: EvalConfig,
) -> Result<EvalResult, Error> {
    config.validate()?;
    let mut parts = Vec::with_capacity(sequences.len());
    for &(gt, pred) in sequences {
        let sequence = prepare_sequence(gt, pred, config.geometry)?;
        parts.push(run_sequence(&sequence, config.iou_threshold));
    }
    Ok(combine(&parts))
}

/// Read two `MOTChallenge` files and evaluate them with axis-aligned boxes.
///
/// Ground-truth rows in the 8-column MOT format are filtered like `TrackEval`'s
/// pedestrian class: zero-marked and non-pedestrian rows are ignored, and
/// tracker boxes matched to distractor classes are removed.
///
/// # Errors
///
/// Returns [`Error::Io`] if a file cannot be read, or [`Error::Invalid`] if a
/// row is malformed or the threshold is out of range.
pub fn evaluate_mot(
    gt_path: &Path,
    pred_path: &Path,
    iou_threshold: f64,
) -> Result<EvalResult, Error> {
    let config = EvalConfig {
        geometry: Geometry::AxisAligned,
        iou_threshold,
    };
    config.validate()?;
    let gt_rows = parse_mot_file(gt_path)?;
    let pred_rows = parse_mot_file(pred_path)?;
    let (gt_frames, pred_frames) = mot::build_frames(&gt_rows, &pred_rows);
    evaluate(&gt_frames, &pred_frames, config)
}

fn run_sequence(sequence: &PreparedSequence, threshold: f64) -> SequenceMetrics {
    SequenceMetrics {
        hota: hota::evaluate(sequence),
        clear: clear::evaluate(sequence, threshold),
        identity: identity::evaluate(sequence, threshold),
        gt_dets: sequence.gt_dets,
        pred_dets: sequence.pred_dets,
        gt_ids: sequence.num_gt_ids,
        pred_ids: sequence.num_pred_ids,
    }
}

#[allow(clippy::too_many_lines)] // The combined summary keeps every raw count in one place.
fn combine(parts: &[SequenceMetrics]) -> EvalResult {
    let mut tp = [0.0_f64; NUM_ALPHAS];
    let mut fn_ = [0.0_f64; NUM_ALPHAS];
    let mut fp = [0.0_f64; NUM_ALPHAS];
    let mut assa_numerator = [0.0_f64; NUM_ALPHAS];
    let mut loca_numerator = [0.0_f64; NUM_ALPHAS];

    let (mut clear_tp, mut clear_fp, mut clear_fn) = (0u64, 0u64, 0u64);
    let (
        mut idsw,
        mut mt,
        mut pt,
        mut ml,
        mut frag,
        mut gt_dets,
        mut pred_dets,
        mut gt_ids,
        mut pred_ids,
    ) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut motp_sum = 0.0_f64;
    let (mut idtp, mut idfp, mut idfn) = (0u64, 0u64, 0u64);

    for part in parts {
        for alpha in 0..NUM_ALPHAS {
            tp[alpha] += part.hota.tp[alpha];
            fn_[alpha] += part.hota.fn_[alpha];
            fp[alpha] += part.hota.fp[alpha];
            assa_numerator[alpha] += part.hota.assa[alpha] * part.hota.tp[alpha];
            loca_numerator[alpha] += part.hota.loca[alpha] * part.hota.tp[alpha];
        }
        clear_tp += part.clear.tp;
        clear_fp += part.clear.fp;
        clear_fn += part.clear.fn_;
        idsw += part.clear.idsw;
        mt += part.clear.mt;
        pt += part.clear.pt;
        ml += part.clear.ml;
        frag += part.clear.frag;
        motp_sum += part.clear.motp_sum;
        idtp += part.identity.idtp;
        idfp += part.identity.idfp;
        idfn += part.identity.idfn;
        gt_dets += part.gt_dets as u64;
        pred_dets += part.pred_dets as u64;
        gt_ids += part.gt_ids as u64;
        pred_ids += part.pred_ids as u64;
    }
    let mut hota_per_alpha = [0.0_f64; NUM_ALPHAS];
    let mut deta_per_alpha = [0.0_f64; NUM_ALPHAS];
    let mut assa_per_alpha = [0.0_f64; NUM_ALPHAS];
    let mut loca_per_alpha = [0.0_f64; NUM_ALPHAS];
    for alpha in 0..NUM_ALPHAS {
        let deta = tp[alpha] / (tp[alpha] + fn_[alpha] + fp[alpha]).max(1.0);
        let assa = assa_numerator[alpha] / tp[alpha].max(1.0);
        let loca = loca_numerator[alpha].max(1e-10) / tp[alpha].max(1e-10);
        deta_per_alpha[alpha] = deta;
        assa_per_alpha[alpha] = assa;
        loca_per_alpha[alpha] = loca;
        hota_per_alpha[alpha] = (deta * assa).sqrt();
    }
    let mean = |values: &[f64; NUM_ALPHAS]| values.iter().sum::<f64>() / NUM_ALPHAS as f64;

    let clear_tp_f = clear_tp as f64;
    let clear_fp_f = clear_fp as f64;
    let clear_fn_f = clear_fn as f64;
    let mota = (clear_tp_f - clear_fp_f - idsw as f64) / (clear_tp_f + clear_fn_f).max(1.0);
    let motp = motp_sum / clear_tp_f.max(1.0);

    let idtp_f = idtp as f64;
    let idfp_f = idfp as f64;
    let idfn_f = idfn as f64;
    let idf1 = idtp_f / (idtp_f + 0.5 * idfp_f + 0.5 * idfn_f).max(1.0);
    let idp = idtp_f / (idtp_f + idfp_f).max(1.0);
    let idr = idtp_f / (idtp_f + idfn_f).max(1.0);

    EvalResult {
        hota: mean(&hota_per_alpha),
        deta: mean(&deta_per_alpha),
        assa: mean(&assa_per_alpha),
        loca: mean(&loca_per_alpha),
        mota,
        motp,
        idf1,
        idp,
        idr,
        idsw,
        fp: clear_fp,
        fn_: clear_fn,
        tp: clear_tp,
        frag,
        mt,
        pt,
        ml,
        gt_dets,
        pred_dets,
        gt_ids,
        pred_ids,
        hota_tp: tp,
        hota_fn: fn_,
        hota_fp: fp,
        hota_per_alpha,
        deta_per_alpha,
        assa_per_alpha,
        loca_per_alpha,
        idtp,
        idfp,
        idfn,
    }
}
