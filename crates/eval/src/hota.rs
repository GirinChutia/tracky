//! Higher Order Tracking Accuracy (HOTA), Luiten et al., IJCV 2021.
//!
//! This follows the reference `TrackEval` implementation: per-frame similarities
//! are normalised by their row and column sums when building the global track
//! alignment score, and per-frame matching maximises
//! `global_alignment_score * similarity`. The 19 alpha thresholds are
//! `0.05, 0.10, ..., 0.95`.

use crate::assign::linear_sum_assignment_max;
use crate::data::PreparedSequence;
use crate::{ALPHAS, EPSILON, NUM_ALPHAS};

/// Per-sequence raw HOTA accumulators.
pub(crate) struct HotaSequence {
    /// True positives at each alpha.
    pub(crate) tp: [f64; NUM_ALPHAS],
    /// False negatives at each alpha.
    pub(crate) fn_: [f64; NUM_ALPHAS],
    /// False positives at each alpha.
    pub(crate) fp: [f64; NUM_ALPHAS],
    /// Association accuracy at each alpha.
    pub(crate) assa: [f64; NUM_ALPHAS],
    /// Localisation accuracy at each alpha.
    pub(crate) loca: [f64; NUM_ALPHAS],
}

/// Compute the per-sequence HOTA accumulators.
#[allow(clippy::too_many_lines)] // The two passes over frames mirror TrackEval.
pub(crate) fn evaluate(sequence: &PreparedSequence) -> HotaSequence {
    let mut res = HotaSequence {
        tp: [0.0; NUM_ALPHAS],
        fn_: [0.0; NUM_ALPHAS],
        fp: [0.0; NUM_ALPHAS],
        assa: [0.0; NUM_ALPHAS],
        loca: [0.0; NUM_ALPHAS],
    };

    if sequence.pred_dets == 0 {
        let gt_dets = sequence.gt_dets as f64;
        for alpha in 0..NUM_ALPHAS {
            res.fn_[alpha] = gt_dets;
            res.loca[alpha] = 1.0;
        }
        return res;
    }
    if sequence.gt_dets == 0 {
        let pred_dets = sequence.pred_dets as f64;
        for alpha in 0..NUM_ALPHAS {
            res.fp[alpha] = pred_dets;
            res.loca[alpha] = 1.0;
        }
        return res;
    }

    let num_gt_ids = sequence.num_gt_ids;
    let num_pred_ids = sequence.num_pred_ids;
    let mut potential_matches = vec![0.0_f64; num_gt_ids * num_pred_ids];
    let mut gt_id_count = vec![0.0_f64; num_gt_ids];
    let mut pred_id_count = vec![0.0_f64; num_pred_ids];

    for frame in &sequence.frames {
        let gt_len = frame.gt.len();
        let pred_len = frame.pred.len();
        let mut row_sum = vec![0.0_f64; gt_len];
        let mut col_sum = vec![0.0_f64; pred_len];
        for i in 0..gt_len {
            for j in 0..pred_len {
                let similarity = frame.sim[i * pred_len + j];
                row_sum[i] += similarity;
                col_sum[j] += similarity;
            }
        }
        for &gt_id in &frame.gt {
            gt_id_count[gt_id] += 1.0;
        }
        for &pred_id in &frame.pred {
            pred_id_count[pred_id] += 1.0;
        }
        for i in 0..gt_len {
            let gt_id = frame.gt[i];
            for j in 0..pred_len {
                let similarity = frame.sim[i * pred_len + j];
                let denominator = row_sum[i] + col_sum[j] - similarity;
                if denominator > EPSILON {
                    potential_matches[gt_id * num_pred_ids + frame.pred[j]] +=
                        similarity / denominator;
                }
            }
        }
    }

    let mut global_alignment = vec![0.0_f64; num_gt_ids * num_pred_ids];
    for gt_id in 0..num_gt_ids {
        for pred_id in 0..num_pred_ids {
            let matches = potential_matches[gt_id * num_pred_ids + pred_id];
            let denominator = gt_id_count[gt_id] + pred_id_count[pred_id] - matches;
            global_alignment[gt_id * num_pred_ids + pred_id] = if denominator > 0.0 {
                matches / denominator
            } else {
                0.0
            };
        }
    }

    let mut matches_count = vec![0.0_f64; NUM_ALPHAS * num_gt_ids * num_pred_ids];

    for frame in &sequence.frames {
        let gt_len = frame.gt.len();
        let pred_len = frame.pred.len();
        if gt_len == 0 {
            for slot in &mut res.fp {
                *slot += pred_len as f64;
            }
            continue;
        }
        if pred_len == 0 {
            for slot in &mut res.fn_ {
                *slot += gt_len as f64;
            }
            continue;
        }

        let mut score = vec![0.0_f64; gt_len * pred_len];
        for i in 0..gt_len {
            let gt_id = frame.gt[i];
            for j in 0..pred_len {
                let pred_id = frame.pred[j];
                score[i * pred_len + j] =
                    global_alignment[gt_id * num_pred_ids + pred_id] * frame.sim[i * pred_len + j];
            }
        }
        let pairs = linear_sum_assignment_max(&score, gt_len, pred_len);

        for alpha in 0..NUM_ALPHAS {
            let threshold = ALPHAS[alpha] - EPSILON;
            let mut matches = 0usize;
            for &(i, j) in &pairs {
                let similarity = frame.sim[i * pred_len + j];
                if similarity >= threshold {
                    matches += 1;
                    res.loca[alpha] += similarity;
                    let gt_id = frame.gt[i];
                    let pred_id = frame.pred[j];
                    matches_count[(alpha * num_gt_ids + gt_id) * num_pred_ids + pred_id] += 1.0;
                }
            }
            res.tp[alpha] += matches as f64;
            res.fn_[alpha] += (gt_len - matches) as f64;
            res.fp[alpha] += (pred_len - matches) as f64;
        }
    }

    for alpha in 0..NUM_ALPHAS {
        let mut assa_sum = 0.0_f64;
        for gt_id in 0..num_gt_ids {
            for pred_id in 0..num_pred_ids {
                let matches = matches_count[(alpha * num_gt_ids + gt_id) * num_pred_ids + pred_id];
                if matches > 0.0 {
                    let denominator =
                        (gt_id_count[gt_id] + pred_id_count[pred_id] - matches).max(1.0);
                    assa_sum += matches * (matches / denominator);
                }
            }
        }
        res.assa[alpha] = assa_sum / res.tp[alpha].max(1.0);
        res.loca[alpha] = res.loca[alpha].max(1e-10) / res.tp[alpha].max(1e-10);
    }
    res
}
