//! CLEAR MOT, Bernardin & Stiefelhagen, EURASIP 2008.
//!
//! This follows the reference `TrackEval` implementation: the matching score is
//! `1000` for preserving the previous frame's `(gt, pred)` pair, plus the box
//! similarity, with pairs below `threshold - eps` zeroed. MT is a tracked ratio
//! above 0.8, ML at most 0.2, and PT in between.

use crate::EPSILON;
use crate::assign::linear_sum_assignment_max;
use crate::data::PreparedSequence;

/// Per-sequence CLEAR raw counts.
pub(crate) struct ClearSequence {
    /// True positives.
    pub(crate) tp: u64,
    /// False positives.
    pub(crate) fp: u64,
    /// False negatives.
    pub(crate) fn_: u64,
    /// Identity switches.
    pub(crate) idsw: u64,
    /// Mostly tracked ground-truth tracks.
    pub(crate) mt: u64,
    /// Partially tracked ground-truth tracks.
    pub(crate) pt: u64,
    /// Mostly lost ground-truth tracks.
    pub(crate) ml: u64,
    /// Track fragmentations.
    pub(crate) frag: u64,
    /// Sum of matched `IoU`s, divided by TP for MOTP.
    pub(crate) motp_sum: f64,
}

/// Compute one sequence's CLEAR MOT counts.
#[allow(clippy::too_many_lines)] // One loop over frames, kept close to TrackEval's order.
pub(crate) fn evaluate(sequence: &PreparedSequence, threshold: f64) -> ClearSequence {
    let mut res = ClearSequence {
        tp: 0,
        fp: 0,
        fn_: 0,
        idsw: 0,
        mt: 0,
        pt: 0,
        ml: 0,
        frag: 0,
        motp_sum: 0.0,
    };

    if sequence.pred_dets == 0 {
        res.fn_ = sequence.gt_dets as u64;
        res.ml = sequence.num_gt_ids as u64;
        return res;
    }
    if sequence.gt_dets == 0 {
        res.fp = sequence.pred_dets as u64;
        return res;
    }

    let num_gt_ids = sequence.num_gt_ids;
    let mut gt_id_count = vec![0u64; num_gt_ids];
    let mut gt_matched_count = vec![0u64; num_gt_ids];
    let mut gt_frag_count = vec![0u64; num_gt_ids];
    let mut prev_tracker_id: Vec<Option<usize>> = vec![None; num_gt_ids];
    let mut prev_timestep_tracker_id: Vec<Option<usize>> = vec![None; num_gt_ids];

    for frame in &sequence.frames {
        let gt_len = frame.gt.len();
        let pred_len = frame.pred.len();
        if gt_len == 0 {
            res.fp += pred_len as u64;
            continue;
        }
        if pred_len == 0 {
            res.fn_ += gt_len as u64;
            for &gt_id in &frame.gt {
                gt_id_count[gt_id] += 1;
            }
            continue;
        }

        let mut score = vec![0.0_f64; gt_len * pred_len];
        for i in 0..gt_len {
            let gt_id = frame.gt[i];
            let previous = prev_timestep_tracker_id[gt_id];
            for j in 0..pred_len {
                let similarity = frame.sim[i * pred_len + j];
                if similarity < threshold - EPSILON {
                    continue;
                }
                let continuity = if previous == Some(frame.pred[j]) {
                    1000.0
                } else {
                    0.0
                };
                score[i * pred_len + j] = continuity + similarity;
            }
        }

        let pairs = linear_sum_assignment_max(&score, gt_len, pred_len);
        let matched: Vec<(usize, usize)> = pairs
            .into_iter()
            .filter(|&(i, j)| score[i * pred_len + j] > EPSILON)
            .collect();

        for &(i, j) in &matched {
            let gt_id = frame.gt[i];
            let pred_id = frame.pred[j];
            if let Some(previous) = prev_tracker_id[gt_id] {
                if previous != pred_id {
                    res.idsw += 1;
                }
            }
        }

        for &gt_id in &frame.gt {
            gt_id_count[gt_id] += 1;
        }
        for &(i, j) in &matched {
            let gt_id = frame.gt[i];
            let pred_id = frame.pred[j];
            gt_matched_count[gt_id] += 1;
            prev_tracker_id[gt_id] = Some(pred_id);
            if prev_timestep_tracker_id[gt_id].is_none() {
                gt_frag_count[gt_id] += 1;
            }
        }

        prev_timestep_tracker_id.fill(None);
        for &(i, j) in &matched {
            prev_timestep_tracker_id[frame.gt[i]] = Some(frame.pred[j]);
        }

        let matches = matched.len() as u64;
        res.tp += matches;
        res.fn_ += (gt_len as u64) - matches;
        res.fp += (pred_len as u64) - matches;
        for &(i, j) in &matched {
            res.motp_sum += frame.sim[i * pred_len + j];
        }
    }

    for gt_id in 0..num_gt_ids {
        if gt_id_count[gt_id] == 0 {
            continue;
        }
        let ratio = gt_matched_count[gt_id] as f64 / gt_id_count[gt_id] as f64;
        if ratio > 0.8 {
            res.mt += 1;
        } else if ratio >= 0.2 {
            res.pt += 1;
        }
    }
    res.ml = (num_gt_ids as u64) - res.mt - res.pt;
    res.frag = gt_frag_count
        .iter()
        .filter(|&&count| count > 0)
        .map(|&count| count - 1)
        .sum();
    res
}
