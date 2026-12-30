//! ID metrics (IDF1, IDP, IDR), Ristani et al., ECCV 2016.
//!
//! This follows the reference `TrackEval` implementation: the global
//! co-occurrence count of each `(gt_id, pred_id)` pair counts frames where
//! their boxes have similarity at least the threshold, and a global linear
//! assignment maximises the number of such ID matches.

use crate::assign::linear_sum_assignment_max;
use crate::data::PreparedSequence;

/// Per-sequence identity counts.
pub(crate) struct IdentitySequence {
    /// Identity true positives.
    pub(crate) idtp: u64,
    /// Identity false positives.
    pub(crate) idfp: u64,
    /// Identity false negatives.
    pub(crate) idfn: u64,
}

/// Compute one sequence's identity counts.
pub(crate) fn evaluate(sequence: &PreparedSequence, threshold: f64) -> IdentitySequence {
    if sequence.pred_dets == 0 {
        return IdentitySequence {
            idtp: 0,
            idfp: 0,
            idfn: sequence.gt_dets as u64,
        };
    }
    if sequence.gt_dets == 0 {
        return IdentitySequence {
            idtp: 0,
            idfp: sequence.pred_dets as u64,
            idfn: 0,
        };
    }

    let num_gt_ids = sequence.num_gt_ids;
    let num_pred_ids = sequence.num_pred_ids;
    let mut potential_matches = vec![0.0_f64; num_gt_ids * num_pred_ids];
    for frame in &sequence.frames {
        let pred_len = frame.pred.len();
        for (i, &gt_id) in frame.gt.iter().enumerate() {
            for (j, &pred_id) in frame.pred.iter().enumerate() {
                if frame.sim[i * pred_len + j] >= threshold {
                    potential_matches[gt_id * num_pred_ids + pred_id] += 1.0;
                }
            }
        }
    }

    let pairs = linear_sum_assignment_max(&potential_matches, num_gt_ids, num_pred_ids);
    let mut idtp = 0u64;
    for (gt_id, pred_id) in pairs {
        idtp += potential_matches[gt_id * num_pred_ids + pred_id] as u64;
    }
    IdentitySequence {
        idtp,
        idfp: sequence.pred_dets as u64 - idtp,
        idfn: sequence.gt_dets as u64 - idtp,
    }
}
