//! ID metrics (IDF1, IDP, IDR), Ristani et al., ECCV 2016.
//!
//! This follows the reference `TrackEval` implementation: the global
//! co-occurrence count of each `(gt_id, pred_id)` pair counts frames where
//! their boxes have similarity at least the threshold, and a global linear
//! assignment maximises the number of such ID matches.

use std::collections::BTreeMap;

use crate::assign::linear_sum_assignment_max;
use crate::data::PreparedSequence;
use crate::hota::{FLAT_PAIR_LIMIT, PairSlots};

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
    evaluate_with_limit(sequence, threshold, FLAT_PAIR_LIMIT)
}

fn evaluate_with_limit(
    sequence: &PreparedSequence,
    threshold: f64,
    flat_limit: usize,
) -> IdentitySequence {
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
    let mut pair_slots = PairSlots::with_limit(num_gt_ids, num_pred_ids, flat_limit);
    let mut potential_matches: Vec<f64> = vec![0.0];
    for frame in &sequence.frames {
        let pred_len = frame.pred.len();
        for (i, &gt_id) in frame.gt.iter().enumerate() {
            for (j, &pred_id) in frame.pred.iter().enumerate() {
                if frame.sim[i * pred_len + j] >= threshold {
                    let slot = pair_slots.slot(gt_id, pred_id);
                    if slot == potential_matches.len() {
                        potential_matches.push(0.0);
                    }
                    potential_matches[slot] += 1.0;
                }
            }
        }
    }

    let mut parent: Vec<usize> = (0..num_gt_ids + num_pred_ids).collect();
    for slot in 1..=pair_slots.len() {
        let (gt_id, pred_id) = pair_slots.pair(slot);
        union(&mut parent, gt_id, num_gt_ids + pred_id);
    }
    let mut components: BTreeMap<usize, Vec<(usize, usize, f64)>> = BTreeMap::new();
    for (slot, &count) in potential_matches.iter().enumerate().skip(1) {
        let (gt_id, pred_id) = pair_slots.pair(slot);
        let component = root(&mut parent, gt_id);
        components
            .entry(component)
            .or_default()
            .push((gt_id, pred_id, count));
    }

    let mut idtp = 0u64;
    for edges in components.values() {
        let mut gt_ids: Vec<usize> = edges.iter().map(|&(gt_id, _, _)| gt_id).collect();
        gt_ids.sort_unstable();
        gt_ids.dedup();
        let mut pred_ids: Vec<usize> = edges.iter().map(|&(_, pred_id, _)| pred_id).collect();
        pred_ids.sort_unstable();
        pred_ids.dedup();
        let cols = pred_ids.len();
        let mut weights = vec![0.0_f64; gt_ids.len() * cols];
        for &(gt_id, pred_id, count) in edges {
            let row = gt_ids
                .binary_search(&gt_id)
                .expect("gt id is in the component");
            let col = pred_ids
                .binary_search(&pred_id)
                .expect("pred id is in the component");
            weights[row * cols + col] = count;
        }
        let pairs = linear_sum_assignment_max(&weights, gt_ids.len(), cols);
        for (row, col) in pairs {
            idtp += weights[row * cols + col] as u64;
        }
    }
    IdentitySequence {
        idtp,
        idfp: sequence.pred_dets as u64 - idtp,
        idfn: sequence.gt_dets as u64 - idtp,
    }
}

fn root(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

fn union(parent: &mut [usize], left: usize, right: usize) {
    let left = root(parent, left);
    let right = root(parent, right);
    if left != right {
        parent[right] = left;
    }
}

#[cfg(test)]
mod tests {
    use super::{evaluate, evaluate_with_limit};
    use crate::data::prepare_sequence;
    use crate::hota::FLAT_PAIR_LIMIT;
    use crate::{Frame, Geometry};

    fn sample() -> crate::data::PreparedSequence {
        let gt = vec![
            Frame::axis_aligned([(0, [0., 0., 10., 10.]), (1, [20., 0., 30., 10.])]),
            Frame::axis_aligned([(0, [1., 0., 11., 10.]), (2, [40., 0., 50., 10.])]),
        ];
        let pred = vec![
            Frame::axis_aligned([(0, [0., 1., 10., 11.]), (1, [21., 0., 31., 10.])]),
            Frame::axis_aligned([(0, [2., 0., 12., 10.]), (1, [41., 0., 51., 10.])]),
        ];
        prepare_sequence(&gt, &pred, Geometry::AxisAligned).expect("valid sample")
    }

    #[test]
    fn flat_and_map_pair_slots_give_identical_identity() {
        let sequence = sample();
        let flat = evaluate_with_limit(&sequence, 0.5, FLAT_PAIR_LIMIT);
        let mapped = evaluate_with_limit(&sequence, 0.5, 0);
        let default = evaluate(&sequence, 0.5);
        assert_eq!(flat.idtp, mapped.idtp);
        assert_eq!(flat.idfp, mapped.idfp);
        assert_eq!(flat.idfn, mapped.idfn);
        assert_eq!(flat.idtp, default.idtp);
        assert_eq!(flat.idfp, default.idfp);
        assert_eq!(flat.idfn, default.idfn);
    }
}
