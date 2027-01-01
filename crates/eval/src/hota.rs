//! Higher Order Tracking Accuracy (HOTA), Luiten et al., IJCV 2021.
//!
//! This follows the reference `TrackEval` implementation: per-frame similarities
//! are normalised by their row and column sums when building the global track
//! alignment score, and per-frame matching maximises
//! `global_alignment_score * similarity`. The 19 alpha thresholds are
//! `0.05, 0.10, ..., 0.95`.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::assign::linear_sum_assignment_max;
use crate::data::PreparedSequence;
use crate::{ALPHAS, EPSILON, NUM_ALPHAS};

/// A small integer hasher for the sparse evaluator maps.
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }

    fn write_usize(&mut self, value: usize) {
        let mut mixed = value as u64;
        mixed ^= mixed >> 33;
        mixed = mixed.wrapping_mul(0xff51_afd7_ed55_8ccd);
        mixed ^= mixed >> 33;
        self.0 = mixed;
    }
}

type SparseMap<T> = HashMap<usize, T, BuildHasherDefault<FastHasher>>;

/// Most distinct `(gt id, pred id)` pairs kept in a flat table instead of a map.
pub(crate) const FLAT_PAIR_LIMIT: usize = 1_000_000;

/// Maps each observed `(gt id, pred id)` pair to a dense slot number.
pub(crate) struct PairSlots {
    num_pred_ids: usize,
    flat: Option<Vec<u32>>,
    map: SparseMap<u32>,
    pairs: Vec<(usize, usize)>,
}

impl PairSlots {
    /// Slots for a sequence with a chosen flat-table limit.
    pub(crate) fn with_limit(num_gt_ids: usize, num_pred_ids: usize, limit: usize) -> Self {
        let flat = num_gt_ids
            .checked_mul(num_pred_ids)
            .filter(|&product| product <= limit)
            .map(|product| vec![0u32; product]);
        Self {
            num_pred_ids,
            flat,
            map: SparseMap::default(),
            pairs: Vec::new(),
        }
    }

    /// Number of distinct pairs seen so far.
    pub(crate) fn len(&self) -> usize {
        self.pairs.len()
    }

    /// The `(gt id, pred id)` pair of a slot, numbered from one.
    pub(crate) fn pair(&self, slot: usize) -> (usize, usize) {
        self.pairs[slot - 1]
    }

    /// The flat slot table, when it is small enough to use.
    pub(crate) fn flat(&self) -> Option<&[u32]> {
        self.flat.as_deref()
    }

    /// The slot of an existing pair, or none.
    pub(crate) fn get(&self, gt_id: usize, pred_id: usize) -> Option<usize> {
        let key = gt_id * self.num_pred_ids + pred_id;
        if let Some(flat) = &self.flat {
            let slot = flat[key];
            if slot == 0 { None } else { Some(slot as usize) }
        } else {
            self.map.get(&key).map(|&slot| slot as usize)
        }
    }

    /// The slot of a pair, assigning a new one the first time it is seen.
    pub(crate) fn slot(&mut self, gt_id: usize, pred_id: usize) -> usize {
        let key = gt_id * self.num_pred_ids + pred_id;
        if let Some(flat) = &mut self.flat {
            let slot = flat[key];
            if slot != 0 {
                return slot as usize;
            }
            let slot = self.pairs.len() + 1;
            assert!(slot < u32::MAX as usize, "too many pairs for a u32 slot");
            flat[key] = slot as u32;
            self.pairs.push((gt_id, pred_id));
            slot
        } else {
            if let Some(&slot) = self.map.get(&key) {
                return slot as usize;
            }
            let slot = self.pairs.len() + 1;
            assert!(slot < u32::MAX as usize, "too many pairs for a u32 slot");
            self.map.insert(key, slot as u32);
            self.pairs.push((gt_id, pred_id));
            slot
        }
    }
}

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
pub(crate) fn evaluate(sequence: &PreparedSequence) -> HotaSequence {
    evaluate_with_limit(sequence, FLAT_PAIR_LIMIT)
}

#[allow(clippy::too_many_lines)] // The two passes over frames mirror TrackEval.
fn evaluate_with_limit(sequence: &PreparedSequence, flat_limit: usize) -> HotaSequence {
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
    let mut pair_slots = PairSlots::with_limit(num_gt_ids, num_pred_ids, flat_limit);
    let mut potential_matches: Vec<f64> = vec![0.0];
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
                    let contribution = similarity / denominator;
                    if contribution != 0.0 {
                        let slot = pair_slots.slot(gt_id, frame.pred[j]);
                        if slot == potential_matches.len() {
                            potential_matches.push(0.0);
                        }
                        potential_matches[slot] += contribution;
                    }
                }
            }
        }
    }

    for (slot, matches) in potential_matches.iter_mut().enumerate().skip(1) {
        let (gt_id, pred_id) = pair_slots.pair(slot);
        let value = *matches;
        let denominator = gt_id_count[gt_id] + pred_id_count[pred_id] - value;
        *matches = if denominator > 0.0 {
            value / denominator
        } else {
            0.0
        };
    }
    let global_alignment = potential_matches;
    let mut matches_count = vec![[0.0; NUM_ALPHAS]; pair_slots.len() + 1];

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
        if let Some(flat) = pair_slots.flat() {
            for i in 0..gt_len {
                let base = frame.gt[i] * num_pred_ids;
                for j in 0..pred_len {
                    let slot = flat[base + frame.pred[j]] as usize;
                    score[i * pred_len + j] = global_alignment[slot] * frame.sim[i * pred_len + j];
                }
            }
        } else {
            for i in 0..gt_len {
                let gt_id = frame.gt[i];
                for j in 0..pred_len {
                    let pred_id = frame.pred[j];
                    let alignment = pair_slots
                        .get(gt_id, pred_id)
                        .map_or(0.0, |slot| global_alignment[slot]);
                    score[i * pred_len + j] = alignment * frame.sim[i * pred_len + j];
                }
            }
        }
        let pairs = linear_sum_assignment_max(&score, gt_len, pred_len);

        let mut matches_per_alpha = [0usize; NUM_ALPHAS];
        for &(i, j) in &pairs {
            let similarity = frame.sim[i * pred_len + j];
            let matched = ALPHAS
                .iter()
                .take_while(|&&alpha| alpha - EPSILON <= similarity)
                .count();
            if matched == 0 {
                continue;
            }
            let slot = pair_slots.slot(frame.gt[i], frame.pred[j]);
            if slot == matches_count.len() {
                matches_count.push([0.0; NUM_ALPHAS]);
            }
            let counts = &mut matches_count[slot];
            for alpha in 0..matched {
                matches_per_alpha[alpha] += 1;
                res.loca[alpha] += similarity;
                counts[alpha] += 1.0;
            }
        }
        for alpha in 0..NUM_ALPHAS {
            let matches = matches_per_alpha[alpha];
            res.tp[alpha] += matches as f64;
            res.fn_[alpha] += (gt_len - matches) as f64;
            res.fp[alpha] += (pred_len - matches) as f64;
        }
    }

    let mut matched_pairs: Vec<(usize, usize, [f64; NUM_ALPHAS])> = matches_count
        .iter()
        .enumerate()
        .filter(|(_, counts)| counts.iter().any(|&count| count > 0.0))
        .map(|(slot, &counts)| {
            let (gt_id, pred_id) = pair_slots.pair(slot);
            (gt_id, pred_id, counts)
        })
        .collect();
    // Sorted by (gt id, pred id) so AssA adds terms in the same order as a dense scan.
    matched_pairs.sort_unstable_by_key(|&(gt_id, pred_id, _)| (gt_id, pred_id));
    for alpha in 0..NUM_ALPHAS {
        let mut assa_sum = 0.0_f64;
        for &(gt_id, pred_id, counts) in &matched_pairs {
            let matches = counts[alpha];
            if matches > 0.0 {
                let denominator = (gt_id_count[gt_id] + pred_id_count[pred_id] - matches).max(1.0);
                assa_sum += matches * (matches / denominator);
            }
        }
        res.assa[alpha] = assa_sum / res.tp[alpha].max(1.0);
        res.loca[alpha] = res.loca[alpha].max(1e-10) / res.tp[alpha].max(1e-10);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::{FLAT_PAIR_LIMIT, HotaSequence, evaluate, evaluate_with_limit};
    use crate::data::prepare_sequence;
    use crate::{Frame, Geometry, NUM_ALPHAS};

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

    fn assert_same_bits(left: &HotaSequence, right: &HotaSequence) {
        let fields: [(&str, &[f64; NUM_ALPHAS], &[f64; NUM_ALPHAS]); 5] = [
            ("tp", &left.tp, &right.tp),
            ("fn", &left.fn_, &right.fn_),
            ("fp", &left.fp, &right.fp),
            ("assa", &left.assa, &right.assa),
            ("loca", &left.loca, &right.loca),
        ];
        for (name, left, right) in fields {
            for index in 0..NUM_ALPHAS {
                assert_eq!(
                    left[index].to_bits(),
                    right[index].to_bits(),
                    "{name}[{index}]"
                );
            }
        }
    }

    #[test]
    fn flat_and_map_pair_slots_give_identical_hota() {
        let sequence = sample();
        let flat = evaluate_with_limit(&sequence, FLAT_PAIR_LIMIT);
        let mapped = evaluate_with_limit(&sequence, 0);
        let default = evaluate(&sequence);
        assert_same_bits(&flat, &mapped);
        assert_same_bits(&flat, &default);
    }
}
