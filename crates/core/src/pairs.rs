//! Values computed for candidate pairs only: the box similarity of `SFSORT`,
//! the vertical overlap of `Hybrid-SORT`, the direction penalty of `OC-SORT`
//! and the confidence cue of `Hybrid-SORT`.
//!
//! Rows of [`Candidates`] are tracks and columns detections, as made by
//! [`crate::overlap::iou_candidates`].

use std::f32::consts::{FRAC_PI_2, PI};

/// A pair's value after the direction penalty is never below its similarity divided
/// by this.
const FLOOR: f32 = 1000.0;

/// The smallest positive `f32`. A similarity below about 7e-43 divided by [`FLOOR`]
/// would round to 0, and then an allowed pair could not be matched.
const SMALLEST: f32 = f32::from_bits(1);

use crate::boxes::BoxesRef;
use crate::candidates::Candidates;
use crate::tracks::{Observation, Tracks};

/// Replace the `IoU` of each pair with the `BBSI` of its two boxes:
/// `(IoU - distance of the centres + agreement of height and width) / 3`.
///
/// Precondition: the boxes of every pair overlap. Without overlap the value is
/// at most 1/3.
pub fn bbsi(tracks: BoxesRef<'_>, dets: BoxesRef<'_>, c: &mut Candidates) {
    let mut start = 0;
    for row in 0..c.rows() {
        let end = c.row_start[row + 1] as usize;
        let (x1, y1) = (tracks.x1[row], tracks.y1[row]);
        let (x2, y2) = (tracks.x2[row], tracks.y2[row]);
        for (gain, &col) in c.gain[start..end].iter_mut().zip(&c.col[start..end]) {
            let j = col as usize;
            let (u1, v1, u2, v2) = (dets.x1[j], dets.y1[j], dets.x2[j], dets.y2[j]);
            // Overlap and enclosing box.
            let ow = x2.min(u2) - x1.max(u1);
            let oh = y2.min(v2) - y1.max(v1);
            let cw = x2.max(u2) - x1.min(u1);
            let ch = y2.max(v2) - y1.min(v1);
            let sw = ow / (ow + ((x2 - x1) - (u2 - u1)).abs());
            let sh = oh / (oh + ((y2 - y1) - (v2 - v1)).abs());
            let apart = (f32::midpoint(x1, x2) - f32::midpoint(u1, u2)).abs()
                + (f32::midpoint(y1, y2) - f32::midpoint(v1, v2)).abs();
            *gain = (*gain - apart / (cw + ch) + sh + sw) / 3.0;
        }
        start = end;
    }
}

/// Multiply each pair's value by the vertical overlap of its two boxes: the
/// length of their intersection along `y` over the length of their union along
/// `y`, both clamped to 0 and 1. This is `HIoU` of `Hybrid-SORT`.
///
/// Because the factor is at most 1, multiplying only lowers a pair; a pair
/// that falls to or below a stage's minimum must then be pruned.
pub fn multiply_height_overlap(tracks: BoxesRef<'_>, dets: BoxesRef<'_>, c: &mut Candidates) {
    let mut start = 0;
    for row in 0..c.rows() {
        let end = c.row_start[row + 1] as usize;
        let (ty1, ty2) = (tracks.y1[row], tracks.y2[row]);
        for (gain, &col) in c.gain[start..end].iter_mut().zip(&c.col[start..end]) {
            let j = col as usize;
            let (dy1, dy2) = (dets.y1[j], dets.y2[j]);
            let overlap = (ty2.min(dy2) - ty1.max(dy1)).max(0.0);
            let union = ty2.max(dy2) - ty1.min(dy1);
            let hiou = if union > 0.0 {
                (overlap / union).clamp(0.0, 1.0)
            } else {
                0.0
            };
            *gain *= hiou;
        }
        start = end;
    }
}

/// Add the confidence cue of `Hybrid-SORT` to each candidate pair:
/// `weight * (1 - abs(track_score - det_score))`.
///
/// `track_rows[i]` is the row in `track_scores` of candidate row `i`; `None`
/// means they are the same. `det_rows[j]` is the row in `det_scores` of
/// column `j`; `None` means they are the same. Only the candidate pairs are
/// touched, so this never changes which pairs are allowed. Allocates nothing.
pub fn add_confidence(
    track_scores: &[f32],
    track_rows: Option<&[u32]>,
    det_scores: &[f32],
    det_rows: Option<&[u32]>,
    weight: f32,
    c: &mut Candidates,
) {
    let mut start = 0;
    for row in 0..c.rows() {
        let end = c.row_start[row + 1] as usize;
        let track = track_rows.map_or(row, |rows| rows[row] as usize);
        let track_score = track_scores[track];
        for (gain, &col) in c.gain[start..end].iter_mut().zip(&c.col[start..end]) {
            let det = det_rows.map_or(col as usize, |rows| rows[col as usize] as usize);
            *gain += weight * (1.0 - (track_score - det_scores[det]).abs());
        }
        start = end;
    }
}

/// How much a pair that turns away from the track's direction is penalised.
#[derive(Clone, Copy, Debug)]
pub struct Direction {
    /// Subtracted per radian of the angle from a pair's value.
    pub per_radian: f32,
    /// Observations that each direction spans, at least 1.
    pub steps: usize,
    /// A direction shorter than this, in sizes of the track's latest box, is
    /// mostly noise and counts as having no length.
    pub min_shift: f32,
}

/// Buffers of [`add_direction`].
#[derive(Default)]
pub struct DirectionScratch {
    det_cx: Vec<f64>,
    det_cy: Vec<f64>,
    cross: Vec<f32>,
    dot: Vec<f32>,
}

/// Centre of an observed box, exact in `f64`.
fn center(o: Observation) -> (f64, f64) {
    let [x1, y1, x2, y2] = o.bbox.map(f64::from);
    (f64::midpoint(x1, x2), f64::midpoint(y1, y2))
}

/// Lower every pair to `max(similarity - per_radian * angle, similarity / 1000)`.
/// `angle` is between the direction of the track, from `o[min(steps, c - 1)]`
/// to `o[0]`, and that of the pair, from `o[min(steps - 1, c - 1)]` to the
/// detection. It is 0 if either has no length, as for a track with one
/// observation, or is shorter than `min_shift`.
///
/// The floor keeps every pair above 0, so that it can still be matched when
/// nothing better is free.
///
/// `track_rows[i]` is the row in `tracks` of candidate row `i`; `None` means
/// they are the same. `tracks` needs a history deeper than `steps`.
pub fn add_direction(
    tracks: &Tracks,
    track_rows: Option<&[u32]>,
    dets: BoxesRef<'_>,
    direction: Direction,
    scratch: &mut DirectionScratch,
    c: &mut Candidates,
) {
    let DirectionScratch {
        det_cx,
        det_cy,
        cross,
        dot,
    } = scratch;
    let middle = |low: &[f32], high: &[f32], out: &mut Vec<f64>| {
        out.clear();
        out.extend(
            low.iter()
                .zip(high)
                .map(|(&a, &b)| f64::midpoint(f64::from(a), f64::from(b))),
        );
    };
    middle(dets.x1, dets.x2, det_cx);
    middle(dets.y1, dets.y2, det_cy);

    let min_shift2 = f64::from(direction.min_shift).powi(2);
    cross.clear();
    dot.clear();
    let mut start = 0;
    for i in 0..c.rows() {
        let end = c.row_start[i + 1] as usize;
        if start == end {
            continue;
        }
        let row = track_rows.map_or(i, |rows| rows[i] as usize);
        let back = tracks.observations(row) as usize - 1;
        let last = tracks.observation(row, 0);
        let [x1, y1, x2, y2] = last.bbox.map(f64::from);
        // Lengths are compared squared, with x in box widths and y in heights.
        let (per_w, per_h) = ((x2 - x1).recip(), (y2 - y1).recip());
        let long = |x: f64, y: f64| (x * per_w).powi(2) + (y * per_h).powi(2) >= min_shift2;
        let (x, y) = center(last);
        let (x0, y0) = center(tracks.observation(row, direction.steps.min(back)));
        let (ux, uy) = (x - x0, y - y0);
        let track_long = long(ux, uy);
        let (sx, sy) = center(tracks.observation(row, (direction.steps - 1).min(back)));
        for &col in &c.col[start..end] {
            let (vx, vy) = (det_cx[col as usize] - sx, det_cy[col as usize] - sy);
            // Two zeros give an angle of 0.
            let counts = f64::from(u8::from(track_long & long(vx, vy)));
            cross.push(((ux * vy - uy * vx) * counts) as f32);
            dot.push(((ux * vx + uy * vy) * counts) as f32);
        }
        start = end;
    }

    // Apart from the gathering above, so that this loop vectorises.
    let per_radian = direction.per_radian;
    for ((gain, &cross), &dot) in c.gain.iter_mut().zip(cross.iter()).zip(dot.iter()) {
        let penalised = *gain - per_radian * angle(cross, dot);
        *gain = penalised.max((*gain / FLOOR).max(SMALLEST));
    }
}

/// The angle between two vectors, 0 to pi, from their cross and dot products:
/// `atan2(|cross|, dot)` to within 1e-6, and 0 if both are 0. Free of branches,
/// unlike the library's.
#[inline]
fn angle(cross: f32, dot: f32) -> f32 {
    let (a, b) = (cross.abs(), dot.abs());
    let (low, high) = if a < b { (a, b) } else { (b, a) };
    let z = low / if high > 0.0 { high } else { 1.0 };
    // A least-squares minimax fit of atan(z) / z in z^2 over [0, 1].
    let s = z * z;
    let p = -0.004_054_564_6;
    let p = p * s + 0.021_862_946;
    let p = p * s - 0.055_912_312;
    let p = p * s + 0.096_421_97;
    let p = p * s - 0.139_086_29;
    let p = p * s + 0.199_465_66;
    let p = p * s - 0.333_298_6;
    let p = p * s + 0.999_999_34;
    let small = p * z;
    let first = if a > b { FRAC_PI_2 - small } else { small };
    if dot < 0.0 { PI - first } else { first }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Boxes;
    use crate::filter::Noise;
    use crate::overlap::{Gating, OverlapScratch, iou_candidates};

    /// `SplitMix64`.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
        }
        fn bbox(&mut self) -> [f32; 4] {
            let (x, y) = (self.range(0.0, 200.0), self.range(0.0, 200.0));
            [x, y, x + self.range(1.0, 90.0), y + self.range(1.0, 90.0)]
        }
    }

    fn pairs(tracks: &Boxes, dets: &Boxes) -> Candidates {
        let mut c = Candidates::default();
        iou_candidates(
            tracks.as_ref(),
            dets.as_ref(),
            0.0,
            0.0,
            Gating::Auto,
            &mut OverlapScratch::default(),
            &mut c,
        );
        c
    }

    fn boxes(rng: &mut Rng, n: usize) -> (Boxes, Vec<[f32; 4]>) {
        let raw: Vec<[f32; 4]> = (0..n).map(|_| rng.bbox()).collect();
        let mut out = Boxes::default();
        for &b in &raw {
            out.push(b);
        }
        (out, raw)
    }

    /// Equations of the paper, in f64.
    fn bbsi_f64(a: [f32; 4], b: [f32; 4]) -> f64 {
        let [a1, a2, a3, a4] = a.map(f64::from);
        let [b1, b2, b3, b4] = b.map(f64::from);
        let ow = (a3.min(b3) - a1.max(b1)).max(0.0);
        let oh = (a4.min(b4) - a2.max(b2)).max(0.0);
        let (wa, ha, wb, hb) = (a3 - a1, a4 - a2, b3 - b1, b4 - b2);
        let iou = ow * oh / (wa * ha + wb * hb - ow * oh);
        let cw = a3.max(b3) - a1.min(b1);
        let ch = a4.max(b4) - a2.min(b2);
        let sc = (f64::midpoint(a1, a3) - f64::midpoint(b1, b3)).abs()
            + (f64::midpoint(a2, a4) - f64::midpoint(b2, b4)).abs();
        (iou - sc / (cw + ch) + oh / (oh + (ha - hb).abs()) + ow / (ow + (wa - wb).abs())) / 3.0
    }

    #[test]
    fn bbsi_matches_f64() {
        let mut rng = Rng(1);
        let (tracks, a) = boxes(&mut rng, 40);
        let (dets, b) = boxes(&mut rng, 50);
        let mut c = pairs(&tracks, &dets);
        bbsi(tracks.as_ref(), dets.as_ref(), &mut c);
        assert!(c.col.len() > 100);
        for (row, &a) in a.iter().enumerate() {
            for k in c.row_start[row] as usize..c.row_start[row + 1] as usize {
                let expected = bbsi_f64(a, b[c.col[k] as usize]);
                assert!((f64::from(c.gain[k]) - expected).abs() < 1e-5);
            }
        }
    }

    /// The vertical overlap of the contract, in f64.
    fn height_overlap_f64(a: [f32; 4], b: [f32; 4]) -> f64 {
        let (b1, b2, b3, b4) = (a[1], a[3], b[1], b[3]);
        let inter = f64::from((b2.min(b4) - b1.max(b3)).max(0.0));
        let union = f64::from(b2.max(b4) - b1.min(b3));
        if union <= 0.0 {
            0.0
        } else {
            (inter / union).clamp(0.0, 1.0)
        }
    }

    #[test]
    fn height_overlap_matches_f64() {
        let mut rng = Rng(3);
        let (tracks, a) = boxes(&mut rng, 40);
        let (dets, b) = boxes(&mut rng, 50);
        let mut c = pairs(&tracks, &dets);
        let before = c.gain.clone();
        multiply_height_overlap(tracks.as_ref(), dets.as_ref(), &mut c);
        assert!(c.col.len() > 100);
        for (row, &a) in a.iter().enumerate() {
            for k in c.row_start[row] as usize..c.row_start[row + 1] as usize {
                let hiou = height_overlap_f64(a, b[c.col[k] as usize]);
                let expected = f64::from(before[k]) * hiou;
                assert!((f64::from(c.gain[k]) - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn height_overlap_is_zero_when_boxes_do_not_share_y() {
        let tracks = Boxes {
            x1: vec![0.0],
            y1: vec![0.0],
            x2: vec![10.0],
            y2: vec![10.0],
        };
        let dets = Boxes {
            x1: vec![0.0],
            y1: vec![20.0],
            x2: vec![10.0],
            y2: vec![30.0],
        };
        let mut c = pairs(&tracks, &dets);
        // IoU has no pair either, so make one by hand.
        c.reset(1);
        c.col.push(0);
        c.gain.push(0.5);
        c.finish_row();
        multiply_height_overlap(tracks.as_ref(), dets.as_ref(), &mut c);
        assert_eq!(c.gain, [0.0]);
    }

    #[test]
    fn confidence_adds_the_score_gap_and_follows_row_maps() {
        let mut c = Candidates::default();
        c.reset(2);
        c.col.extend([0, 1]);
        c.gain.extend([0.4, 0.5]);
        c.finish_row();
        // Candidate row 0 is track row 1, whose score is 0.9. Detection columns
        // map to detection rows 1 and 0, with scores 0.6 and 0.9.
        add_confidence(
            &[0.2, 0.9],
            Some(&[1]),
            &[0.9, 0.6],
            Some(&[1, 0]),
            0.25,
            &mut c,
        );
        assert!((c.gain[0] - (0.4 + 0.25 * (1.0 - 0.3))).abs() < 1e-7);
        assert!((c.gain[1] - 0.75).abs() < 1e-7);
    }

    #[test]
    fn the_angle_is_accurate_everywhere() {
        let check = |x: f64, y: f64| {
            let got = f64::from(angle(y as f32, x as f32));
            let expected = f64::from((y as f32).abs()).atan2(f64::from(x as f32));
            assert!((got - expected).abs() < 6e-7, "{x} {y}: {got} {expected}");
        };
        for i in 0..=100_000 {
            let turn = std::f64::consts::TAU * f64::from(i) / 100_000.0;
            for length in [1e-12, 1.0, 1e12] {
                check(length * turn.cos(), length * turn.sin());
            }
        }
        // Next to 0, a quarter turn and a half turn.
        for tiny in [1e-30, 1e-9, 1e-7, 3e-4] {
            for (x, y) in [(1.0, tiny), (-1.0, tiny), (tiny, 1.0), (-tiny, 1.0)] {
                check(x, y);
                check(x, -y);
            }
        }
        for (x, y) in [(0.0, 0.0), (-0.0, 0.0), (-0.0, -0.0)] {
            assert_eq!(angle(y, x), 0.0);
        }
    }

    /// The angle of the contract, in f64.
    fn expected_angle(seen: &[[f32; 4]], det: [f32; 4], steps: usize, min_shift: f64) -> f64 {
        let at = |b: [f32; 4]| center(Observation { bbox: b, time: 0.0 });
        // Newest first.
        let o = |k: usize| at(seen[seen.len() - 1 - k.min(seen.len() - 1)]);
        let u = (o(0).0 - o(steps).0, o(0).1 - o(steps).1);
        let v = (at(det).0 - o(steps - 1).0, at(det).1 - o(steps - 1).1);
        let [x1, y1, x2, y2] = seen[seen.len() - 1].map(f64::from);
        let length = |d: (f64, f64)| (d.0 / (x2 - x1)).hypot(d.1 / (y2 - y1));
        if length(u).min(length(v)) < min_shift || length(u) * length(v) == 0.0 {
            0.0
        } else {
            (u.0 * v.1 - u.1 * v.0).abs().atan2(u.0 * v.0 + u.1 * v.1)
        }
    }

    #[test]
    fn the_penalty_uses_the_right_observations() {
        let noise = Noise {
            q_pos: 0.0,
            q_vel: 0.0,
            r: 1.0,
            var_pos: 0.0,
            var_vel: 0.0,
        };
        let mut rng = Rng(2);
        let steps = 3;
        let mut tracks = Tracks::with_history(20, steps + 1, false);
        let mut seen = Vec::new();
        let mut current = Boxes::default();
        for row in 0..20 {
            let mut all = vec![rng.bbox()];
            tracks.add(all[0], 0.9, 0, 0, 0.0, noise).unwrap();
            for _ in 0..row % 7 {
                let b = rng.bbox();
                let mut one = Boxes::default();
                one.push(b);
                tracks.observe(&[row], one.as_ref(), &[0], 1.0);
                all.push(b);
            }
            current.push(*all.last().unwrap());
            seen.push(all);
        }
        let (dets, b) = boxes(&mut rng, 30);
        // Every other track, as a stage that takes some of them would.
        let rows: Vec<u32> = (0..20).step_by(2).collect();
        let mut subset = Boxes::default();
        for &row in &rows {
            let i = row as usize;
            subset.push(*seen[i].last().unwrap());
        }
        for min_shift in [0.0, 1.0, 3.0] {
            let mut c = pairs(&subset, &dets);
            let before = c.gain.clone();
            add_direction(
                &tracks,
                Some(&rows),
                dets.as_ref(),
                Direction {
                    per_radian: 0.5,
                    steps,
                    min_shift,
                },
                &mut DirectionScratch::default(),
                &mut c,
            );
            assert!(c.col.len() > 30);
            for (i, &row) in rows.iter().enumerate() {
                for k in c.row_start[i] as usize..c.row_start[i + 1] as usize {
                    let det = b[c.col[k] as usize];
                    let angle =
                        expected_angle(&seen[row as usize], det, steps, f64::from(min_shift));
                    let similarity = f64::from(before[k]);
                    let expected = (similarity - 0.5 * angle).max(similarity / 1000.0);
                    assert!((f64::from(c.gain[k]) - expected).abs() < 1e-6, "row {row}");
                }
            }
        }
    }

    /// A pair with a tiny similarity, behind a track that moves away from it, keeps a
    /// value above 0, so it can still be matched.
    #[test]
    fn a_direction_keeps_a_tiny_pair_above_zero() {
        let noise = Noise {
            q_pos: 0.0,
            q_vel: 0.0,
            r: 1.0,
            var_pos: 0.0,
            var_vel: 0.0,
        };
        // A track moving in +x, and a detection behind it that overlaps it: IoU 1/3.
        let mut tracks = Tracks::with_history(1, 2, false);
        tracks
            .add([0.0, 0.0, 10.0, 10.0], 0.9, 0, 0, 0.0, noise)
            .unwrap();
        let mut seen = Boxes::default();
        seen.push([10.0, 0.0, 20.0, 10.0]);
        tracks.observe(&[0], seen.as_ref(), &[0], 1.0);
        let mut dets = Boxes::default();
        dets.push([5.0, 0.0, 15.0, 10.0]);
        let mut c = pairs(&seen, &dets);
        assert_eq!(c.gain.len(), 1);
        // Similarity IoU times a score of 1e-42, so 3.3e-43 in f32.
        c.gain[0] *= 1e-42;
        add_direction(
            &tracks,
            None,
            dets.as_ref(),
            Direction {
                per_radian: 0.2,
                steps: 1,
                min_shift: 0.0,
            },
            &mut DirectionScratch::default(),
            &mut c,
        );
        assert!(c.gain[0] >= f32::from_bits(1), "{}", c.gain[0]);
    }
}
