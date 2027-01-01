//! Oriented-box geometry, exact convex-polygon intersection and candidate gating.
//!
//! An oriented box is `[cx, cy, w, h, angle]`. Its width axis is
//! `u = (cos a, -sin a)` and its height axis is `v = (sin a, cos a)`, so a positive
//! angle turns the box counter-clockwise as seen in image coordinates. Intersections
//! use Sutherland-Hodgman clipping of two convex quads on fixed stack arrays, with
//! no heap allocation per pair.

use std::f64::consts::{FRAC_PI_2, PI};

pub use crate::boxes::{OrientedBoxes, OrientedBoxesRef};
use crate::candidates::Candidates;
use crate::overlap::Gating;

/// Below this many pairs `Auto` compares all pairs.
const SORT_FROM_PAIRS: usize = 4_000;
/// Below `LARGE_PAIRS`, sorting pays only below this share.
const SORT_BELOW_SHARE: f32 = 0.25;
/// From this many pairs sorting also pays in crowds.
const LARGE_PAIRS: usize = 60_000;
/// Share limit for large problems.
const SORT_BELOW_SHARE_LARGE: f32 = 0.8;

type Point = [f64; 2];

/// Half extents `[hx, hy]` of the axis-aligned bounding box of an oriented box.
#[inline]
#[must_use]
pub fn aabb_half_extents(w: f32, h: f32, angle: f32) -> [f32; 2] {
    let (sin, cos) = f64::from(angle).sin_cos();
    let hx = f64::midpoint(f64::from(w) * cos.abs(), f64::from(h) * sin.abs());
    let hy = f64::midpoint(f64::from(w) * sin.abs(), f64::from(h) * cos.abs());
    [hx as f32, hy as f32]
}

/// The axis-aligned bounds `[x1, y1, x2, y2]` of an oriented box, rounded outwards
/// so that a box with positive size never collapses to an empty bound.
#[must_use]
pub fn aabb_bounds(cx: f32, cy: f32, w: f32, h: f32, angle: f32) -> [f32; 4] {
    let (sin, cos) = f64::from(angle).sin_cos();
    let hx = f64::midpoint(f64::from(w) * cos.abs(), f64::from(h) * sin.abs());
    let hy = f64::midpoint(f64::from(w) * sin.abs(), f64::from(h) * cos.abs());
    let [x1, x2] = outward_bounds(f64::from(cx), hx);
    let [y1, y2] = outward_bounds(f64::from(cy), hy);
    [x1, y1, x2, y2]
}

/// The `f32` bounds around `center` of half extent `half`, rounded outwards.
fn outward_bounds(center: f64, half: f64) -> [f32; 2] {
    let low = lower_f32(center - half);
    let high = upper_f32(center + half);
    if half > 0.0 && low >= high {
        [next_down(low), next_up(high)]
    } else {
        [low, high]
    }
}

/// Round `value` down to an `f32`.
fn lower_f32(value: f64) -> f32 {
    let rounded = value as f32;
    if rounded.is_finite() && f64::from(rounded) > value {
        next_down(rounded)
    } else {
        rounded
    }
}

/// Round `value` up to an `f32`.
fn upper_f32(value: f64) -> f32 {
    let rounded = value as f32;
    if rounded.is_finite() && f64::from(rounded) < value {
        next_up(rounded)
    } else {
        rounded
    }
}

/// The next `f32` below `x`.
fn next_down(x: f32) -> f32 {
    if x.is_nan() {
        x
    } else if x == f32::INFINITY {
        f32::MAX
    } else if x == f32::NEG_INFINITY {
        f32::NEG_INFINITY
    } else if x == 0.0 {
        -f32::from_bits(1)
    } else if x > 0.0 {
        f32::from_bits(x.to_bits() - 1)
    } else {
        f32::from_bits(x.to_bits() + 1)
    }
}

/// The next `f32` above `x`.
fn next_up(x: f32) -> f32 {
    -next_down(-x)
}

/// Normalize an angle into `[-pi/2, pi/2)`.
///
/// The range reduction happens in `f64`; if the cast back to `f32` rounds up to
/// `pi/2`, the result becomes `-pi/2` so the upper bound stays open.
#[must_use]
pub fn normalize_angle(angle: f32) -> f32 {
    let wrapped = ((f64::from(angle) + FRAC_PI_2).rem_euclid(PI)) - FRAC_PI_2;
    let mut out = wrapped as f32;
    if out >= FRAC_PI_2 as f32 {
        out = -(FRAC_PI_2 as f32);
    }
    out
}

/// Align a detection `(w, h, angle)` to the continuous target angle.
///
/// Returns `(aligned_w, aligned_h, aligned_angle)`. Every odd quarter turn swaps
/// width and height, and the returned angle is within `pi/4` of `target`.
#[must_use]
pub fn align_oriented(target: f32, w: f32, h: f32, angle: f32) -> (f32, f32, f32) {
    let delta = f64::from(target) - f64::from(angle);
    let k = (delta / FRAC_PI_2 + 0.5).floor() as i64;
    let aligned = (f64::from(angle) + k as f64 * FRAC_PI_2) as f32;
    if k.rem_euclid(2) != 0 {
        (h, w, aligned)
    } else {
        (w, h, aligned)
    }
}

/// The four corners of an oriented box in counter-clockwise polygon order, relative
/// to `origin`.
#[inline]
fn corners([cx, cy, w, h, angle]: [f32; 5], origin: [f64; 2]) -> [Point; 4] {
    let (sin, cos) = f64::from(angle).sin_cos();
    let (cx, cy) = (f64::from(cx) - origin[0], f64::from(cy) - origin[1]);
    let hw = 0.5 * f64::from(w);
    let hh = 0.5 * f64::from(h);
    let ux = hw * cos;
    let uy = -hw * sin;
    let vx = hh * sin;
    let vy = hh * cos;
    [
        [cx - ux - vx, cy - uy - vy],
        [cx + ux - vx, cy + uy - vy],
        [cx + ux + vx, cy + uy + vy],
        [cx - ux + vx, cy - uy + vy],
    ]
}

/// Clip one polygon by the half-plane to the left of `start -> end`.
fn clip_edge(
    input: &[Point; 8],
    n_in: usize,
    start: Point,
    end: Point,
    output: &mut [Point; 8],
) -> usize {
    if n_in == 0 {
        return 0;
    }
    let ex = end[0] - start[0];
    let ey = end[1] - start[1];
    let dist = |p: Point| ex * (p[1] - start[1]) - ey * (p[0] - start[0]);
    let mut count = 0;
    let mut prev = input[n_in - 1];
    let mut d_prev = dist(prev);
    let mut prev_in = d_prev >= 0.0;
    for &cur in &input[..n_in] {
        let d_cur = dist(cur);
        let cur_in = d_cur >= 0.0;
        if prev_in != cur_in && d_prev != 0.0 && d_cur != 0.0 {
            let t = d_prev / (d_prev - d_cur);
            if count < 8 {
                output[count] = [
                    prev[0] + t * (cur[0] - prev[0]),
                    prev[1] + t * (cur[1] - prev[1]),
                ];
                count += 1;
            }
        }
        if cur_in && count < 8 {
            output[count] = cur;
            count += 1;
        }
        prev = cur;
        d_prev = d_cur;
        prev_in = cur_in;
    }
    count
}

/// Sutherland-Hodgman intersection of two convex quads, on stack buffers.
fn clip_quads(a: [Point; 4], b: [Point; 4]) -> ([Point; 8], usize) {
    let mut front = [[0.0_f64; 2]; 8];
    let mut back = [[0.0_f64; 2]; 8];
    front[..4].copy_from_slice(&a);
    let mut count = 4;
    for edge in 0..4 {
        count = clip_edge(&front, count, b[edge], b[(edge + 1) % 4], &mut back);
        std::mem::swap(&mut front, &mut back);
        if count < 3 {
            return (front, 0);
        }
    }
    (front, count)
}

fn polygon_area(points: &[Point; 8], count: usize) -> f64 {
    if count < 3 {
        return 0.0;
    }
    let mut twice = 0.0_f64;
    for i in 0..count {
        let j = (i + 1) % count;
        twice += points[i][0] * points[j][1] - points[i][1] * points[j][0];
    }
    0.5 * twice.abs()
}

/// Area and axis-aligned bounds `[min_x, min_y, max_x, max_y]` of the intersection
/// polygon, or `None` when the boxes do not overlap with positive area.
pub(crate) fn intersection_metrics(a: [f32; 5], b: [f32; 5]) -> Option<(f64, [f64; 4])> {
    let origin = [f64::from(a[0]), f64::from(a[1])];
    let (poly, count) = clip_quads(corners(a, origin), corners(b, origin));
    let area = polygon_area(&poly, count);
    if count < 3 || area <= 0.0 {
        return None;
    }
    let mut min_x = poly[0][0];
    let mut min_y = poly[0][1];
    let mut max_x = poly[0][0];
    let mut max_y = poly[0][1];
    for p in &poly[1..count] {
        if p[0] < min_x {
            min_x = p[0];
        }
        if p[0] > max_x {
            max_x = p[0];
        }
        if p[1] < min_y {
            min_y = p[1];
        }
        if p[1] > max_y {
            max_y = p[1];
        }
    }
    Some((
        area,
        [
            min_x + origin[0],
            min_y + origin[1],
            max_x + origin[0],
            max_y + origin[1],
        ],
    ))
}

/// Exact intersection-over-union of two oriented boxes, `[cx, cy, w, h, angle]`.
///
/// Touching or disjoint boxes give `0.0`; identical boxes give `1.0`.
#[must_use]
pub fn oriented_iou(a: [f32; 5], b: [f32; 5]) -> f32 {
    let Some((inter, _)) = intersection_metrics(a, b) else {
        return 0.0;
    };
    let union = f64::from(a[2]) * f64::from(a[3]) + f64::from(b[2]) * f64::from(b[3]) - inter;
    if union > 0.0 {
        (inter / union).clamp(0.0, 1.0) as f32
    } else {
        0.0
    }
}

/// Exact oriented intersection area and its bounding box.
///
/// Returns `(intersection_area, [min_x, min_y, max_x, max_y])`, or `None` when the
/// boxes only touch or are disjoint.
#[must_use]
pub fn oriented_intersection_aabb(a: [f32; 5], b: [f32; 5]) -> Option<(f32, [f32; 4])> {
    intersection_metrics(a, b).map(|(area, bounds)| {
        (
            area as f32,
            [
                bounds[0] as f32,
                bounds[1] as f32,
                bounds[2] as f32,
                bounds[3] as f32,
            ],
        )
    })
}

fn scaled(a: [f32; 5], scale: f32) -> [f32; 5] {
    [a[0], a[1], a[2] * scale, a[3] * scale, a[4]]
}

fn oriented_iou_scaled(a: [f32; 5], b: [f32; 5], scale: f32) -> f32 {
    oriented_iou(scaled(a, scale), scaled(b, scale))
}

/// Buffers for [`oriented_iou_candidates`], reused from frame to frame.
#[derive(Default)]
pub struct OrientedOverlapScratch {
    det_x1: Vec<f32>,
    det_y1: Vec<f32>,
    det_x2: Vec<f32>,
    det_y2: Vec<f32>,
    order: Vec<u64>,
    reach: Vec<f32>,
    hits: Vec<u64>,
}

fn sort_key(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits >> 31 == 0 {
        bits | 0x8000_0000
    } else {
        !bits
    }
}

fn buffered_aabb(x1: f32, y1: f32, x2: f32, y2: f32, buffer: f32) -> (f32, f32, f32, f32) {
    let dx = buffer * (x2 - x1);
    let dy = buffer * (y2 - y1);
    (x1 - dx, y1 - dy, x2 + dx, y2 + dy)
}

fn auto_sorts(tracks: OrientedBoxesRef<'_>, dets: OrientedBoxesRef<'_>, buffer: f32) -> bool {
    let pairs = tracks.len().saturating_mul(dets.len());
    if pairs < SORT_FROM_PAIRS {
        return false;
    }
    let limit = if pairs < LARGE_PAIRS {
        SORT_BELOW_SHARE
    } else {
        SORT_BELOW_SHARE_LARGE
    };
    let (mut left, mut right, mut det_widths) = (f32::INFINITY, f32::NEG_INFINITY, 0.0);
    for (&x1, &x2) in dets.x1.iter().zip(dets.x2) {
        left = if x1 < left { x1 } else { left };
        right = if x2 > right { x2 } else { right };
        det_widths += x2 - x1;
    }
    let track_widths: f32 = tracks.x1.iter().zip(tracks.x2).map(|(a, b)| b - a).sum();
    let reach = track_widths / tracks.len() as f32 + det_widths / dets.len() as f32;
    (1.0 + 2.0 * buffer) * reach < limit * (right - left)
}

/// Fill `out` with oriented pairs whose exact `IoU` is greater than `min_iou`.
///
/// `buffer` first grows every box by that fraction of its own width and height on
/// each side; gating only skips pairs on buffered AABB bounds, so `AllPairs`,
/// `Sorted` and `Auto` give bit-identical candidates.
pub fn oriented_iou_candidates(
    tracks: OrientedBoxesRef<'_>,
    dets: OrientedBoxesRef<'_>,
    min_iou: f32,
    buffer: f32,
    gating: Gating,
    scratch: &mut OrientedOverlapScratch,
    out: &mut Candidates,
) {
    debug_assert!((0.0..1.0).contains(&min_iou), "min_iou {min_iou}");
    debug_assert!(buffer >= 0.0, "buffer {buffer}");
    out.reset(dets.len());
    let sorted = match gating {
        Gating::Auto => auto_sorts(tracks, dets, buffer),
        Gating::AllPairs => false,
        Gating::Sorted => true,
    };
    if sorted {
        sorted_search(tracks, dets, min_iou, buffer, scratch, out);
    } else {
        all_pairs(tracks, dets, min_iou, buffer, scratch, out);
    }
}

fn all_pairs(
    tracks: OrientedBoxesRef<'_>,
    dets: OrientedBoxesRef<'_>,
    min_iou: f32,
    buffer: f32,
    scratch: &mut OrientedOverlapScratch,
    out: &mut Candidates,
) {
    let n = dets.len();
    scratch.det_x1.clear();
    scratch.det_y1.clear();
    scratch.det_x2.clear();
    scratch.det_y2.clear();
    for j in 0..n {
        let (x1, y1, x2, y2) =
            buffered_aabb(dets.x1[j], dets.y1[j], dets.x2[j], dets.y2[j], buffer);
        scratch.det_x1.push(x1);
        scratch.det_y1.push(y1);
        scratch.det_x2.push(x2);
        scratch.det_y2.push(y2);
    }
    let scale = 1.0 + 2.0 * buffer;
    let det_x1 = &scratch.det_x1;
    let det_y1 = &scratch.det_y1;
    let det_x2 = &scratch.det_x2;
    let det_y2 = &scratch.det_y2;
    for i in 0..tracks.len() {
        let (tx1, ty1, tx2, ty2) = buffered_aabb(
            tracks.x1[i],
            tracks.y1[i],
            tracks.x2[i],
            tracks.y2[i],
            buffer,
        );
        let track_box = [
            tracks.cx[i],
            tracks.cy[i],
            tracks.w[i],
            tracks.h[i],
            tracks.angle[i],
        ];
        for j in 0..n {
            if tx2 <= det_x1[j] || det_x2[j] <= tx1 || ty2 <= det_y1[j] || det_y2[j] <= ty1 {
                continue;
            }
            let det_box = [dets.cx[j], dets.cy[j], dets.w[j], dets.h[j], dets.angle[j]];
            let iou = oriented_iou_scaled(track_box, det_box, scale);
            if iou > min_iou {
                out.col.push(j as u32);
                out.gain.push(iou);
            }
        }
        out.finish_row();
    }
}

fn sorted_search(
    tracks: OrientedBoxesRef<'_>,
    dets: OrientedBoxesRef<'_>,
    min_iou: f32,
    buffer: f32,
    scratch: &mut OrientedOverlapScratch,
    out: &mut Candidates,
) {
    let OrientedOverlapScratch {
        det_x1,
        det_y1,
        det_x2,
        det_y2,
        order,
        reach,
        hits,
    } = scratch;
    let n = dets.len();
    det_x1.clear();
    det_y1.clear();
    det_x2.clear();
    det_y2.clear();
    order.clear();
    reach.clear();
    for j in 0..n {
        let (x1, y1, x2, y2) =
            buffered_aabb(dets.x1[j], dets.y1[j], dets.x2[j], dets.y2[j], buffer);
        det_x1.push(x1);
        det_y1.push(y1);
        det_x2.push(x2);
        det_y2.push(y2);
        order.push(u64::from(sort_key(x1)) << 32 | j as u64);
    }
    order.sort_unstable();
    let mut furthest = f32::NEG_INFINITY;
    for &key in order.iter() {
        let j = key as u32 as usize;
        furthest = if det_x2[j] > furthest {
            det_x2[j]
        } else {
            furthest
        };
        reach.push(furthest);
    }
    let scale = 1.0 + 2.0 * buffer;
    for i in 0..tracks.len() {
        let (tx1, ty1, tx2, ty2) = buffered_aabb(
            tracks.x1[i],
            tracks.y1[i],
            tracks.x2[i],
            tracks.y2[i],
            buffer,
        );
        let track_box = [
            tracks.cx[i],
            tracks.cy[i],
            tracks.w[i],
            tracks.h[i],
            tracks.angle[i],
        ];
        let first = reach.partition_point(|&r| r <= tx1);
        let mut low = 0;
        let mut high = n;
        while low < high {
            let mid = usize::midpoint(low, high);
            let j = order[mid] as u32 as usize;
            if det_x1[j] < tx2 {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let last = low;
        hits.clear();
        for &key in &order[first..last.max(first)] {
            let j = key as u32 as usize;
            if det_x1[j] >= tx2 || det_x2[j] <= tx1 || det_y1[j] >= ty2 || det_y2[j] <= ty1 {
                continue;
            }
            let det_box = [dets.cx[j], dets.cy[j], dets.w[j], dets.h[j], dets.angle[j]];
            let iou = oriented_iou_scaled(track_box, det_box, scale);
            if iou > min_iou {
                hits.push((j as u64) << 32 | u64::from(iou.to_bits()));
            }
        }
        hits.sort_unstable();
        for &pair in hits.iter() {
            out.col.push((pair >> 32) as u32);
            out.gain.push(f32::from_bits(pair as u32));
        }
        out.finish_row();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::{Boxes, OrientedBoxes};
    use crate::candidates::Candidates;
    use crate::overlap::{Gating, OverlapScratch, iou_candidates};

    const PI_F32: f32 = std::f32::consts::PI;

    fn box5(cx: f32, cy: f32, w: f32, h: f32, angle: f32) -> [f32; 5] {
        [cx, cy, w, h, angle]
    }

    #[test]
    fn angle_zero_matches_axis_aligned_iou() {
        let a: [f32; 4] = [0.0, 0.0, 10.0, 20.0];
        let b: [f32; 4] = [3.0, 5.0, 14.0, 18.0];
        let axis = {
            let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
            let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let inter = w * h;
            inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        };
        let oa = box5(5.0, 10.0, 10.0, 20.0, 0.0);
        let ob = box5(8.5, 11.5, 11.0, 13.0, 0.0);
        assert!((oriented_iou(oa, ob) - axis).abs() < 1e-5);
    }

    #[test]
    fn rotations_and_swaps_leave_the_box_unchanged() {
        let a = box5(10.0, 20.0, 30.0, 12.0, 0.4);
        assert!((oriented_iou(a, a) - 1.0).abs() < 1e-5);
        let turned = box5(10.0, 20.0, 30.0, 12.0, 0.4 + PI_F32);
        assert!((oriented_iou(a, turned) - 1.0).abs() < 1e-5);
        let swapped = box5(10.0, 20.0, 12.0, 30.0, 0.4 + std::f32::consts::FRAC_PI_2);
        assert!((oriented_iou(a, swapped) - 1.0).abs() < 1e-5);
        for angle in [0.4, -0.7, 1.2, -1.2] {
            let b = box5(10.0, 20.0, 30.0, 12.0, angle);
            let wrapped = box5(10.0, 20.0, 30.0, 12.0, angle + PI_F32);
            assert!((oriented_iou(b, wrapped) - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn touching_disjoint_and_buffered() {
        let a = box5(0.0, 0.0, 2.0, 2.0, 0.0);
        let touch = box5(2.0, 0.0, 2.0, 2.0, 0.0);
        let disjoint = box5(5.0, 5.0, 2.0, 2.0, 0.0);
        assert_eq!(oriented_iou(a, touch), 0.0);
        assert_eq!(oriented_iou(a, disjoint), 0.0);
        assert!(oriented_intersection_aabb(a, touch).is_none());
        // Buffer 0.5 turns each 2x2 box into 4x4; overlap is 3x4.
        let mut tracks = OrientedBoxes::default();
        tracks.push(a);
        let mut dets = OrientedBoxes::default();
        dets.push(touch);
        let mut c = Candidates::default();
        let mut scratch = OrientedOverlapScratch::default();
        oriented_iou_candidates(
            tracks.as_ref(),
            dets.as_ref(),
            0.0,
            0.5,
            Gating::AllPairs,
            &mut scratch,
            &mut c,
        );
        assert_eq!(c.col, [0]);
        assert!((c.gain[0] - 8.0 / 24.0).abs() < 1e-5);
    }

    #[test]
    fn normalization_and_alignment_wrap_cleanly() {
        for a in [-3.0_f32, -1.7, -0.2, 0.0, 0.5, 1.5, 2.0, 3.1, 10.0] {
            let n = normalize_angle(a);
            assert!((-std::f32::consts::FRAC_PI_2..std::f32::consts::FRAC_PI_2).contains(&n));
            let n2 = normalize_angle(n);
            assert!((n - n2).abs() < 1e-6);
        }
        let (w, h, aligned) = align_oriented(0.0, 10.0, 20.0, 0.6);
        assert_eq!((w, h), (10.0, 20.0));
        assert!((aligned - 0.6).abs() < 1e-6);
        let (w, h, aligned) = align_oriented(1.5, 10.0, 20.0, -0.2);
        assert_eq!((w, h), (20.0, 10.0));
        assert!((aligned - 1.370_796).abs() < 1e-4);
        assert!((aligned - 1.5).abs() <= std::f32::consts::FRAC_PI_4 + 1e-5);
    }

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
    }

    fn random_boxes(rng: &mut Rng, n: usize) -> OrientedBoxes {
        let mut out = OrientedBoxes::default();
        for _ in 0..n {
            out.push([
                rng.range(0.0, 100.0),
                rng.range(0.0, 100.0),
                rng.range(5.0, 40.0),
                rng.range(5.0, 40.0),
                rng.range(-1.6, 1.6),
            ]);
        }
        out
    }

    #[test]
    fn all_gatings_are_bit_identical() {
        let mut rng = Rng(42);
        let tracks = random_boxes(&mut rng, 70);
        let dets = random_boxes(&mut rng, 65);
        let mut scratch = OrientedOverlapScratch::default();
        for (min_iou, buffer) in [(0.0_f32, 0.0_f32), (0.2, 0.0), (0.1, 0.3), (0.5, 0.1)] {
            let mut reference: Option<(Vec<u32>, Vec<u32>, Vec<f32>)> = None;
            for gating in [Gating::AllPairs, Gating::Sorted, Gating::Auto] {
                let mut c = Candidates::default();
                oriented_iou_candidates(
                    tracks.as_ref(),
                    dets.as_ref(),
                    min_iou,
                    buffer,
                    gating,
                    &mut scratch,
                    &mut c,
                );
                let got = (c.row_start.clone(), c.col.clone(), c.gain.clone());
                if let Some(expected) = &reference {
                    assert_eq!(&got, expected, "{gating:?}");
                } else {
                    reference = Some(got);
                }
            }
            // Compare against a direct all-pairs scan too.
            let mut expected_rows = vec![0_u32];
            let mut expected_cols = Vec::new();
            let mut expected_gains = Vec::new();
            let scale = 1.0 + 2.0 * buffer;
            for i in 0..tracks.len() {
                let tb = [
                    tracks.cx[i],
                    tracks.cy[i],
                    tracks.w[i],
                    tracks.h[i],
                    tracks.angle[i],
                ];
                for j in 0..dets.len() {
                    let db = [dets.cx[j], dets.cy[j], dets.w[j], dets.h[j], dets.angle[j]];
                    let iou = oriented_iou_scaled(tb, db, scale);
                    if iou > min_iou {
                        expected_cols.push(j as u32);
                        expected_gains.push(iou);
                    }
                }
                expected_rows.push(expected_cols.len() as u32);
            }
            let (rows, cols, gains) = reference.unwrap();
            assert_eq!(rows, expected_rows);
            assert_eq!(cols, expected_cols);
            assert_eq!(gains, expected_gains);
        }
    }

    #[test]
    fn axis_aligned_candidates_match_box_gating() {
        let mut rng = Rng(7);
        let mut oriented_tracks = OrientedBoxes::default();
        let mut oriented_dets = OrientedBoxes::default();
        let mut tracks = Boxes::default();
        let mut dets = Boxes::default();
        for _ in 0..50 {
            let cx = rng.range(0.0, 100.0);
            let cy = rng.range(0.0, 100.0);
            let w = rng.range(5.0, 30.0);
            let h = rng.range(5.0, 30.0);
            oriented_tracks.push([cx, cy, w, h, 0.0]);
            tracks.push([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]);
        }
        for _ in 0..45 {
            let cx = rng.range(0.0, 100.0);
            let cy = rng.range(0.0, 100.0);
            let w = rng.range(5.0, 30.0);
            let h = rng.range(5.0, 30.0);
            oriented_dets.push([cx, cy, w, h, 0.0]);
            dets.push([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]);
        }
        let mut a = Candidates::default();
        let mut b = Candidates::default();
        oriented_iou_candidates(
            oriented_tracks.as_ref(),
            oriented_dets.as_ref(),
            0.2,
            0.0,
            Gating::AllPairs,
            &mut OrientedOverlapScratch::default(),
            &mut a,
        );
        iou_candidates(
            tracks.as_ref(),
            dets.as_ref(),
            0.2,
            0.0,
            Gating::AllPairs,
            &mut OverlapScratch::default(),
            &mut b,
        );
        assert_eq!(a.row_start, b.row_start);
        assert_eq!(a.col, b.col);
        for (x, y) in a.gain.iter().zip(&b.gain) {
            assert!((x - y).abs() < 2e-5, "{x} {y}");
        }
    }
}
