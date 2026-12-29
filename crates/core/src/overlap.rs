//! Which track and detection boxes overlap enough to be worth matching.
//!
//! `IoU` is the area of the intersection over the area of the union, in `f32`.
//! Both search methods run the same kernel on the same numbers, so their results
//! are bit identical and differ only in which pairs they skip.

use crate::boxes::BoxesRef;
use crate::candidates::Candidates;

/// Boxes compared per step of the kernel. Eight and sixteen were the fastest
/// widths on NEON; eight wastes less on short windows.
const LANES: usize = 8;

/// Below this many `tracks * detections` (about 63 boxes a side) `Auto`
/// compares all pairs: sorting costs more than it saves.
const SORT_FROM_PAIRS: usize = 4_000;

/// Below `LARGE_PAIRS`, `Auto` sorts if a track can reach less than this
/// share of the detections horizontally. A larger share means a crowd, where
/// skipping does not repay sorting the detections and ordering the hits.
const SORT_BELOW_SHARE: f32 = 0.25;

/// From this many pairs on (about 245 boxes a side) sorting also pays in crowds.
const LARGE_PAIRS: usize = 60_000;

/// The share limit for large problems. Above it nearly everything is in reach.
const SORT_BELOW_SHARE_LARGE: f32 = 0.8;

/// A track with more hits than this has them ordered through a bit set, which
/// is then cheaper than sorting them.
const SORT_HITS_UP_TO: usize = 32;

/// A detection wider than this many mean widths is checked against every track
/// instead of being sorted. At most a quarter of all boxes can be that wide.
const WIDE_FACTOR: f32 = 4.0;

/// How [`iou_candidates`] searches for pairs. The result is the same for all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gating {
    /// Pick by the number of pairs.
    #[default]
    Auto,
    /// Compare every track with every detection.
    AllPairs,
    /// Sort detections by left edge and compare only those within horizontal
    /// reach of each track.
    Sorted,
}

/// Buffers for [`iou_candidates`], reused from frame to frame.
#[derive(Default)]
pub struct OverlapScratch {
    dets: Lanes,
    /// Left edge (as a sortable integer) above detection index, for the sorted
    /// part.
    keys: Vec<u64>,
    /// Detections too wide to sort.
    wide: Vec<u32>,
    /// Detection index behind each position of `dets`.
    index: Vec<u32>,
    /// Largest right edge up to each sorted position.
    reach: Vec<f32>,
    cells: Cells,
    /// Pairs of one track as `detection << 32 | iou bits`, so that sorting the
    /// integers puts them in column order.
    hits: Vec<u64>,
    /// One bit per detection, for tracks with many hits. All zero between
    /// tracks.
    matched: Vec<u64>,
    /// `IoU` by detection index, valid where the bit in `matched` is set.
    iou_of: Vec<f32>,
}

/// Detections as the kernel reads them. Each run of boxes is followed by
/// `LANES` empty ones, so the kernel can always read a full step.
#[derive(Default)]
struct Lanes {
    x1: Vec<f32>,
    y1: Vec<f32>,
    x2: Vec<f32>,
    y2: Vec<f32>,
    area: Vec<f32>,
}

/// One box with its area.
#[derive(Clone, Copy)]
struct Shape {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    area: f32,
}

/// Box `i`, enlarged by `buffer` times its width and height on each side. A zero
/// buffer returns the edges unchanged.
#[inline]
fn enlarged(boxes: BoxesRef<'_>, i: usize, buffer: f32) -> Shape {
    let (x1, y1, x2, y2) = (boxes.x1[i], boxes.y1[i], boxes.x2[i], boxes.y2[i]);
    let dx = buffer * (x2 - x1);
    let dy = buffer * (y2 - y1);
    let (x1, y1, x2, y2) = (x1 - dx, y1 - dy, x2 + dx, y2 + dy);
    let area = (x2 - x1) * (y2 - y1);
    Shape {
        x1,
        y1,
        x2,
        y2,
        area,
    }
}

impl Lanes {
    fn clear(&mut self) {
        self.x1.clear();
        self.y1.clear();
        self.x2.clear();
        self.y2.clear();
        self.area.clear();
    }

    /// Room for `n` boxes and two runs of padding.
    fn reserve(&mut self, n: usize) {
        let n = n + 2 * LANES;
        self.x1.reserve(n);
        self.y1.reserve(n);
        self.x2.reserve(n);
        self.y2.reserve(n);
        self.area.reserve(n);
    }

    fn push(&mut self, b: Shape) {
        self.x1.push(b.x1);
        self.y1.push(b.y1);
        self.x2.push(b.x2);
        self.y2.push(b.y2);
        self.area.push(b.area);
    }

    /// Empty boxes have no intersection with anything, so they never match.
    fn pad(&mut self) {
        let len = self.x1.len() + LANES;
        self.x1.resize(len, 0.0);
        self.y1.resize(len, 0.0);
        self.x2.resize(len, 0.0);
        self.y2.resize(len, 0.0);
        self.area.resize(len, 0.0);
    }

    /// Calls `step(position, ious)`, in position order, for every run of
    /// `LANES` boxes from `start` in which some `IoU` with `t` exceeds
    /// `min_iou`. The last run may reach up to `LANES - 1` positions past `end`.
    #[inline]
    fn scan(
        &self,
        t: Shape,
        start: usize,
        end: usize,
        min_iou: f32,
        mut step: impl FnMut(usize, &[f32; LANES]),
    ) {
        if start >= end {
            return;
        }
        let stop = start + (end - start).next_multiple_of(LANES);
        let steps = self.x1[start..stop]
            .chunks_exact(LANES)
            .zip(self.y1[start..stop].chunks_exact(LANES))
            .zip(self.x2[start..stop].chunks_exact(LANES))
            .zip(self.y2[start..stop].chunks_exact(LANES))
            .zip(self.area[start..stop].chunks_exact(LANES));
        let mut base = start;
        for ((((x1, y1), x2), y2), area) in steps {
            let (x1, y1) = (&x1[..LANES], &y1[..LANES]);
            let (x2, y2, area) = (&x2[..LANES], &y2[..LANES], &area[..LANES]);
            let mut iou = [0.0_f32; LANES];
            let mut any = 0_u32;
            for k in 0..LANES {
                // Plain comparisons vectorise better than `f32::min` and `max`,
                // and the inputs are finite.
                let right = if t.x2 < x2[k] { t.x2 } else { x2[k] };
                let left = if t.x1 > x1[k] { t.x1 } else { x1[k] };
                let bottom = if t.y2 < y2[k] { t.y2 } else { y2[k] };
                let top = if t.y1 > y1[k] { t.y1 } else { y1[k] };
                let w = if right > left { right - left } else { 0.0 };
                let h = if bottom > top { bottom - top } else { 0.0 };
                let inter = w * h;
                iou[k] = inter / (t.area + area[k] - inter);
                any |= u32::from(iou[k] > min_iou);
            }
            // Most steps have no hit, and this skips them with one branch.
            if any != 0 {
                step(base, &iou);
            }
            base += LANES;
        }
    }
}

/// Where each track's window starts and ends, looked up by position on the x
/// axis instead of searched. The axis is cut into as many equal cells as there
/// are sorted detections.
///
/// `cell` never decreases as `x` grows: subtracting the origin, multiplying by a
/// scale that is not negative, rounding, truncating and clamping each keep the
/// order. So a right edge in an earlier cell than a track's left edge is left of
/// that edge, and a left edge in a later cell than a track's right edge is right
/// of it. The bounds are therefore safe, and at most one cell too wide.
#[derive(Default)]
struct Cells {
    /// For each cell, how many sorted positions have their reach in an earlier
    /// cell, and how many have their left edge in this cell or an earlier one.
    table: Vec<[u32; 2]>,
    origin: f32,
    scale: f32,
}

impl Cells {
    /// `reach` and `left` are the ascending reaches and left edges of the sorted
    /// detections.
    fn build(&mut self, reach: &[f32], left: &[f32]) {
        let count = left.len().max(1);
        self.origin = left.first().copied().unwrap_or(0.0);
        // Without detections, or without any extent, everything lands in the
        // first or last cell, which is still in order.
        let extent = reach.last().map_or(0.0, |&far| far - self.origin);
        self.scale = count as f32 / extent;
        self.table.clear();
        self.table.resize(count, [0; 2]);
        for (&r, &x) in reach.iter().zip(left) {
            let (r, x) = (self.cell(r), self.cell(x));
            self.table[r][0] += 1;
            self.table[x][1] += 1;
        }
        let (mut earlier, mut up_to) = (0, 0);
        for entry in &mut self.table {
            let [reaching, starting] = *entry;
            up_to += starting;
            *entry = [earlier, up_to];
            earlier += reaching;
        }
    }

    #[inline]
    fn cell(&self, x: f32) -> usize {
        // The cast saturates, and takes NaN (zero times infinity) to 0.
        (((x - self.origin) * self.scale) as usize).min(self.table.len() - 1)
    }

    /// Positions `first..last` holding every sorted detection with a right edge
    /// past `x1` and a left edge before `x2`.
    #[inline]
    fn window(&self, x1: f32, x2: f32) -> (usize, usize) {
        let first = self.table[self.cell(x1)][0];
        let last = self.table[self.cell(x2)][1];
        (first as usize, last as usize)
    }
}

/// Moves `item(k)` of every lane whose `IoU` exceeds `min_iou` to the front,
/// and returns the items with their number.
///
/// Every lane is written and only hits move on, so which lanes hit costs no
/// branch. Appending all `LANES` and truncating keeps that true for the caller.
#[inline]
fn hits_first<T: Copy + Default>(
    iou: &[f32; LANES],
    min_iou: f32,
    item: impl Fn(usize) -> T,
) -> ([T; LANES], usize) {
    let mut front = [T::default(); LANES];
    let mut count = 0;
    for (k, &value) in iou.iter().enumerate() {
        // `count <= k`, so the remainder only removes the bounds check.
        front[count % LANES] = item(k);
        count += usize::from(value > min_iou);
    }
    (front, count)
}

/// An integer that orders like the float.
fn sort_key(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits >> 31 == 0 {
        bits | 0x8000_0000
    } else {
        !bits
    }
}

/// Whether `Auto` sorts. The share of detections in horizontal reach of a track
/// is estimated as mean track width plus mean detection width over the width the
/// detections span.
fn auto_sorts(tracks: BoxesRef<'_>, dets: BoxesRef<'_>, buffer: f32) -> bool {
    let pairs = tracks.len().saturating_mul(dets.len());
    // Small problems are decided without looking at the boxes.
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

/// Fills `out` with every pair whose `IoU` is greater than `min_iou`, with the `IoU`
/// as the gain. Rows are tracks and columns are detections, ascending in each row.
///
/// `min_iou` is in `[0, 1)`, so boxes that only touch are never kept. `buffer`
/// (0 or more) first enlarges every box by that fraction of its own width and
/// height on each side. `gating` changes the speed only, never the result.
///
/// Boxes must satisfy the preconditions of [`BoxesRef`], and each set must hold
/// fewer than `u32::MAX` boxes.
pub fn iou_candidates(
    tracks: BoxesRef<'_>,
    dets: BoxesRef<'_>,
    min_iou: f32,
    buffer: f32,
    gating: Gating,
    scratch: &mut OverlapScratch,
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
        all_pairs(tracks, dets, min_iou, buffer, &mut scratch.dets, out);
    }
}

fn all_pairs(
    tracks: BoxesRef<'_>,
    dets: BoxesRef<'_>,
    min_iou: f32,
    buffer: f32,
    lanes: &mut Lanes,
    out: &mut Candidates,
) {
    let n = dets.len();
    lanes.clear();
    lanes.reserve(n);
    for j in 0..n {
        lanes.push(enlarged(dets, j, buffer));
    }
    lanes.pad();
    for i in 0..tracks.len() {
        lanes.scan(enlarged(tracks, i, buffer), 0, n, min_iou, |base, iou| {
            let (cols, count) = hits_first(iou, min_iou, |k| (base + k) as u32);
            let (gains, _) = hits_first(iou, min_iou, |k| iou[k]);
            let len = out.col.len() + count;
            out.col.extend_from_slice(&cols);
            out.col.truncate(len);
            out.gain.extend_from_slice(&gains);
            out.gain.truncate(len);
        });
        out.finish_row();
    }
}

fn sorted_search(
    tracks: BoxesRef<'_>,
    dets: BoxesRef<'_>,
    min_iou: f32,
    buffer: f32,
    scratch: &mut OverlapScratch,
    out: &mut Candidates,
) {
    let OverlapScratch {
        dets: lanes,
        keys,
        wide,
        index,
        reach,
        cells,
        hits,
        matched,
        iou_of,
    } = scratch;
    let n = dets.len();
    lanes.clear();
    keys.clear();
    wide.clear();
    index.clear();
    reach.clear();
    hits.clear();
    matched.clear();
    matched.resize(n.div_ceil(64), 0);
    iou_of.resize(n, 0.0);
    lanes.reserve(n);
    keys.reserve(n);
    wide.reserve(n);
    index.reserve(n + 2 * LANES);
    reach.reserve(n);
    hits.reserve(n + LANES);
    cells.table.reserve(n);

    let total: f32 = (0..n).map(|j| dets.x2[j] - dets.x1[j]).sum();
    let widest_sorted = WIDE_FACTOR * total / n as f32;
    for j in 0..n {
        if dets.x2[j] - dets.x1[j] > widest_sorted {
            wide.push(j as u32);
        } else {
            let left = sort_key(enlarged(dets, j, buffer).x1);
            keys.push(u64::from(left) << 32 | j as u64);
        }
    }
    keys.sort_unstable();

    // Layout: sorted boxes, padding, wide boxes, padding.
    let mut furthest = f32::NEG_INFINITY;
    for &key in keys.iter() {
        let j = key as u32;
        let b = enlarged(dets, j as usize, buffer);
        furthest = if b.x2 > furthest { b.x2 } else { furthest };
        reach.push(furthest);
        lanes.push(b);
        index.push(j);
    }
    cells.build(reach, &lanes.x1);
    lanes.pad();
    index.resize(lanes.x1.len(), 0);
    let wide_start = index.len();
    for &j in wide.iter() {
        lanes.push(enlarged(dets, j as usize, buffer));
        index.push(j);
    }
    lanes.pad();
    index.resize(lanes.x1.len(), 0);
    let wide_end = wide_start + wide.len();

    for i in 0..tracks.len() {
        let t = enlarged(tracks, i, buffer);
        // A detection overlaps horizontally only if it starts before the track
        // ends and ends after the track starts. `reach` never decreases, so it
        // bounds the start of that range.
        let (first, last) = cells.window(t.x1, t.x2);
        let mut hit = |base: usize, iou: &[f32; LANES]| {
            let ids = &index[base..base + LANES];
            let (pairs, count) = hits_first(iou, min_iou, |k| {
                u64::from(ids[k]) << 32 | u64::from(iou[k].to_bits())
            });
            let len = hits.len() + count;
            hits.extend_from_slice(&pairs);
            hits.truncate(len);
        };
        lanes.scan(t, first, last, min_iou, &mut hit);
        lanes.scan(t, wide_start, wide_end, min_iou, &mut hit);
        push_in_column_order(hits, matched, iou_of, out);
        hits.clear();
        out.finish_row();
    }
}

/// Appends the hits of one track (`detection << 32 | iou bits`, any order) to
/// `out` with ascending columns. `matched` is all zero before and after.
fn push_in_column_order(
    hits: &mut [u64],
    matched: &mut [u64],
    iou_of: &mut [f32],
    out: &mut Candidates,
) {
    if hits.len() <= SORT_HITS_UP_TO {
        hits.sort_unstable();
        for &pair in hits.iter() {
            out.col.push((pair >> 32) as u32);
            out.gain.push(f32::from_bits(pair as u32));
        }
        return;
    }
    for &pair in hits.iter() {
        let j = (pair >> 32) as usize;
        iou_of[j] = f32::from_bits(pair as u32);
        matched[j / 64] |= 1 << (j % 64);
    }
    for (w, word) in matched.iter_mut().enumerate() {
        let mut bits = std::mem::take(word);
        while bits != 0 {
            let j = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            out.col.push(j as u32);
            out.gain.push(iou_of[j]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boxes::Boxes;

    /// `SplitMix64`.
    struct Rng(u64);

    impl Rng {
        /// Uniform in `0..n`.
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) % n
        }

        fn range(&mut self, low: f32, high: f32) -> f32 {
            low + (high - low) * (self.below(1 << 20) as f32 / (1 << 20) as f32)
        }
    }

    /// `n` boxes with corners in a square of side `side` starting at `origin`,
    /// on a grid of step `grid`. A coarse grid repeats left edges and makes
    /// boxes touch. About one box in `wide_in` spans the whole square.
    fn scene(rng: &mut Rng, n: usize, origin: f32, side: f32, grid: f32, wide_in: u64) -> Boxes {
        let mut boxes = Boxes::default();
        for _ in 0..n {
            let snap = |v: f32| (v / grid).round() * grid;
            let mut x = origin + snap(rng.range(0.0, side));
            let y = origin + snap(rng.range(0.0, side));
            let mut w = snap(rng.range(10.0, 60.0)).max(grid);
            let h = snap(rng.range(10.0, 60.0)).max(grid);
            if wide_in > 0 && rng.below(wide_in) == 0 {
                x = origin;
                w = side;
            }
            boxes.push([x, y, x + w, y + h]);
        }
        boxes
    }

    type Pairs = Vec<Vec<(u32, u32)>>;

    /// Every pair, one at a time, as `(detection, iou bits)` per track.
    fn naive(t: &Boxes, d: &Boxes, min_iou: f32, buffer: f32) -> Pairs {
        let grow = |b: &Boxes, i: usize| {
            let (w, h) = (b.x2[i] - b.x1[i], b.y2[i] - b.y1[i]);
            [
                b.x1[i] - buffer * w,
                b.y1[i] - buffer * h,
                b.x2[i] + buffer * w,
                b.y2[i] + buffer * h,
            ]
        };
        let area = |b: [f32; 4]| (b[2] - b[0]) * (b[3] - b[1]);
        (0..t.x1.len())
            .map(|i| {
                let a = grow(t, i);
                let mut row = Vec::new();
                for j in 0..d.x1.len() {
                    let b = grow(d, j);
                    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
                    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
                    let iou = w * h / (area(a) + area(b) - w * h);
                    if iou > min_iou {
                        row.push((j as u32, iou.to_bits()));
                    }
                }
                row
            })
            .collect()
    }

    fn rows(c: &Candidates) -> Pairs {
        c.row_start
            .windows(2)
            .map(|r| {
                (r[0] as usize..r[1] as usize)
                    .map(|k| (c.col[k], c.gain[k].to_bits()))
                    .collect()
            })
            .collect()
    }

    fn check(
        t: &Boxes,
        d: &Boxes,
        min_iou: f32,
        buffer: f32,
        scratch: &mut OverlapScratch,
    ) -> usize {
        let expected = naive(t, d, min_iou, buffer);
        let mut out = Candidates::default();
        for gating in [Gating::AllPairs, Gating::Sorted, Gating::Auto] {
            iou_candidates(
                t.as_ref(),
                d.as_ref(),
                min_iou,
                buffer,
                gating,
                scratch,
                &mut out,
            );
            assert_eq!(out.cols, d.x1.len(), "{gating:?}");
            assert_eq!(out.rows(), t.x1.len(), "{gating:?}");
            assert_eq!(out.row_start[t.x1.len()] as usize, out.col.len());
            assert_eq!(out.col.len(), out.gain.len());
            assert_eq!(
                rows(&out),
                expected,
                "{gating:?} {}x{} min_iou {min_iou} buffer {buffer}",
                t.x1.len(),
                d.x1.len()
            );
        }
        out.col.len()
    }

    fn boxes(list: &[[f32; 4]]) -> Boxes {
        let mut b = Boxes::default();
        for &item in list {
            b.push(item);
        }
        b
    }

    /// Compares all methods with the naive one on random scenes of many sizes.
    fn random(seed: u64, origin: f32, grid: f32, wide_in: u64) {
        let mut rng = Rng(seed);
        let mut scratch = OverlapScratch::default();
        // Around the kernel step, the bit words and the `Auto` switch point.
        let sizes = [0, 1, 2, 7, 8, 9, 15, 16, 17, 62, 63, 64, 65, 130];
        let mut found = 0;
        for &n in &sizes {
            for &m in &sizes {
                let t = scene(&mut rng, n, origin, 300.0, grid, wide_in);
                let d = scene(&mut rng, m, origin, 300.0, grid, wide_in);
                for (min_iou, buffer) in [(0.0, 0.0), (0.2, 0.0), (0.5, 0.0), (0.1, 0.3)] {
                    found += check(&t, &d, min_iou, buffer, &mut scratch);
                }
            }
        }
        assert!(found > 1000, "scenes too sparse to test anything: {found}");
    }

    #[test]
    fn random_scenes() {
        random(1, 0.0, 0.01, 0);
    }

    #[test]
    fn negative_coordinates_and_repeated_edges() {
        random(2, -150.0, 5.0, 0);
    }

    #[test]
    fn large_coordinates() {
        // The float spacing here is 1/128, so edges land one step apart.
        random(3, 1.0e5, 1.0 / 128.0, 0);
        random(4, -1.0e5, 4.0, 0);
    }

    #[test]
    fn wide_boxes() {
        random(5, 0.0, 0.5, 40);
        random(6, -100.0, 0.5, 6);
    }

    #[test]
    fn one_wide_detection_is_still_found() {
        let mut rng = Rng(7);
        let t = scene(&mut rng, 100, 0.0, 1000.0, 1.0, 0);
        let mut d = scene(&mut rng, 100, 0.0, 1000.0, 1.0, 0);
        d.push([-10.0, -10.0, 1100.0, 1100.0]);
        check(&t, &d, 0.0, 0.0, &mut OverlapScratch::default());
    }

    #[test]
    fn slivers_at_large_coordinates_are_kept() {
        let base = 1.0e5_f32;
        let step = f32::from_bits(base.to_bits() + 1) - base;
        let t = boxes(&[[base, 0.0, base + 64.0, 10.0]]);
        // One float step of overlap on the left and on the right, then touching.
        let d = boxes(&[
            [base - 64.0, 0.0, base + step, 10.0],
            [base + 64.0 - step, 0.0, base + 128.0, 10.0],
            [base - 64.0, 0.0, base, 10.0],
            [base + 64.0, 0.0, base + 128.0, 10.0],
        ]);
        let mut scratch = OverlapScratch::default();
        assert_eq!(check(&t, &d, 0.0, 0.0, &mut scratch), 2);

        // The window end is rounded up to a whole kernel step, which can hide a
        // bound that is slightly too tight. Put the right-hand sliver first in
        // the second step to rule that out.
        let mut full = boxes(&[[base, 0.0, base + 64.0, 10.0]; LANES]);
        full.push([base + 64.0 - step, 0.0, base + 128.0, 10.0]);
        assert_eq!(check(&t, &full, 0.0, 0.0, &mut scratch), LANES + 1);
    }

    #[test]
    fn threshold_is_strict_and_touching_boxes_never_match() {
        let t = boxes(&[[0.0, 0.0, 2.0, 1.0]]);
        let d = boxes(&[
            [0.0, 0.0, 1.0, 1.0],
            [2.0, 0.0, 3.0, 1.0],
            [0.0, 1.0, 2.0, 2.0],
            [2.0, 1.0, 3.0, 2.0],
        ]);
        let mut scratch = OverlapScratch::default();
        assert_eq!(check(&t, &d, 0.5, 0.0, &mut scratch), 0);
        assert_eq!(check(&t, &d, 0.499, 0.0, &mut scratch), 1);
        assert_eq!(check(&t, &d, 0.0, 0.0, &mut scratch), 1);
        // A buffer makes all four overlap.
        assert_eq!(check(&t, &d, 0.0, 0.1, &mut scratch), 4);
    }

    #[test]
    fn known_values() {
        let t = boxes(&[[0.0, 0.0, 10.0, 10.0]]);
        let d = boxes(&[[20.0, 0.0, 30.0, 10.0], [5.0, 0.0, 15.0, 10.0]]);
        let mut out = Candidates::default();
        let mut scratch = OverlapScratch::default();
        for (buffer, cols, gains) in [
            (0.0, vec![1], vec![50.0 / 150.0]),
            // Each box grows to 30 by 30.
            (1.0, vec![0, 1], vec![300.0 / 1500.0, 750.0 / 1050.0]),
        ] {
            iou_candidates(
                t.as_ref(),
                d.as_ref(),
                0.0,
                buffer,
                Gating::Sorted,
                &mut scratch,
                &mut out,
            );
            assert_eq!(out.col, cols);
            assert_eq!(out.gain, gains);
        }
    }

    #[test]
    fn auto_sorts_sparse_scenes_and_not_small_crowds() {
        let mut rng = Rng(8);
        let mut sorts = |n: usize, side: f32| {
            let t = scene(&mut rng, n, 0.0, side, 1.0, 0);
            let d = scene(&mut rng, n, 0.0, side, 1.0, 0);
            auto_sorts(t.as_ref(), d.as_ref(), 0.0)
        };
        // Boxes are 10 to 60 wide, so the share is about 70 / (side + 35).
        assert!(!sorts(60, 2000.0), "too small to sort");
        assert!(sorts(64, 2000.0), "sparse");
        assert!(!sorts(100, 150.0), "crowd");
        assert!(sorts(300, 150.0), "large crowd");
        // A share near 0.55 is sorted only from `LARGE_PAIRS` on.
        assert!(sorts(245, 90.0), "large");
        assert!(!sorts(244, 90.0), "not large");
        assert!(!sorts(300, 10.0), "large, but everything in reach");
    }

    #[test]
    fn many_hits_per_track_stay_in_column_order() {
        let mut rng = Rng(9);
        let t = scene(&mut rng, 150, 0.0, 40.0, 0.5, 0);
        let d = scene(&mut rng, 200, 0.0, 40.0, 0.5, 0);
        let mut scratch = OverlapScratch::default();
        // Rows fall on both sides of the limit for sorting, over several bit words.
        assert!(check(&t, &d, 0.0, 0.0, &mut scratch) > 150 * SORT_HITS_UP_TO);
        check(&t, &d, 0.3, 0.0, &mut scratch);
    }

    /// The float `steps` representable values above (or below) `x`.
    fn nudge(x: f32, steps: i32) -> f32 {
        let key = sort_key(x).wrapping_add_signed(steps);
        f32::from_bits(if key >> 31 == 1 {
            key & 0x7FFF_FFFF
        } else {
            !key
        })
    }

    /// Looks up every stored edge, its neighbours and points far outside, and
    /// compares with a binary search: never tighter, and wider only by entries
    /// that share the query's cell.
    fn check_cells(cells: &mut Cells, mut boxes: Vec<(f32, f32)>) {
        boxes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let left: Vec<f32> = boxes.iter().map(|b| b.0).collect();
        let mut far = f32::NEG_INFINITY;
        let reach: Vec<f32> = boxes
            .iter()
            .map(|b| {
                far = far.max(b.1);
                far
            })
            .collect();
        cells.build(&reach, &left);
        assert_eq!(cells.table.len(), left.len().max(1));
        let mut queries = vec![f32::MIN, -3.0e5, -1.0, 0.0, 1.0, 3.0e5, f32::MAX];
        for &edge in left.iter().chain(&reach) {
            queries.extend([-1, 0, 1].map(|step| nudge(edge, step)));
        }
        for q in queries {
            let (first, last) = cells.window(q, q);
            let exact_first = reach.partition_point(|&r| r <= q);
            let exact_last = left.partition_point(|&x| x < q);
            assert!(first <= exact_first, "first {first} > {exact_first} at {q}");
            assert!(last >= exact_last, "last {last} < {exact_last} at {q}");
            assert!(last <= left.len());
            if left.is_empty() {
                continue;
            }
            let cell = cells.cell(q);
            assert!(
                reach[first..exact_first]
                    .iter()
                    .all(|&r| cells.cell(r) == cell)
            );
            assert!(
                left[exact_last..last]
                    .iter()
                    .all(|&x| cells.cell(x) == cell)
            );
        }
    }

    #[test]
    fn cell_lookup_never_gives_a_tight_window() {
        let mut cells = Cells::default();
        check_cells(&mut cells, vec![]);
        check_cells(&mut cells, vec![(5.0, 9.0)]);
        // No extent at all, and one float step of extent.
        check_cells(&mut cells, vec![(7.0, 7.0); 5]);
        check_cells(&mut cells, vec![(0.0, f32::from_bits(1)); 3]);
        let base = 1.0e5_f32;
        check_cells(&mut cells, vec![(base, nudge(base, 1)); 4]);
        let mut rng = Rng(10);
        for (origin, grid) in [(0.0, 0.01), (-150.0, 5.0), (1.0e5, 1.0 / 128.0)] {
            for n in [2, 9, 64, 300] {
                let b = scene(&mut rng, n, origin, 300.0, grid, 20);
                check_cells(&mut cells, b.x1.into_iter().zip(b.x2).collect());
            }
        }
    }

    #[test]
    fn tracks_outside_the_detections_and_equal_left_edges() {
        let mut scratch = OverlapScratch::default();
        let d = boxes(&[[10.0, 0.0, 20.0, 10.0]; 12]);
        let t = boxes(&[
            [-1.0e6, 0.0, -9.0e5, 10.0],
            [9.0e5, 0.0, 1.0e6, 10.0],
            [-1.0e6, 0.0, 1.0e6, 10.0],
            [19.0, 0.0, 30.0, 10.0],
            [0.0, 0.0, 11.0, 10.0],
        ]);
        assert_eq!(check(&t, &d, 0.0, 0.0, &mut scratch), 36);
    }

    #[test]
    fn sort_keys_order_like_floats() {
        let values = [
            f32::MIN,
            -1.0e5,
            -2.0,
            -1.0e-40,
            0.0,
            1.0e-40,
            2.0,
            1.0e5,
            f32::MAX,
        ];
        assert!(values.windows(2).all(|w| sort_key(w[0]) < sort_key(w[1])));
    }
}
