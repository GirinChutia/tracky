//! Appearance: unit vectors per track and per detection, and the comparisons
//! that use them. `f32` throughout, whole arrays at a time, no allocation once
//! the buffers have grown.

use crate::candidates::Candidates;
use crate::pairs::lower_to_best;

/// Chunk width of [`dot`] and of the sums of squares. Eight independent sums fill
/// two 4-wide vector registers, and let the compiler vectorise without reordering
/// the additions.
const LANES: usize = 8;

/// A memory result shorter than this counts as length 0 and the memory stays. A mix this
/// short comes from two nearly opposite looks, so its direction is mostly rounding noise.
/// Scaling it to length 1 multiplies the rounding of earlier steps by up to 1 / length. At
/// 0.1 that stays small. Real embeddings of one object are never nearly opposite.
const ZERO_LENGTH: f32 = 0.1;
/// Sums of squares in this range need no scaling to avoid overflow or underflow, so the
/// fast paths below take them. Ordinary embeddings are far inside it.
const SAFE_LOW: f32 = 1e-20;
const SAFE_HIGH: f32 = 1e20;

/// The sentinel slot of a row without a vector.
pub const NO_SLOT: u32 = u32::MAX;

/// Dot product of two equal-length slices.
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (chunks_a, chunks_b) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let tail: f32 = chunks_a
        .remainder()
        .iter()
        .zip(chunks_b.remainder())
        .map(|(x, y)| x * y)
        .sum();
    let mut lanes = [0.0_f32; LANES];
    for (x, y) in chunks_a.zip(chunks_b) {
        for ((lane, &x), &y) in lanes.iter_mut().zip(x).zip(y) {
            *lane += x * y;
        }
    }
    lanes.iter().sum::<f32>() + tail
}

/// Scale a row to length 1. A row of zeros has no direction, so it is left as it
/// is and `false` is returned. Values must be finite.
pub fn normalize(row: &mut [f32]) -> bool {
    // Usually the squares sum to a normal number, and one pass each for the sum and the
    // scaling is enough. `dot` sums in lanes, so this vectorises.
    let sum = dot(row, row);
    if (SAFE_LOW..=SAFE_HIGH).contains(&sum) {
        let scale = 1.0 / sum.sqrt();
        for x in row.iter_mut() {
            *x *= scale;
        }
        return true;
    }
    // Dividing by the largest value first keeps the squares finite.
    let peak = row.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    if peak == 0.0 {
        return false;
    }
    divide_all(row, peak);
    let length = dot(row, row).sqrt();
    divide_all(row, length);
    true
}

/// Divide every value by `by`, which is positive. Multiplying by the reciprocal is faster
/// and vectorises, but the reciprocal of a subnormal number is not finite in `f32`.
fn divide_all(values: &mut [f32], by: f32) {
    if by >= f32::MIN_POSITIVE {
        let scale = 1.0 / by;
        for x in values.iter_mut() {
            *x *= scale;
        }
    } else {
        for x in values.iter_mut() {
            *x /= by;
        }
    }
}

/// Sum of the squares of `old * x + new * y` over the pairs `(x, y)` of `e` and `f`, in
/// [`LANES`] sums as [`dot`] does, so that it vectorises.
fn mixed_square_sum(e: &[f32], f: &[f32], old: f32, new: f32) -> f32 {
    let (chunks_e, chunks_f) = (e.chunks_exact(LANES), f.chunks_exact(LANES));
    let tail: f32 = chunks_e
        .remainder()
        .iter()
        .zip(chunks_f.remainder())
        .map(|(&x, &y)| {
            let v = old * x + new * y;
            v * v
        })
        .sum();
    let mut lanes = [0.0_f32; LANES];
    for (x, y) in chunks_e.zip(chunks_f) {
        for ((lane, &x), &y) in lanes.iter_mut().zip(x).zip(y) {
            let v = old * x + new * y;
            *lane += v * v;
        }
    }
    lanes.iter().sum::<f32>() + tail
}

/// The memory update `e = normalized(share * e + (1 - share) * f)`, in place.
/// Returns `false` and leaves `e` as it was if the mix is shorter than
/// 0.1 (`ZERO_LENGTH`). `share` is the weight of the old memory, from 0 to 1.
pub fn mix(e: &mut [f32], f: &[f32], share: f32) -> bool {
    let (old, new) = (share, 1.0 - share);
    let sum = mixed_square_sum(e, f, old, new);
    if (SAFE_LOW..=SAFE_HIGH).contains(&sum) {
        let length = sum.sqrt();
        if length < ZERO_LENGTH {
            return false;
        }
        let scale = 1.0 / length;
        for (x, &y) in e.iter_mut().zip(f) {
            *x = (old * *x + new * y) * scale;
        }
        return true;
    }
    let peak = e
        .iter()
        .zip(f)
        .fold(0.0_f32, |m, (&x, &y)| m.max((old * x + new * y).abs()));
    if peak == 0.0 {
        return false;
    }
    let scaled_length = e
        .iter()
        .zip(f)
        .map(|(&x, &y)| {
            let v = old * x + new * y;
            let v = if peak >= f32::MIN_POSITIVE {
                v * (1.0 / peak)
            } else {
                v / peak
            };
            v * v
        })
        .sum::<f32>()
        .sqrt();
    let length = scaled_length * peak;
    if length < ZERO_LENGTH {
        return false;
    }
    let scale = 1.0 / length;
    for (x, &y) in e.iter_mut().zip(f) {
        *x = (old * *x + new * y) * scale;
    }
    true
}

/// Vectors by row, for the comparisons. A row without a vector gives `None`, and takes
/// no part in a comparison.
pub trait Rows {
    /// Numbers per vector.
    fn dim(&self) -> usize;
    /// Number of rows.
    fn count(&self) -> usize;
    /// The vector of row `i`, or `None` if it has none, or `i` is out of range.
    fn get(&self, i: usize) -> Option<&[f32]>;
}

/// One vector per row, and whether each row has one. Used for the detections of a frame
/// and for the copies that a stage makes.
#[derive(Clone, Debug, Default)]
pub struct Vectors {
    /// Numbers per row. 0 until the first vector is stored.
    pub dim: usize,
    /// All rows, `dim` numbers each, one after another.
    pub values: Vec<f32>,
    /// Whether each row has a vector.
    pub present: Vec<bool>,
}

impl Vectors {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.present.len()
    }

    /// Whether there are no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.present.is_empty()
    }

    /// The numbers of row `i`. Only meaningful if the row is present.
    #[must_use]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.values[i * self.dim..(i + 1) * self.dim]
    }

    /// Remove all rows and keep the memory.
    pub fn clear(&mut self) {
        self.values.clear();
        self.present.clear();
    }
}

impl Rows for Vectors {
    fn dim(&self) -> usize {
        self.dim
    }

    fn count(&self) -> usize {
        self.present.len()
    }

    fn get(&self, i: usize) -> Option<&[f32]> {
        (self.present.get(i) == Some(&true)).then(|| self.row(i))
    }
}

/// Storage of appearance vectors in slots. A slot holds one vector of `dim` numbers, and
/// a slot never moves: a track keeps its slot when rows before it are removed, and a freed
/// slot is reused by the next vector. Removing a track therefore moves no numbers, and
/// memory is taken only by the slots in use, or used before and kept for reuse.
#[derive(Clone, Debug, Default)]
pub struct Slots {
    /// Numbers per vector. 0 until the first use.
    dim: usize,
    /// Slot `s` is `values[s * dim..(s + 1) * dim]`.
    values: Vec<f32>,
    /// Slots that are not in use, most recently freed last.
    free: Vec<u32>,
}

impl Slots {
    /// Numbers per vector. 0 until a width is set.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Use vectors of `dim` numbers from now on. Changing the width forgets every slot,
    /// so the caller must hold no vector then.
    pub fn set_width(&mut self, dim: usize) {
        if dim != self.dim {
            self.dim = dim;
            self.values.clear();
            self.free.clear();
        }
    }

    /// A slot for a new vector. Its numbers are whatever they were, and the caller sets them.
    /// The memory grows only when no freed slot is left.
    pub fn take(&mut self) -> u32 {
        if let Some(slot) = self.free.pop() {
            return slot;
        }
        let slot = (self.values.len() / self.dim) as u32;
        self.values.resize(self.values.len() + self.dim, 0.0);
        slot
    }

    /// Give back a slot for reuse. [`NO_SLOT`] is ignored.
    pub fn release(&mut self, slot: u32) {
        if slot != NO_SLOT {
            self.free.push(slot);
        }
    }

    /// Keep only the slots used by `rows`, renumbered from 0 in row order, and
    /// update `rows` to point at them. Every other slot is freed.
    pub(crate) fn compact(&mut self, rows: &mut [u32]) {
        if self.dim == 0 {
            return;
        }
        let used = rows.iter().filter(|&&slot| slot != NO_SLOT).count();
        let mut values = Vec::with_capacity(used * self.dim);
        for slot in rows.iter_mut() {
            if *slot == NO_SLOT {
                continue;
            }
            let old = *slot as usize * self.dim;
            let new = (values.len() / self.dim) as u32;
            values.extend_from_slice(&self.values[old..old + self.dim]);
            *slot = new;
        }
        self.values = values;
        self.free.clear();
    }

    /// The numbers of `slot`.
    #[must_use]
    pub fn row(&self, slot: u32) -> &[f32] {
        let start = slot as usize * self.dim;
        &self.values[start..start + self.dim]
    }

    /// The numbers of `slot`, to set.
    pub fn row_mut(&mut self, slot: u32) -> &mut [f32] {
        let start = slot as usize * self.dim;
        &mut self.values[start..start + self.dim]
    }

    /// All numbers held, in use or free. For the tests of the memory bound.
    #[must_use]
    pub fn held(&self) -> usize {
        self.values.len()
    }

    /// Every number held, in slot order, for saving state.
    pub(crate) fn state_values(&self) -> &[f32] {
        &self.values
    }

    /// The free slots, most recently freed last, for saving state.
    pub(crate) fn state_free(&self) -> &[u32] {
        &self.free
    }

    /// Rebuild storage from checked state parts.
    pub(crate) fn from_state(dim: usize, values: Vec<f32>, free: Vec<u32>) -> Self {
        Self { dim, values, free }
    }
}

/// The vectors of the tracks of a stage's side. Row `i` is the vector in the slot `slot[i]`,
/// or none if that is [`NO_SLOT`].
#[derive(Clone, Copy, Debug)]
pub struct TrackVectors<'a> {
    /// The storage of the slots.
    pub slots: &'a Slots,
    /// The slot of each row.
    pub slot: &'a [u32],
}

impl TrackVectors<'_> {
    /// The vector of track `i`, or `None` if it has none.
    #[must_use]
    pub fn row(&self, i: usize) -> Option<&[f32]> {
        match self.slot.get(i) {
            Some(&slot) if slot != NO_SLOT => Some(self.slots.row(slot)),
            _ => None,
        }
    }
}

impl Rows for TrackVectors<'_> {
    fn dim(&self) -> usize {
        self.slots.dim()
    }

    fn count(&self) -> usize {
        self.slot.len()
    }

    fn get(&self, i: usize) -> Option<&[f32]> {
        self.row(i)
    }
}

/// Put in `out` the track and detection pairs whose appearance similarity is above `min`.
///
/// Row `i` of `out` is row `track_rows[i]` of `tracks` (row `i` if `None`), and column `j` is
/// row `det_rows[j]` of `dets`. A missing vector on either side never matches. The similarity
/// is `dot(a, b).clamp(-1.0, 1.0).max(0.0)`, and only pairs strictly above `min` are kept.
pub fn appearance_candidates(
    tracks: &impl Rows,
    track_rows: Option<&[u32]>,
    dets: &impl Rows,
    det_rows: Option<&[u32]>,
    min: f32,
    out: &mut Candidates,
) {
    let det_count = det_rows.map_or(dets.count(), <[u32]>::len);
    let track_count = track_rows.map_or(tracks.count(), <[u32]>::len);
    out.reset(det_count);
    for row in 0..track_count {
        let t = track_rows.map_or(row, |rows| rows[row] as usize);
        if let Some(a) = tracks.get(t) {
            for col in 0..det_count {
                let d = det_rows.map_or(col, |rows| rows[col] as usize);
                let Some(b) = dets.get(d) else {
                    continue;
                };
                let gain = dot(a, b).clamp(-1.0, 1.0).max(0.0);
                if gain > min {
                    out.col.push(col as u32);
                    out.gain.push(gain);
                }
            }
        }
        out.finish_row();
    }
}

/// Scratch of [`add_bonus`].
#[derive(Default)]
pub struct BonusScratch {
    /// Cosine of each candidate pair, in the order of the candidates. `NaN` where a side
    /// has no vector. Only the candidates are kept: a table of every pair would take
    /// tracks times detections floats.
    cos: Vec<f32>,
    /// Best cosines of each track over the detections of the stage.
    track_best: Vec<Best>,
    /// Best cosines of each detection over the tracks of the stage.
    det_best: Vec<Best>,
    /// The cosines of one track against every detection.
    row: Vec<f32>,
    /// Largest bonus of each detection over its candidate pairs.
    det_top: Vec<f32>,
}

/// The appearance floor: a candidate pair whose cosine distance is below
/// `max_distance` and whose similarity is above `min_iou` counts at least as
/// `1 - (1 - c) / 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    /// Cosine distance `1 - c` below which the floor applies, 0 to 2.
    pub max_distance: f32,
    /// Similarity before fading above which the floor applies, 0 to 1.
    pub min_iou: f32,
}

/// The appearance bonus of Deep OC-SORT, `(weight + (zt + zd) / 2) * max(c, 0)`. A
/// candidate pair is lowered by what it lacks to the largest bonus of its track or
/// detection, see [`add_bonus`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bonus {
    /// The constant part, 0 to 10.
    pub weight: f32,
    /// Largest gap that counts for `zt` and `zd`, 0 to 2.
    pub boost: f32,
}

/// The value the floor gives a pair of similarity `similarity` and cosine `cos`, or `None`
/// if the floor does not apply to it.
fn floored(floor: Floor, similarity: f32, cos: f32) -> Option<f32> {
    (1.0 - cos < floor.max_distance && similarity > floor.min_iou)
        .then_some(1.0 - (1.0 - cos) / 2.0)
}

/// Raise the value of each candidate pair with a vector on both sides that meets
/// [`Floor`]. Row `i` of `c` is row `track_rows[i]` of `tracks` (row `i` if `None`), and
/// column `j` is row `det_rows[j]` of `dets`. Reading through the maps means nothing is
/// copied, which matters when few pairs are candidates.
pub fn add_floor(
    tracks: &impl Rows,
    track_rows: Option<&[u32]>,
    dets: &impl Rows,
    det_rows: Option<&[u32]>,
    floor: Floor,
    c: &mut Candidates,
) {
    let mut start = 0;
    for row in 0..c.rows() {
        let end = c.row_start[row + 1] as usize;
        let t = track_rows.map_or(row, |rows| rows[row] as usize);
        for k in start..end {
            let col = c.col[k] as usize;
            let d = det_rows.map_or(col, |rows| rows[col] as usize);
            let (Some(a), Some(b)) = (tracks.get(t), dets.get(d)) else {
                continue;
            };
            let similarity = c.gain[k];
            if let Some(raised) = floored(floor, similarity, dot(a, b)) {
                c.gain[k] = similarity.max(raised);
            }
        }
        start = end;
    }
}

/// The floor of pairs whose similarity is still before fading, for `prune`: `out[k]` is the
/// value the floor gives candidate `k`, or 0 where it does not apply. A value of 0 changes
/// nothing, because a faded similarity is never negative. Arguments as in [`add_floor`].
/// Used only when fading comes between the similarity and the floor.
pub fn floor_raises(
    tracks: &impl Rows,
    track_rows: Option<&[u32]>,
    dets: &impl Rows,
    det_rows: Option<&[u32]>,
    floor: Floor,
    c: &Candidates,
    out: &mut Vec<f32>,
) {
    out.clear();
    out.resize(c.gain.len(), 0.0);
    let mut start = 0;
    for row in 0..c.rows() {
        let end = c.row_start[row + 1] as usize;
        let t = track_rows.map_or(row, |rows| rows[row] as usize);
        for k in start..end {
            let col = c.col[k] as usize;
            let d = det_rows.map_or(col, |rows| rows[col] as usize);
            if let (Some(a), Some(b)) = (tracks.get(t), dets.get(d)) {
                out[k] = floored(floor, c.gain[k], dot(a, b)).unwrap_or(0.0);
            }
        }
        start = end;
    }
}

/// Lower the value of each candidate pair with a vector on both sides by what its
/// bonus lacks to the largest bonus among the candidate pairs of its track and of its
/// detection, down to a floor above 0. The pair that looks best on both sides keeps its
/// value, and looks that do not tell the pairs apart change nothing.
///
/// A pair without a vector on a side says nothing about looks and keeps its value.
///
/// The cosines of all pairs of the stage decide `zt` and `zd`, so this
/// reads every pair, but keeps the cosine only of each candidate. `c` is pruned
/// already, so its pairs are the allowed ones. Row `i` of `c` is track `i`.
pub fn add_bonus(
    tracks: &impl Rows,
    dets: &impl Rows,
    bonus: Bonus,
    scratch: &mut BonusScratch,
    c: &mut Candidates,
) {
    let (nt, nd) = (tracks.count(), dets.count());
    debug_assert_eq!(nt, c.rows(), "one track per row of the candidates");
    let BonusScratch {
        cos,
        track_best,
        det_best,
        row,
        det_top,
    } = scratch;
    cos.clear();
    cos.resize(c.gain.len(), f32::NAN);
    track_best.clear();
    det_best.clear();
    det_best.resize(nd, Best::EMPTY);

    // One track at a time: its cosines against all detections go to one row buffer, from
    // which the candidates of this row take theirs.
    let mut start = 0;
    for i in 0..nt {
        let end = c.row_start[i + 1] as usize;
        row.clear();
        let mut best = Best::EMPTY;
        let a = tracks.get(i);
        for (j, det) in det_best.iter_mut().enumerate() {
            let value = match (a, dets.get(j)) {
                (Some(a), Some(b)) => dot(a, b),
                _ => f32::NAN,
            };
            row.push(value);
            best.push(value);
            det.push(value);
        }
        track_best.push(best);
        for k in start..end {
            cos[k] = row[c.col[k] as usize];
        }
        start = end;
    }

    let mut start = 0;
    for i in 0..nt {
        let end = c.row_start[i + 1] as usize;
        let track_gap = track_best[i].gap(bonus.boost);
        for k in start..end {
            let value = cos[k];
            if value.is_nan() {
                continue;
            }
            let col = c.col[k] as usize;
            let share = f32::midpoint(track_gap, det_best[col].gap(bonus.boost));
            // From here on `cos` holds the bonus of the pair.
            cos[k] = (bonus.weight + share) * value.max(0.0);
        }
        start = end;
    }

    lower_to_best(cos, det_top, c);
}

/// The two largest cosines of a row or column, not counting `NaN`, and how many there were.
#[derive(Clone, Copy, Debug)]
struct Best {
    first: f32,
    second: f32,
    count: usize,
}

impl Best {
    const EMPTY: Self = Self {
        first: f32::NEG_INFINITY,
        second: f32::NEG_INFINITY,
        count: 0,
    };

    fn push(&mut self, value: f32) {
        if value.is_nan() {
            return;
        }
        self.count += 1;
        if value > self.first {
            self.second = self.first;
            self.first = value;
        } else if value > self.second {
            self.second = value;
        }
    }

    /// How clearly one value stands out: the gap between the two largest, at most `boost`.
    /// With one value there is no second, and the gap is the whole boost.
    fn gap(self, boost: f32) -> f32 {
        match self.count {
            0 => 0.0,
            1 => boost,
            _ => (self.first - self.second).min(boost),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_a_plain_sum_for_every_length() {
        for n in 0..40 {
            let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos()).collect();
            let expected: f64 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            assert!((f64::from(dot(&a, &b)) - expected).abs() < 1e-5, "n = {n}");
        }
    }

    #[test]
    fn normalize_scales_to_length_one_and_keeps_zero_rows() {
        let mut row = [3.0_f32, 4.0];
        assert!(normalize(&mut row));
        assert!((row[0] - 0.6).abs() < 1e-6 && (row[1] - 0.8).abs() < 1e-6);
        let mut zero = [0.0_f32; 3];
        assert!(!normalize(&mut zero));
        assert_eq!(zero, [0.0; 3]);
        // Huge values do not overflow when squared (1.5e38 squared is infinite in f32).
        let mut huge = [1.5e38_f32, 2e38_f32];
        assert!(normalize(&mut huge));
        assert!((huge[0] - 0.6).abs() < 1e-6);
        // Tiny ones are scaled, not rounded to zero.
        let mut tiny = [3e-40_f32, 4e-40];
        assert!(normalize(&mut tiny));
        assert!((tiny[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn normalize_of_a_long_row_matches_a_plain_sum() {
        // Longer than one chunk, with a tail, so both the lanes and the remainder count.
        let row: Vec<f32> = (0..29).map(|i| (i as f32 * 0.7).sin()).collect();
        let length: f64 = row
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        let mut scaled = row.clone();
        assert!(normalize(&mut scaled));
        for (x, y) in scaled.iter().zip(&row) {
            assert!((f64::from(*x) - f64::from(*y) / length).abs() < 1e-6);
        }
    }

    #[test]
    fn mix_keeps_the_old_memory_or_stays_when_the_result_is_empty() {
        let mut e = [1.0_f32, 0.0];
        assert!(mix(&mut e, &[0.0, 1.0], 0.9));
        let length = 0.82_f32.sqrt();
        assert!((e[0] - 0.9 / length).abs() < 1e-6 && (e[1] - 0.1 / length).abs() < 1e-6);
        // Opposite vectors at equal share cancel: the memory stays.
        let mut e = [1.0_f32, 0.0];
        assert!(!mix(&mut e, &[-1.0, 0.0], 0.5));
        assert_eq!(e, [1.0, 0.0]);
    }

    #[test]
    fn mix_stays_below_the_length_limit_and_mixes_above_it() {
        // Length 0.05 (0.5 * [0.1, 0] and nothing): below 0.1, so the memory is kept.
        let mut e = [0.1_f32, 0.0];
        assert!(!mix(&mut e, &[0.0, 0.0], 0.5));
        assert_eq!(e, [0.1, 0.0]);
        // Length 0.2 (0.5 * [0.4, 0]): above 0.1, so the memory is replaced by its direction.
        let mut e = [0.4_f32, 0.0];
        assert!(mix(&mut e, &[0.0, 0.0], 0.5));
        assert_eq!(e, [1.0, 0.0]);
        // Just under and just over the limit, with a long vector so the lanes count.
        let mut long = vec![0.0_f32; 20];
        long[0] = 0.198;
        assert!(!mix(&mut long, &[0.0_f32; 20], 0.5));
        assert_eq!(long[0], 0.198);
        let mut long = vec![0.0_f32; 20];
        long[19] = 0.202;
        assert!(mix(&mut long, &[0.0_f32; 20], 0.5));
        assert!((long[19] - 1.0).abs() < 1e-6);
    }

    fn vectors(dim: usize, rows: &[Option<&[f32]>]) -> Vectors {
        let mut out = Vectors {
            dim,
            ..Vectors::default()
        };
        for row in rows {
            if let Some(v) = row {
                out.values.extend_from_slice(v);
            } else {
                out.values.extend(std::iter::repeat_n(0.0, dim));
            }
            out.present.push(row.is_some());
        }
        out
    }

    /// Candidates with every pair of two tracks and two detections.
    fn full_table(gain: [[f32; 2]; 2]) -> Candidates {
        let mut c = Candidates::default();
        c.reset(2);
        for row in gain {
            for (col, g) in row.into_iter().enumerate() {
                c.col.push(col as u32);
                c.gain.push(g);
            }
            c.finish_row();
        }
        c
    }

    #[test]
    fn floor_raises_only_close_and_overlapping_pairs() {
        let tracks = vectors(2, &[Some(&[1.0, 0.0]), Some(&[0.0, 1.0])]);
        let dets = vectors(2, &[Some(&[0.9, (1.0_f32 - 0.81).sqrt()]), None]);
        let mut c = full_table([[0.6, 0.4], [0.6, 0.6]]);
        let floor = Floor {
            max_distance: 0.25,
            min_iou: 0.5,
        };
        add_floor(&tracks, None, &dets, None, floor, &mut c);
        // Track 0 and detection 0: c = 0.9, distance 0.1, IoU 0.6 gives 0.95.
        assert!((c.gain[0] - 0.95).abs() < 1e-6);
        // Track 0 and detection 1 has no vector: unchanged.
        assert_eq!(c.gain[1], 0.4);
        // Track 1 and detection 0: c = 0.4 is too far: unchanged.
        assert_eq!(c.gain[2], 0.6);
    }

    #[test]
    fn floor_needs_the_similarity_above_min_iou() {
        let tracks = vectors(2, &[Some(&[1.0, 0.0])]);
        let dets = vectors(2, &[Some(&[1.0, 0.0])]);
        let mut c = Candidates::default();
        c.reset(1);
        c.col.push(0);
        c.gain.push(0.5);
        c.finish_row();
        add_floor(
            &tracks,
            None,
            &dets,
            None,
            Floor {
                max_distance: 0.25,
                min_iou: 0.5,
            },
            &mut c,
        );
        // Similarity 0.5 is not above 0.5, so no floor: the pair stays at 0.5.
        assert_eq!(c.gain[0], 0.5);
    }

    /// A floor at distance exactly 1.0 (cosine 0) does not apply: the limit is strict.
    #[test]
    fn floor_distance_limit_is_strict() {
        let tracks = vectors(2, &[Some(&[1.0, 0.0])]);
        let dets = vectors(2, &[Some(&[0.0, 1.0])]);
        let mut c = Candidates::default();
        c.reset(1);
        c.col.push(0);
        c.gain.push(0.3);
        c.finish_row();
        let floor = Floor {
            max_distance: 1.0,
            min_iou: 0.0,
        };
        add_floor(&tracks, None, &dets, None, floor, &mut c);
        assert_eq!(c.gain[0], 0.3);
    }

    #[test]
    fn bonus_with_two_clear_pairs() {
        let tracks = vectors(2, &[Some(&[1.0, 0.0]), Some(&[0.0, 1.0])]);
        let dets = vectors(2, &[Some(&[1.0, 0.0]), Some(&[0.0, 1.0])]);
        let mut c = full_table([[0.5, 0.5], [0.5, 0.5]]);
        let mut scratch = BonusScratch::default();
        add_bonus(
            &tracks,
            &dets,
            Bonus {
                weight: 0.75,
                boost: 0.5,
            },
            &mut scratch,
            &mut c,
        );
        // Gaps are 1, capped at 0.5: the bonus is (0.75 + 0.5) * 1 = 1.25 for the pairs of
        // cosine 1, which keep their value, and 0 for the others, which drop to the floor.
        assert_eq!(c.gain, [0.5, 0.0005, 0.0005, 0.5]);
    }

    #[test]
    fn bonus_changes_nothing_when_all_looks_are_the_same() {
        let same = vectors(2, &[Some(&[1.0, 0.0]), Some(&[1.0, 0.0])]);
        let mut c = full_table([[0.9, 0.35], [0.35, 0.1]]);
        let bonus = Bonus {
            weight: 0.75,
            boost: 0.5,
        };
        add_bonus(&same, &same, bonus, &mut BonusScratch::default(), &mut c);
        assert_eq!(c.gain, [0.9, 0.35, 0.35, 0.1]);
    }

    /// Two tracks that compete for one detection: each track has one pair, so only the
    /// detection's side can tell them apart.
    #[test]
    fn bonus_prefers_the_better_look_among_tracks_of_one_detection() {
        let tracks = vectors(2, &[Some(&[0.6, 0.8]), Some(&[1.0, 0.0])]);
        let dets = vectors(2, &[Some(&[1.0, 0.0])]);
        let mut c = Candidates::default();
        c.reset(1);
        for _ in 0..2 {
            c.col.push(0);
            c.gain.push(0.5);
            c.finish_row();
        }
        let bonus = Bonus {
            weight: 0.75,
            boost: 0.5,
        };
        add_bonus(&tracks, &dets, bonus, &mut BonusScratch::default(), &mut c);
        assert!(c.gain[0] < 0.5 && c.gain[0] > 0.0);
        assert_eq!(c.gain[1], 0.5);
    }

    #[test]
    fn floor_raises_gives_what_add_floor_adds() {
        let tracks = vectors(2, &[Some(&[1.0, 0.0]), Some(&[0.0, 1.0])]);
        let dets = vectors(2, &[Some(&[0.9, (1.0_f32 - 0.81).sqrt()]), None]);
        let floor = Floor {
            max_distance: 0.25,
            min_iou: 0.5,
        };
        let mut c = full_table([[0.6, 0.4], [0.6, 0.6]]);
        let mut raised = Vec::new();
        floor_raises(&tracks, None, &dets, None, floor, &c, &mut raised);
        // Only the pair of track 0 and detection 0 gets a value: 0.95, as `add_floor` gives it.
        assert_eq!(raised.len(), 4);
        assert!((raised[0] - 0.95).abs() < 1e-6);
        assert_eq!(&raised[1..], &[0.0, 0.0, 0.0]);
        add_floor(&tracks, None, &dets, None, floor, &mut c);
        assert_eq!(c.gain[0], 0.6_f32.max(raised[0]));
        assert_eq!(c.gain[1..], [0.4, 0.6, 0.6]);
    }

    /// The bonus of a second call with the same scratch must not see the first one's
    /// best cosines: the scratch is reused across stages and frames.
    #[test]
    fn bonus_with_a_reused_scratch_matches_a_fresh_one() {
        let bonus = Bonus {
            weight: 0.75,
            boost: 0.5,
        };
        let first_tracks = vectors(2, &[Some(&[1.0, 0.0]), Some(&[0.0, 1.0])]);
        let first_dets = vectors(2, &[Some(&[1.0, 0.0]), Some(&[0.0, 1.0])]);
        let second_tracks = vectors(2, &[Some(&[0.0, 1.0]), Some(&[1.0, 0.0])]);
        let second_dets = vectors(2, &[Some(&[0.6, 0.8]), Some(&[0.8, 0.6])]);

        let mut reused = BonusScratch::default();
        let mut c = full_table([[0.5, 0.5], [0.5, 0.5]]);
        add_bonus(&first_tracks, &first_dets, bonus, &mut reused, &mut c);
        let mut again = full_table([[0.5, 0.5], [0.5, 0.5]]);
        add_bonus(&second_tracks, &second_dets, bonus, &mut reused, &mut again);

        let mut fresh = full_table([[0.5, 0.5], [0.5, 0.5]]);
        add_bonus(
            &second_tracks,
            &second_dets,
            bonus,
            &mut BonusScratch::default(),
            &mut fresh,
        );
        assert_eq!(again.gain, fresh.gain);
    }

    #[test]
    fn a_single_candidate_stands_out_by_the_whole_boost() {
        // NaN marks a missing pair and is not counted.
        let best = |values: &[f32]| {
            let mut b = Best::EMPTY;
            for &v in values {
                b.push(v);
            }
            b
        };
        assert_eq!(best(&[0.5, f32::NAN]).gap(0.5), 0.5);
        assert_eq!(best(&[]).gap(0.5), 0.0);
        assert_eq!(best(&[0.9, 0.2]).gap(0.5), 0.5);
        assert!((best(&[0.9, 0.8]).gap(0.5) - 0.1).abs() < 1e-6);
    }

    /// The bonus of every candidate, computed the obvious way with a table of every pair.
    /// The row-by-row version must give the same numbers.
    fn dense_bonus(tracks: &Vectors, dets: &Vectors, c: &Candidates, bonus: Bonus) -> Vec<f32> {
        let (nt, nd) = (tracks.len(), dets.len());
        let cos: Vec<Vec<Option<f32>>> = (0..nt)
            .map(|i| {
                (0..nd)
                    .map(|j| {
                        (tracks.present[i] && dets.present[j])
                            .then(|| dot(tracks.row(i), dets.row(j)))
                    })
                    .collect()
            })
            .collect();
        let gap = |values: Vec<f32>| {
            let mut sorted = values;
            sorted.sort_by(|a, b| b.total_cmp(a));
            match sorted.len() {
                0 => 0.0,
                1 => bonus.boost,
                _ => (sorted[0] - sorted[1]).min(bonus.boost),
            }
        };
        let track_gap: Vec<f32> = (0..nt)
            .map(|i| gap(cos[i].iter().flatten().copied().collect()))
            .collect();
        let det_gap: Vec<f32> = (0..nd)
            .map(|j| gap((0..nt).filter_map(|i| cos[i][j]).collect()))
            .collect();
        // `(row, col, value, bonus)` of every candidate.
        let mut pairs = Vec::new();
        for row in 0..c.rows() {
            for k in c.row_start[row] as usize..c.row_start[row + 1] as usize {
                let col = c.col[k] as usize;
                let extra = cos[row][col].map(|value| {
                    let share = f32::midpoint(track_gap[row], det_gap[col]);
                    (bonus.weight + share) * value.max(0.0)
                });
                pairs.push((row, col, c.gain[k], extra));
            }
        }
        pairs
            .iter()
            .map(|&(row, col, gain, extra)| {
                extra.map_or(gain, |extra| {
                    let top = pairs
                        .iter()
                        .filter(|p| p.0 == row || p.1 == col)
                        .filter_map(|p| p.3)
                        .fold(0.0, f32::max);
                    (gain - (top - extra)).max(gain / 1000.0)
                })
            })
            .collect()
    }

    #[test]
    fn bonus_matches_the_dense_table_and_keeps_only_candidates() {
        let (nt, nd, dim) = (60, 50, 3);
        // Deterministic vectors, a few rows without one.
        let make = |n: usize, salt: f32| -> Vectors {
            let rows: Vec<Option<Vec<f32>>> = (0..n)
                .map(|i| {
                    (i % 7 != 3).then(|| {
                        let t = i as f32 * 0.37 + salt;
                        let mut v = vec![t.sin(), t.cos(), (2.0 * t).sin() + 0.1];
                        normalize(&mut v);
                        v
                    })
                })
                .collect();
            let refs: Vec<Option<&[f32]>> = rows.iter().map(|r| r.as_deref()).collect();
            vectors(dim, &refs)
        };
        let tracks = make(nt, 0.0);
        let dets = make(nd, 1.5);
        // Each track has a few candidate detections, in order.
        let mut c = Candidates::default();
        c.reset(nd);
        for i in 0..nt {
            for j in (i % 5..nd).step_by(9) {
                c.col.push(j as u32);
                c.gain.push(0.1 + 0.001 * i as f32);
            }
            c.finish_row();
        }
        let bonus = Bonus {
            weight: 0.75,
            boost: 0.5,
        };
        let expected = dense_bonus(&tracks, &dets, &c, bonus);
        let mut scratch = BonusScratch::default();
        add_bonus(&tracks, &dets, bonus, &mut scratch, &mut c);
        assert_eq!(c.gain.len(), expected.len());
        for (k, (got, want)) in c.gain.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "candidate {k}: {got} against {want}"
            );
        }
        // The scratch keeps the cosines of the candidates, not a table of every pair.
        assert!(scratch.cos.len() < nt * nd);
        assert_eq!(scratch.cos.len(), c.gain.len());
    }

    #[test]
    fn bonus_on_a_large_table_does_not_store_it() {
        // Two thousand tracks and detections, three candidates: a table of every pair would be
        // four million floats.
        let n = 2000;
        let rows: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = i as f32 * 0.01;
                [t.sin(), t.cos()]
            })
            .collect();
        let refs: Vec<Option<&[f32]>> = rows.iter().map(|r| Some(&r[..])).collect();
        let tracks = vectors(2, &refs);
        let dets = vectors(2, &refs);
        let mut c = Candidates::default();
        c.reset(n);
        for i in 0..n {
            if i == 0 || i == n / 2 || i == n - 1 {
                c.col.push((n - 1 - i) as u32);
                c.gain.push(0.5);
            }
            c.finish_row();
        }
        let mut scratch = BonusScratch::default();
        add_bonus(
            &tracks,
            &dets,
            Bonus {
                weight: 0.75,
                boost: 0.5,
            },
            &mut scratch,
            &mut c,
        );
        assert_eq!(scratch.cos.len(), 3);
        assert!(
            c.gain
                .iter()
                .all(|g| g.is_finite() && *g > 0.0 && *g <= 0.5)
        );
    }

    #[test]
    fn slots_do_not_move_and_are_reused() {
        let mut slots = Slots::default();
        slots.set_width(2);
        let a = slots.take();
        let b = slots.take();
        slots.row_mut(a).copy_from_slice(&[1.0, 2.0]);
        slots.row_mut(b).copy_from_slice(&[3.0, 4.0]);
        slots.release(a);
        assert_eq!(slots.row(b), [3.0, 4.0]);
        // The freed slot comes back first, and no memory is added.
        assert_eq!(slots.take(), a);
        assert_eq!(slots.held(), 4);
        // Only slots that were used take memory.
        assert_eq!(slots.take(), 2);
        assert_eq!(slots.held(), 6);
    }

    #[test]
    fn appearance_candidates_keeps_only_pairs_strictly_above_the_minimum() {
        let close = (0.75_f32).sqrt();
        let tracks = vectors(2, &[Some(&[1.0, 0.0]), None, Some(&[0.0, 1.0])]);
        let dets = vectors(2, &[Some(&[0.5, close]), Some(&[1.0, 0.0]), None]);
        let mut out = full_table([[0.0; 2]; 2]);
        // Selected tracks 2, 0, 1 and detections 1, 2, 0: columns count the selected detections.
        appearance_candidates(
            &tracks,
            Some(&[2, 0, 1]),
            &dets,
            Some(&[1, 2, 0]),
            0.5,
            &mut out,
        );
        assert_eq!(out.cols, 3);
        assert_eq!(out.row_start, [0, 1, 2, 2]);
        assert_eq!(out.col, [2, 0]);
        assert_eq!(out.gain.len(), 2);
        assert!((out.gain[0] - close).abs() < 1e-6);
        assert!((out.gain[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn appearance_candidates_skips_missing_and_non_positive_vectors() {
        let tracks = vectors(2, &[Some(&[2.0, 0.0]), Some(&[1.0, 0.0])]);
        let dets = vectors(
            2,
            &[
                Some(&[2.0, 0.0]),
                None,
                Some(&[-1.0, 0.0]),
                Some(&[0.0, 1.0]),
            ],
        );
        let mut out = Candidates::default();
        appearance_candidates(&tracks, None, &dets, None, 0.0, &mut out);
        assert_eq!(out.cols, 4);
        // Both rows match only detection 0: the clamp gives 1, and 0 is not above 0.
        assert_eq!(out.row_start, [0, 1, 2]);
        assert_eq!(out.col, [0, 0]);
        assert_eq!(out.gain, [1.0, 1.0]);
    }
}
