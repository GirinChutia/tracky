//! Reading a frame of detections into one array per field.

// The checks use `&` on purpose: a branch per comparison would stop the loop
// from vectorising.
#![allow(clippy::needless_bitwise_bool, clippy::manual_range_contains)]

use tracky_core::boxes::{Boxes, OrientedBoxes};
use tracky_core::oriented::{aabb_half_extents, normalize_angle};

use crate::error::Error;

/// Most numbers in one embedding row.
pub(crate) const MOST_WIDTH: usize = 8192;

/// Largest coordinate, in pixels, in absolute value.
pub(crate) const LARGEST_COORDINATE: f32 = 1e6;
/// Largest class in absolute value: every whole `f32` up to here is exact.
const LARGEST_CLASS: f32 = 16_777_216.0;

/// The embeddings of a frame: one row of `dim` numbers for each row of the detections,
/// in order, rejected or dropped rows included.
#[derive(Clone, Copy, Debug)]
pub struct EmbeddingInput<'a> {
    /// Numbers per row.
    pub dim: usize,
    /// `rows * dim` numbers, row after row.
    pub values: &'a [f32],
}

/// The detections of one frame, without the invalid ones.
#[derive(Debug, Default)]
pub(crate) struct Detections {
    pub(crate) boxes: Boxes,
    pub(crate) oriented_boxes: OrientedBoxes,
    pub(crate) score: Vec<f32>,
    pub(crate) class_id: Vec<i32>,
    /// Input row of each detection. Only filled if some were dropped.
    source: Vec<u32>,
    pub(crate) dropped: usize,
}

impl Detections {
    pub(crate) fn len(&self) -> usize {
        self.score.len()
    }

    /// Row of detection `i` in the input.
    pub(crate) fn source(&self, i: usize) -> i32 {
        if self.dropped == 0 {
            i as i32
        } else {
            self.source[i] as i32
        }
    }

    /// Replace the contents with `rows`, flat rows of
    /// `x1, y1, x2, y2, score, class_id`.
    pub(crate) fn read(&mut self, rows: &[f32], drop_invalid: bool) -> Result<(), Error> {
        let n = rows.len() / 6;
        if rows.len() % 6 != 0 || i32::try_from(n).is_err() {
            return Err(Error::Shape { values: rows.len() });
        }
        let Boxes { x1, y1, x2, y2 } = &mut self.boxes;
        for v in [&mut *x1, y1, x2, y2, &mut self.score] {
            v.resize(n, 0.0);
        }
        self.class_id.resize(n, 0);
        self.dropped = 0;

        let (x1, y1) = (&mut x1[..n], &mut y1[..n]);
        let (x2, y2) = (&mut x2[..n], &mut y2[..n]);
        let score = &mut self.score[..n];
        let class_id = &mut self.class_id[..n];
        // No branch per row: nearly every frame is wholly valid.
        let mut all_valid = true;
        for (i, row) in rows.chunks_exact(6).enumerate().take(n) {
            let row: &[f32; 6] = row.try_into().expect("chunks of 6");
            [x1[i], y1[i], x2[i], y2[i], score[i]] = [row[0], row[1], row[2], row[3], row[4]];
            class_id[i] = row[5] as i32;
            all_valid &= valid_box(row) & valid_score(row[4]) & valid_class(row[5]);
        }
        if all_valid {
            Ok(())
        } else {
            self.sort_out(rows, drop_invalid)
        }
    }

    /// Replace the contents with `rows`, flat rows of
    /// `cx, cy, w, h, angle, score, class_id`, for an oriented geometry.
    pub(crate) fn read_oriented(&mut self, rows: &[f32], drop_invalid: bool) -> Result<(), Error> {
        let n = rows.len() / 7;
        if rows.len() % 7 != 0 || i32::try_from(n).is_err() {
            return Err(Error::ShapeOriented { values: rows.len() });
        }
        let boxes = &mut self.oriented_boxes;
        for v in [
            &mut boxes.cx,
            &mut boxes.cy,
            &mut boxes.w,
            &mut boxes.h,
            &mut boxes.angle,
            &mut boxes.x1,
            &mut boxes.y1,
            &mut boxes.x2,
            &mut boxes.y2,
            &mut self.score,
        ] {
            v.resize(n, 0.0);
        }
        self.class_id.resize(n, 0);
        self.dropped = 0;

        let score = &mut self.score[..n];
        let class_id = &mut self.class_id[..n];
        let mut all_valid = true;
        for (i, row) in rows.chunks_exact(7).enumerate().take(n) {
            let row: &[f32; 7] = row.try_into().expect("chunks of 7");
            store_oriented(boxes, i, row);
            score[i] = row[5];
            class_id[i] = row[6] as i32;
            all_valid &= valid_oriented(row) & valid_score(row[5]) & valid_class(row[6]);
        }
        if all_valid {
            Ok(())
        } else {
            self.sort_out_oriented(rows, drop_invalid)
        }
    }

    /// The rare case of a frame with invalid rows: name the first, or drop all.
    #[cold]
    fn sort_out(&mut self, rows: &[f32], drop_invalid: bool) -> Result<(), Error> {
        self.source.clear();
        for (row, values) in rows.chunks_exact(6).enumerate() {
            let values: &[f32; 6] = values.try_into().expect("chunks of 6");
            let [x1, y1, x2, y2, score, class] = *values;
            let error = if !valid_box(values) {
                Error::InvalidBox {
                    row,
                    values: [x1, y1, x2, y2],
                }
            } else if !valid_score(score) {
                Error::InvalidScore { row, score }
            } else if !valid_class(class) {
                Error::InvalidClass { row, class }
            } else {
                let kept = self.source.len();
                let b = &mut self.boxes;
                [b.x1[kept], b.y1[kept], b.x2[kept], b.y2[kept]] = [x1, y1, x2, y2];
                self.score[kept] = score;
                self.class_id[kept] = class as i32;
                self.source.push(row as u32);
                continue;
            };
            if !drop_invalid {
                return Err(error);
            }
        }
        let kept = self.source.len();
        self.dropped = rows.len() / 6 - kept;
        let b = &mut self.boxes;
        for v in [&mut b.x1, &mut b.y1, &mut b.x2, &mut b.y2, &mut self.score] {
            v.truncate(kept);
        }
        self.class_id.truncate(kept);
        Ok(())
    }

    /// The invalid-row path for an oriented frame.
    #[cold]
    fn sort_out_oriented(&mut self, rows: &[f32], drop_invalid: bool) -> Result<(), Error> {
        self.source.clear();
        for (row, values) in rows.chunks_exact(7).enumerate() {
            let values: &[f32; 7] = values.try_into().expect("chunks of 7");
            let [cx, cy, w, h, angle, score, class] = *values;
            let error = if !valid_oriented_box(values) {
                Error::InvalidOrientedBox {
                    row,
                    values: [cx, cy, w, h, angle],
                }
            } else if !valid_score(score) {
                Error::InvalidScore { row, score }
            } else if !valid_class(class) {
                Error::InvalidClass { row, class }
            } else {
                let kept = self.source.len();
                store_oriented(&mut self.oriented_boxes, kept, values);
                self.score[kept] = score;
                self.class_id[kept] = class as i32;
                self.source.push(row as u32);
                continue;
            };
            if !drop_invalid {
                return Err(error);
            }
        }
        let kept = self.source.len();
        self.dropped = rows.len() / 7 - kept;
        let b = &mut self.oriented_boxes;
        for v in [
            &mut b.cx,
            &mut b.cy,
            &mut b.w,
            &mut b.h,
            &mut b.angle,
            &mut b.x1,
            &mut b.y1,
            &mut b.x2,
            &mut b.y2,
            &mut self.score,
        ] {
            v.truncate(kept);
        }
        self.class_id.truncate(kept);
        Ok(())
    }
}

/// Store one valid oriented row at `i`, normalizing its angle and caching its bounds.
fn store_oriented(boxes: &mut OrientedBoxes, i: usize, row: &[f32; 7]) {
    let [cx, cy, w, h, angle, _, _] = *row;
    let angle = normalize_angle(angle);
    let half = aabb_half_extents(w, h, angle);
    boxes.cx[i] = cx;
    boxes.cy[i] = cy;
    boxes.w[i] = w;
    boxes.h[i] = h;
    boxes.angle[i] = angle;
    boxes.x1[i] = cx - half[0];
    boxes.y1[i] = cy - half[1];
    boxes.x2[i] = cx + half[0];
    boxes.y2[i] = cy + half[1];
}

// The comparisons are all false for NaN, so no separate finiteness test.

fn valid_box(&[x1, y1, x2, y2, _, _]: &[f32; 6]) -> bool {
    let near = |v: f32| v.abs() <= LARGEST_COORDINATE;
    (x2 > x1) & (y2 > y1) & near(x1) & near(y1) & near(x2) & near(y2)
}

fn valid_oriented_box(&[cx, cy, w, h, angle, _, _]: &[f32; 7]) -> bool {
    let finite = [cx, cy, w, h, angle]
        .iter()
        .fold(true, |ok, v| ok & v.is_finite());
    let near = |v: f32| v.is_finite() & (v.abs() <= LARGEST_COORDINATE);
    let normalized = normalize_angle(angle);
    let half = aabb_half_extents(w, h, normalized);
    finite
        & (w > 0.0)
        & (h > 0.0)
        & near(cx - half[0])
        & near(cy - half[1])
        & near(cx + half[0])
        & near(cy + half[1])
}

fn valid_oriented(&[cx, cy, w, h, angle, _, _]: &[f32; 7]) -> bool {
    valid_oriented_box(&[cx, cy, w, h, angle, 0.0, 0.0])
}

fn valid_score(score: f32) -> bool {
    (score >= 0.0) & (score <= 1.0)
}

fn valid_class(class: f32) -> bool {
    #[allow(clippy::float_cmp)] // Exact: is it a whole number?
    let whole = class.trunc() == class;
    whole & (class.abs() <= LARGEST_CLASS)
}
