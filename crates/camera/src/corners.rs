//! Corners in the background, to be followed into the next image.
//!
//! The score is the Shi and Tomasi measure: the smaller eigenvalue of the 2 by 2
//! matrix of gradient products summed over a window. A corner has strong gradients
//! in two directions, so its smaller eigenvalue is large, while an edge has one
//! strong direction and a small score.

use crate::pyramid::Plane;

/// Pixels from the edge that a corner may not be in. Coarser levels then still
/// have their windows mostly inside the image.
pub const BORDER: usize = 10;

/// Half the side of the window over which gradient products are summed: 7 by 7.
const RADIUS: usize = 3;

/// The grid over the image, with its longer side first. A grid spreads corners
/// over the background instead of letting one textured spot take them all.
const GRID_LONG: usize = 24;
const GRID_SHORT: usize = 16;

/// A corner must score at least this share of the best score in the image.
const RELATIVE_QUALITY: f32 = 0.01;

/// Shrunk pixels that a box is grown by on every side. A corner's window reaches 3
/// pixels from the corner and its gradient one pixel more, so a corner closer than 4
/// pixels to a box sees its edge. Without this the outline of a moving object, just
/// outside its box, is the strongest corner on a plain background.
const BOX_MARGIN: f64 = 4.0;

/// Lanes in `largest`.
const LANES: usize = 8;

/// Buffers for the corner search, reused from frame to frame.
#[derive(Debug, Default)]
pub struct Corners {
    /// Score of every pixel, row by row, zero where no corner may be.
    scores: Vec<f32>,
    /// Gradient products `xx`, `yy`, `xy`, one image after another.
    products: Vec<f32>,
    /// The same three, summed along each row over the window's width.
    boxed: Vec<f32>,
    /// The three sums over the window's height, for one row at a time.
    row: Vec<f32>,
    /// Sums of pairs and of quads of neighbours, for one row of one product.
    pairs: Vec<f32>,
    quads: Vec<f32>,
}

impl Corners {
    /// The score of every pixel of `plane` at least `border` from its edge, row by
    /// row, with zero elsewhere. Windows are 7 by 7, so `border` below 3 counts as 3.
    pub fn scores(&mut self, plane: &Plane, border: usize) -> &[f32] {
        let (w, h) = (plane.width, plane.height);
        let n = w * h;
        let border = border.max(RADIUS);
        let Self {
            scores,
            products,
            boxed,
            row,
            pairs,
            quads,
        } = self;
        scores.clear();
        scores.resize(n, 0.0);
        if w <= 2 * border || h <= 2 * border {
            return scores;
        }
        let (x0, x1) = (border, w - border);
        let (y0, y1) = (border, h - border);
        let cols = x1 - x0;
        // The rows and columns that the windows of the region reach.
        let (ya, yb) = (y0 - RADIUS, y1 + RADIUS);
        products.resize(3 * n, 0.0);
        boxed.resize(3 * n, 0.0);
        row.resize(3 * cols, 0.0);

        let (pxx, rest) = products.split_at_mut(n);
        let (pyy, pxy) = rest.split_at_mut(n);
        for y in ya..yb {
            let r = y * w..(y + 1) * w;
            let dx = &plane.dx[r.clone()];
            let dy = &plane.dy[r.clone()];
            for (o, &a) in pxx[r.clone()].iter_mut().zip(dx) {
                *o = a * a;
            }
            for (o, &b) in pyy[r.clone()].iter_mut().zip(dy) {
                *o = b * b;
            }
            for ((o, &a), &b) in pxy[r].iter_mut().zip(dx).zip(dy) {
                *o = a * b;
            }
        }
        let products = &*products;
        // Along each row, the sum of seven neighbours, in few passes: pairs of
        // neighbours, then pairs of pairs, then a quad, a pair and one more. Each pass
        // is a plain slice loop, which the compiler vectorises.
        let span = cols + 2 * RADIUS;
        pairs.resize(span - 1, 0.0);
        quads.resize(span - 3, 0.0);
        for y in ya..yb {
            for q in 0..3 {
                let base = q * n + y * w;
                let src = &products[base + x0 - RADIUS..][..span];
                for (pair, (&a, &b)) in pairs.iter_mut().zip(src.iter().zip(&src[1..])) {
                    *pair = a + b;
                }
                for (quad, (&a, &b)) in quads.iter_mut().zip(pairs.iter().zip(&pairs[2..])) {
                    *quad = a + b;
                }
                let out = &mut boxed[base + x0..][..cols];
                for (((o, &quad), &pair), &one) in out
                    .iter_mut()
                    .zip(quads.iter())
                    .zip(pairs[4..].iter())
                    .zip(src[6..].iter())
                {
                    *o = quad + pair + one;
                }
            }
        }
        // Down each column, then the smaller eigenvalue of each pixel's matrix.
        for y in y0..y1 {
            let (sxx, rest) = row.split_at_mut(cols);
            let (syy, sxy) = rest.split_at_mut(cols);
            sxx.fill(0.0);
            syy.fill(0.0);
            sxy.fill(0.0);
            for k in 0..=2 * RADIUS {
                let r = (y + k - RADIUS) * w + x0;
                for (acc, q) in [&mut *sxx, &mut *syy, &mut *sxy].into_iter().zip(0..3) {
                    for (o, &v) in acc.iter_mut().zip(&boxed[q * n + r..][..cols]) {
                        *o += v;
                    }
                }
            }
            let out = &mut scores[y * w + x0..][..cols];
            for (((o, &a), &c), &b) in out
                .iter_mut()
                .zip(sxx.iter())
                .zip(syy.iter())
                .zip(sxy.iter())
            {
                *o = a.midpoint(c) - ((a - c) * (a - c) / 4.0 + b * b).sqrt();
            }
        }
        scores
    }

    /// Chooses corners for the next image: in each grid cell, the best pixel that is
    /// outside every box and scores at least 1 % of the best in the image.
    ///
    /// `plane` is the shrunk image, `factor` times smaller than the image that the
    /// `boxes` are given in. `boxes` holds `[x1, y1, x2, y2]` per box, in those
    /// full-size pixels. The corners are written to `out` in shrunk pixels.
    pub fn pick(&mut self, plane: &Plane, factor: usize, boxes: &[f64], out: &mut Vec<[f32; 2]>) {
        out.clear();
        let (w, h) = (plane.width, plane.height);
        self.scores(plane, BORDER);
        mask_boxes(&mut self.scores, w, h, factor, boxes);
        let best = largest(&self.scores);
        if best <= 0.0 {
            return;
        }
        let threshold = RELATIVE_QUALITY * best;
        let (nx, ny) = if w >= h {
            (GRID_LONG, GRID_SHORT)
        } else {
            (GRID_SHORT, GRID_LONG)
        };
        let (x0, x1) = (BORDER, w - BORDER);
        let (y0, y1) = (BORDER, h - BORDER);
        for j in 0..ny {
            let (ya, yb) = (y0 + j * (y1 - y0) / ny, y0 + (j + 1) * (y1 - y0) / ny);
            for i in 0..nx {
                let (xa, xb) = (x0 + i * (x1 - x0) / nx, x0 + (i + 1) * (x1 - x0) / nx);
                // The cell's largest score, then the first pixel that has it. The
                // first pass is a plain maximum, which the compiler vectorises.
                let mut cell = 0.0_f32;
                for y in ya..yb {
                    cell = cell.max(largest(&self.scores[y * w + xa..y * w + xb]));
                }
                if cell <= 0.0 || cell < threshold {
                    continue;
                }
                'found: for y in ya..yb {
                    let row = &self.scores[y * w + xa..y * w + xb];
                    // The cell's largest score is in its own cells, so `>=` finds it.
                    if let Some(i) = row.iter().position(|&s| s >= cell) {
                        out.push([(xa + i) as f32, y as f32]);
                        break 'found;
                    }
                }
            }
        }
    }
}

/// The largest value of `values`, or 0 for an empty slice. Eight lanes, so that the
/// compiler can vectorise the comparisons.
fn largest(values: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; LANES];
    let chunks = values.chunks_exact(LANES);
    let rest = chunks.remainder();
    for chunk in chunks {
        for l in 0..LANES {
            lanes[l] = lanes[l].max(chunk[l]);
        }
    }
    let tail = rest.iter().fold(0.0_f32, |m, &v| m.max(v));
    lanes.iter().fold(tail, |m, &v| m.max(v))
}

/// Sets the scores to zero for the pixels whose full-size centre is inside a box,
/// grown by `BOX_MARGIN` shrunk pixels on every side.
///
/// Masking the scores, and not only skipping corners, means that a cell still
/// yields its best pixel outside the boxes, and that the threshold ignores the
/// objects too.
fn mask_boxes(scores: &mut [f32], w: usize, h: usize, factor: usize, boxes: &[f64]) {
    let f = factor as f64;
    let c = (f - 1.0) / 2.0;
    let margin = BOX_MARGIN * f;
    for b in boxes.chunks_exact(4) {
        let (x1, y1, x2, y2) = (b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin);
        let (Some((xa, xb)), Some((ya, yb))) = (span(x1, x2, f, c, w), span(y1, y2, f, c, h))
        else {
            continue;
        };
        for y in ya..=yb {
            scores[y * w + xa..=y * w + xb].fill(0.0);
        }
    }
}

/// The indices `i` below `n` with `lo <= f * i + c <= hi`, as an inclusive range.
fn span(lo: f64, hi: f64, f: f64, c: f64, n: usize) -> Option<(usize, usize)> {
    // Clamped before the casts, so that infinite boxes are fine.
    let first = ((lo - c) / f).ceil().max(0.0);
    let last = ((hi - c) / f).floor().min(n as f64 - 1.0);
    if first <= last {
        Some((first as usize, last as usize))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::gradients;

    /// A plane with a 4 pixel checker of the given amplitude around grey 128, in the
    /// columns `from..to`, and flat grey elsewhere.
    fn checker(width: usize, height: usize, from: usize, to: usize, amplitude: f32) -> Plane {
        let mut values = vec![128.0_f32; width * height];
        for y in 20..height - 20 {
            for x in from..to {
                let sign = if (x / 4 + y / 4) % 2 == 0 { 1.0 } else { -1.0 };
                values[y * width + x] = 128.0 + amplitude * sign;
            }
        }
        let mut plane = Plane::from_values(width, height, values);
        gradients(&mut plane);
        plane
    }

    #[test]
    fn a_box_masks_its_pixels_and_four_more_on_each_side() {
        // Factor 3: shrunk pixel i has its centre at full-size 3 i + 1. The box runs
        // from x = 10 to 42, so its pixels are 3 to 13 (centres 10 to 40). Grown by 4
        // shrunk pixels, the mask runs from 0 to 17: pixel 18 has its centre at 55,
        // which is 13 full-size pixels past the box.
        let (w, h) = (40, 4);
        let mut scores = vec![1.0_f32; w * h];
        mask_boxes(&mut scores, w, h, 3, &[10.0, -10.0, 42.0, 100.0]);
        for row in scores.chunks_exact(w) {
            assert!(
                row[..18].iter().all(|&s| s.abs() < 1e-6),
                "0 to 17 are masked"
            );
            assert!(
                row[18..].iter().all(|&s| (s - 1.0).abs() < 1e-6),
                "18 and later are not"
            );
        }
    }

    #[test]
    fn a_box_covering_the_texture_leaves_no_corner() {
        let plane = checker(120, 96, 0, 120, 100.0);
        let mut corners = Vec::new();
        Corners::default().pick(&plane, 1, &[0.0, 0.0, 120.0, 96.0], &mut corners);
        assert_eq!(corners, Vec::<[f32; 2]>::new());
        Corners::default().pick(&plane, 1, &[], &mut corners);
        assert!(
            !corners.is_empty(),
            "the same texture gives corners without a box"
        );
    }

    #[test]
    fn a_corner_below_one_percent_of_the_best_is_not_taken() {
        // Strong texture in columns 20 to 69, and texture of a twentieth of its
        // amplitude in columns 90 to 139. Scores grow with the square of the amplitude,
        // so the weak texture scores 1 / 400, below the 1 % limit.
        let (w, h) = (160, 96);
        let mut values = vec![128.0_f32; w * h];
        for y in 20..h - 20 {
            for x in (20..70).chain(90..140) {
                let amplitude = if x < 70 { 100.0 } else { 5.0 };
                let sign = if (x / 4 + y / 4) % 2 == 0 { 1.0 } else { -1.0 };
                values[y * w + x] = 128.0 + amplitude * sign;
            }
        }
        let mut plane = Plane::from_values(w, h, values);
        gradients(&mut plane);
        let mut corners = Vec::new();
        Corners::default().pick(&plane, 1, &[], &mut corners);
        assert_ne!(corners, Vec::<[f32; 2]>::new());
        assert!(
            corners.iter().all(|c| c[0] < 75.0),
            "only the strong texture: {corners:?}"
        );
    }
}
