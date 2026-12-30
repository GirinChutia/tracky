//! Following corners from one image to the next: pyramidal Lucas and Kanade.
//!
//! Each corner has a 15 by 15 window. A step solves `G d = b`, where `G` is the
//! sum of gradient products over the window in the earlier image and `b` the sum
//! of intensity differences times gradients. Coarse levels start the search, and
//! each finer level begins from twice the shift of the level above.
//!
//! On the coarse levels a window can reach past the edge of the image. Only the
//! samples that read real pixels count there. Repeating the edge instead would
//! make both windows agree on the repeated part and pull the solution towards it.

use crate::pyramid::{Plane, Pyramid};

/// Half the window's side in pixels.
const RADIUS: usize = 7;
const SIDE: usize = 2 * RADIUS + 1;
const WINDOW: usize = SIDE * SIDE;
/// A window is read from a block one pixel larger, which holds the four
/// neighbours of every bilinear sample.
const BLOCK: usize = SIDE + 1;
/// Bilinear values needed around a window to take central differences at every
/// sample inside it: the window plus one pixel on each side.
const GRID: usize = SIDE + 2;
/// Source pixels needed for `GRID` bilinear columns or rows.
const SOURCE: usize = GRID + 1;
/// Real samples a window needs, at least. Half of them: a corner next to the edge
/// on a coarse level still has enough texture to follow.
const MIN_SAMPLES: usize = WINDOW / 2;

/// Steps per level at most.
const STEPS: usize = 10;
/// The finest level is done when a step is shorter than this many pixels. The
/// shift it ends with is what the corner's position is, so it sets the accuracy.
const STOP_PX: f32 = 0.03;
/// Coarser levels are done at this step length, in their own pixels. Their result
/// only starts the next finer level, which corrects it. On the synthetic warps the
/// accuracy was the same as with 0.03 everywhere, and the flow was faster.
const COARSE_STOP_PX: f32 = 0.1;
/// A window whose smaller eigenvalue is below this is too flat to follow. It is
/// the sum over the window of squared gradients, in grey levels, so noise (about
/// 2 grey levels) gives values in the hundreds.
const MIN_EIGENVALUE: f32 = 1.0;
/// A followed corner must match its window in the new image to this mean absolute
/// difference, in grey levels, or it is dropped. Random matches of natural images
/// differ by 50 or more.
const MAX_MEAN_DIFFERENCE: f32 = 20.0;

/// The gradient matrix and template of one corner at one level.
struct Template {
    value: [f32; WINDOW],
    dx: [f32; WINDOW],
    dy: [f32; WINDOW],
    /// 1 for each real sample, 0 for each sample past the edge.
    valid: [f32; WINDOW],
    /// The inverse of the gradient matrix, row by row.
    inverse: [f32; 4],
}

impl Template {
    /// The template around `p` in `level`, or `None` if the window is too flat or
    /// too little of it is in the image.
    fn new(level: &Plane, p: [f32; 2]) -> Option<Self> {
        let mut t = Self {
            value: [0.0; WINDOW],
            dx: [0.0; WINDOW],
            dy: [0.0; WINDOW],
            valid: [0.0; WINDOW],
            inverse: [0.0; 4],
        };
        let a = anchor(p, level);
        // Bilinear interpolation commutes with central differences. Every interior
        // window thus needs one bilinear value grid around it, and its gradients are
        // differences of neighbouring grid values, instead of three separate windows.
        let source_x = a.x0 - 1;
        let source_y = a.y0 - 1;
        if source_x >= 0
            && source_y >= 0
            && source_x as usize + SOURCE <= level.width
            && source_y as usize + SOURCE <= level.height
        {
            interior_template(
                level,
                source_x as usize,
                source_y as usize,
                a.fx,
                a.fy,
                &mut t,
            );
        } else {
            let count = window(&level.value, level, p, &mut t.value, &mut t.valid);
            if count < MIN_SAMPLES {
                return None;
            }
            // Samples past the edge are zero in every array, so they add nothing below.
            window_values(&level.dx, level, p, &mut t.dx);
            window_values(&level.dy, level, p, &mut t.dy);
        }
        let gxx = dot(&t.dx, &t.dx);
        let gyy = dot(&t.dy, &t.dy);
        let gxy = dot(&t.dx, &t.dy);
        let half_trace = gxx.midpoint(gyy);
        let root = ((gxx - gyy) * (gxx - gyy) / 4.0 + gxy * gxy).sqrt();
        let (smaller, larger) = (half_trace - root, half_trace + root);
        // NaN is not above the limit, so it is refused too.
        if smaller.is_nan() || smaller < MIN_EIGENVALUE {
            return None;
        }
        // The determinant as a product of the eigenvalues: no cancellation.
        let det = smaller * larger;
        t.inverse = [gyy / det, -gxy / det, -gxy / det, gxx / det];
        Some(t)
    }
}

/// Fills `t` for a window whose `SOURCE` by `SOURCE` source pixels start at
/// `(source_x, source_y)` and are all inside `level`.
fn interior_template(
    level: &Plane,
    source_x: usize,
    source_y: usize,
    fx: f32,
    fy: f32,
    t: &mut Template,
) {
    let (w, fx1, fy1) = (level.width, 1.0 - fx, 1.0 - fy);
    // Mix the source block along x, then along y, into a GRID by GRID value grid.
    let mut mixed = [0.0_f32; SOURCE * GRID];
    for r in 0..SOURCE {
        let row = &level.value[(source_y + r) * w + source_x..][..SOURCE];
        let out = &mut mixed[r * GRID..][..GRID];
        for (o, (&left, &right)) in out.iter_mut().zip(row.iter().zip(&row[1..])) {
            *o = fx1 * left + fx * right;
        }
    }
    let mut grid = [0.0_f32; GRID * GRID];
    for r in 0..GRID {
        let top = &mixed[r * GRID..][..GRID];
        let bottom = &mixed[(r + 1) * GRID..][..GRID];
        let out = &mut grid[r * GRID..][..GRID];
        for ((o, &a), &b) in out.iter_mut().zip(top).zip(bottom) {
            *o = fy1 * a + fy * b;
        }
    }
    // The 15 by 15 inner grid is the template value, and central differences of the
    // grid one pixel away give its gradients.
    for j in 0..SIDE {
        for i in 0..SIDE {
            let k = j * SIDE + i;
            let center = (j + 1) * GRID + i + 1;
            t.value[k] = grid[center];
            t.dx[k] = 0.5 * (grid[center + 1] - grid[center - 1]);
            t.dy[k] = 0.5 * (grid[center + GRID] - grid[center - GRID]);
            t.valid[k] = 1.0;
        }
    }
}

/// Lanes in a sum. Float additions are not reordered by the compiler, so a single
/// running sum is a chain of dependent adds. Eight independent lanes vectorise.
const LANES: usize = 8;

/// All ones, to sum an array with `dot`.
const ONES: [f32; WINDOW] = [1.0; WINDOW];

/// The dot product of two window arrays.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; LANES];
    for (x, y) in a.chunks_exact(LANES).zip(b.chunks_exact(LANES)) {
        for l in 0..LANES {
            lanes[l] += x[l] * y[l];
        }
    }
    let done = a.len() / LANES * LANES;
    let rest: f32 = a[done..].iter().zip(&b[done..]).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + rest
}

/// `b = sum of e * gradient` with `e = (T - J) * valid`, for both gradients, in one
/// pass. A sample past the edge has no residual, so `valid` masks it.
fn residual_sums(template: &Template, sample: &[f32; WINDOW], valid: &[f32; WINDOW]) -> (f32, f32) {
    let mut bx = [0.0_f32; LANES];
    let mut by = [0.0_f32; LANES];
    let chunks = template
        .value
        .chunks_exact(LANES)
        .zip(sample.chunks_exact(LANES))
        .zip(valid.chunks_exact(LANES))
        .zip(
            template
                .dx
                .chunks_exact(LANES)
                .zip(template.dy.chunks_exact(LANES)),
        );
    for (((t, s), m), (gx, gy)) in chunks {
        for l in 0..LANES {
            let e = (t[l] - s[l]) * m[l];
            bx[l] += e * gx[l];
            by[l] += e * gy[l];
        }
    }
    let done = WINDOW / LANES * LANES;
    for k in done..WINDOW {
        let e = (template.value[k] - sample[k]) * valid[k];
        bx[0] += e * template.dx[k];
        by[0] += e * template.dy[k];
    }
    (bx.iter().sum(), by.iter().sum())
}

/// Where a window starts in a block, and the fraction left over.
struct Anchor {
    x0: isize,
    y0: isize,
    fx: f32,
    fy: f32,
}

/// The anchor of a window centred at `q`.
fn anchor(q: [f32; 2], plane: &Plane) -> Anchor {
    // Far outside, every sample reads the edge anyway, so the clamp changes no value
    // that is used, and it keeps the conversion to an integer from overflowing.
    let limit_x = plane.width as f32 + BLOCK as f32;
    let limit_y = plane.height as f32 + BLOCK as f32;
    let x = q[0].clamp(-limit_x, limit_x);
    let y = q[1].clamp(-limit_y, limit_y);
    let (ix, iy) = (x.floor(), y.floor());
    Anchor {
        x0: ix as isize - RADIUS as isize,
        y0: iy as isize - RADIUS as isize,
        fx: x - ix,
        fy: y - iy,
    }
}

/// The `BLOCK` values of block row `r`, starting at column `x0`. Inside the plane
/// that is a slice of the plane itself. Past its edge the edge is repeated into
/// `buf`, and `window` masks those samples out.
fn block_row<'a>(
    values: &'a [f32],
    plane: &Plane,
    x0: isize,
    y: isize,
    buf: &'a mut [f32; BLOCK],
) -> &'a [f32] {
    let row = clamp_index(y, plane.height);
    let source = &values[row * plane.width..][..plane.width];
    if x0 >= 0 && x0 as usize + BLOCK <= plane.width {
        return &source[x0 as usize..][..BLOCK];
    }
    for (c, v) in buf.iter_mut().enumerate() {
        *v = source[clamp_index(x0 + c as isize, plane.width)];
    }
    buf
}

fn clamp_index(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// Whether a sample that reads pixels `first` and `first + 1` of `n` is real.
fn real(first: isize, n: usize) -> bool {
    first >= 0 && first + 1 < n as isize
}

/// Bilinear samples of the window around `q`, row by row, into `out`. `valid` gets
/// 1 for each real sample and 0 for each sample past the edge, which is zero in
/// `out`. Returns the number of real samples.
fn window(
    values: &[f32],
    plane: &Plane,
    q: [f32; 2],
    out: &mut [f32; WINDOW],
    valid: &mut [f32; WINDOW],
) -> usize {
    let a = anchor(q, plane);
    // Mix each block row along x, then the rows along y. The samples of one row
    // of the window are then two slices of the mixed rows.
    let mut mixed = [0.0_f32; BLOCK * SIDE];
    let mut buf = [0.0_f32; BLOCK];
    for (r, m) in mixed.chunks_exact_mut(SIDE).enumerate() {
        let row = block_row(values, plane, a.x0, a.y0 + r as isize, &mut buf);
        for ((o, &left), &right) in m.iter_mut().zip(row).zip(&row[1..]) {
            *o = (1.0 - a.fx) * left + a.fx * right;
        }
    }
    // Validity is separable: a sample is real when its row and its column are. Each
    // sample reads block entries k and k + 1.
    let mut col = [0.0_f32; SIDE];
    for (k, c) in col.iter_mut().enumerate() {
        *c = flag(real(a.x0 + k as isize, plane.width));
    }
    let cols = col.iter().filter(|&&c| c > 0.0).count();
    let mut rows = 0;
    for (k, (o, v)) in out
        .chunks_exact_mut(SIDE)
        .zip(valid.chunks_exact_mut(SIDE))
        .enumerate()
    {
        if !real(a.y0 + k as isize, plane.height) {
            o.fill(0.0);
            v.fill(0.0);
            continue;
        }
        rows += 1;
        let top = &mixed[k * SIDE..][..SIDE];
        let bottom = &mixed[(k + 1) * SIDE..][..SIDE];
        for (((ov, vv), (&t, &b)), &c) in o
            .iter_mut()
            .zip(v.iter_mut())
            .zip(top.iter().zip(bottom))
            .zip(&col)
        {
            *vv = c;
            *ov = ((1.0 - a.fy) * t + a.fy * b) * c;
        }
    }
    rows * cols
}

/// Like `window`, but without recording the validity mask, which the gradient
/// windows on the boundary fallback path do not need. Samples past the edge are
/// still zero.
fn window_values(values: &[f32], plane: &Plane, q: [f32; 2], out: &mut [f32; WINDOW]) {
    let a = anchor(q, plane);
    let mut mixed = [0.0_f32; BLOCK * SIDE];
    let mut buf = [0.0_f32; BLOCK];
    for (r, m) in mixed.chunks_exact_mut(SIDE).enumerate() {
        let row = block_row(values, plane, a.x0, a.y0 + r as isize, &mut buf);
        for ((o, &left), &right) in m.iter_mut().zip(row).zip(&row[1..]) {
            *o = (1.0 - a.fx) * left + a.fx * right;
        }
    }
    let mut col = [0.0_f32; SIDE];
    for (k, c) in col.iter_mut().enumerate() {
        *c = flag(real(a.x0 + k as isize, plane.width));
    }
    for (k, o) in out.chunks_exact_mut(SIDE).enumerate() {
        if !real(a.y0 + k as isize, plane.height) {
            o.fill(0.0);
            continue;
        }
        let top = &mixed[k * SIDE..][..SIDE];
        let bottom = &mixed[(k + 1) * SIDE..][..SIDE];
        for ((ov, (&t, &b)), &c) in o.iter_mut().zip(top.iter().zip(bottom)).zip(&col) {
            *ov = ((1.0 - a.fy) * t + a.fy * b) * c;
        }
    }
}

/// `window` when the whole block is inside `plane`: every sample is real, so no
/// validity mask is built or written and the caller can use the all-ones mask.
fn window_interior(values: &[f32], plane: &Plane, a: &Anchor, out: &mut [f32; WINDOW]) {
    let x0 = a.x0 as usize;
    let y0 = a.y0 as usize;
    let w = plane.width;
    let fx1 = 1.0 - a.fx;
    let fy1 = 1.0 - a.fy;
    let mut mixed = [0.0_f32; BLOCK * SIDE];
    for (r, m) in mixed.chunks_exact_mut(SIDE).enumerate() {
        let row = &values[(y0 + r) * w + x0..][..BLOCK];
        for ((o, &left), &right) in m.iter_mut().zip(row).zip(&row[1..]) {
            *o = fx1 * left + a.fx * right;
        }
    }
    for (k, o) in out.chunks_exact_mut(SIDE).enumerate() {
        let top = &mixed[k * SIDE..][..SIDE];
        let bottom = &mixed[(k + 1) * SIDE..][..SIDE];
        for (ov, (&t, &b)) in o.iter_mut().zip(top.iter().zip(bottom)) {
            *ov = fy1 * t + a.fy * b;
        }
    }
}

/// 1.0 for `true` and 0.0 for `false`, as a mask.
fn flag(on: bool) -> f32 {
    if on { 1.0 } else { 0.0 }
}

/// Where the corner at `start` (in the shrunk image) is in the next image, or
/// `None` if it cannot be followed.
fn follow(prev: &Pyramid, cur: &Pyramid, start: [f32; 2]) -> Option<[f32; 2]> {
    let top = prev.levels.len().checked_sub(1)?;
    let mut shift = [0.0_f32; 2];
    let mut base = None;
    let mut sample = [0.0_f32; WINDOW];
    let mut valid = [0.0_f32; WINDOW];
    for level in (0..=top).rev() {
        let scale = 0.5_f32.powi(level as i32);
        let p = [start[0] * scale, start[1] * scale];
        if level < top {
            shift = shift.map(|v| 2.0 * v);
        }
        let template = Template::new(&prev.levels[level], p)?;
        let next = &cur.levels[level];
        for _ in 0..STEPS {
            let q = [p[0] + shift[0], p[1] + shift[1]];
            let a = anchor(q, next);
            let inside = a.x0 >= 0
                && a.y0 >= 0
                && a.x0 as usize + BLOCK <= next.width
                && a.y0 as usize + BLOCK <= next.height;
            let (bx, by) = if inside {
                window_interior(&next.value, next, &a, &mut sample);
                residual_sums(&template, &sample, &ONES)
            } else {
                if window(&next.value, next, q, &mut sample, &mut valid) < MIN_SAMPLES {
                    return None;
                }
                residual_sums(&template, &sample, &valid)
            };
            let inv = template.inverse;
            let step = [inv[0] * bx + inv[1] * by, inv[2] * bx + inv[3] * by];
            // Written so that NaN also stops the corner.
            if !(step[0].is_finite() && step[1].is_finite()) {
                return None;
            }
            shift = [shift[0] + step[0], shift[1] + step[1]];
            let stop = if level == 0 { STOP_PX } else { COARSE_STOP_PX };
            if step[0] * step[0] + step[1] * step[1] < stop * stop {
                break;
            }
        }
        if level == 0 {
            base = Some(template);
        }
    }
    let end = [start[0] + shift[0], start[1] + shift[1]];
    let image = &cur.levels[0];
    let (w, h) = (image.width as f32, image.height as f32);
    let r = RADIUS as f32;
    // The window of the corner must end inside the new image, as the design says.
    // Only the coarse levels above may reach past it. NaN is not inside.
    let inside = end[0] >= r && end[0] <= w - 1.0 - r && end[1] >= r && end[1] <= h - 1.0 - r;
    if !inside {
        return None;
    }
    let template = base?;
    let mut difference = [0.0_f32; WINDOW];
    let mut both = [0.0_f32; WINDOW];
    let a = anchor(end, image);
    let inside = a.x0 >= 0
        && a.y0 >= 0
        && a.x0 as usize + BLOCK <= image.width
        && a.y0 as usize + BLOCK <= image.height;
    if inside {
        window_interior(&image.value, image, &a, &mut sample);
        for k in 0..WINDOW {
            both[k] = template.valid[k];
            difference[k] = (template.value[k] - sample[k]).abs();
        }
    } else {
        window(&image.value, image, end, &mut sample, &mut valid);
        for (k, ((&t, &s), (&m, &v))) in template
            .value
            .iter()
            .zip(&sample)
            .zip(template.valid.iter().zip(&valid))
            .enumerate()
        {
            both[k] = m * v;
            difference[k] = (t - s).abs();
        }
    }
    let (total, count) = (dot(&difference, &both), dot(&both, &ONES));
    let similar = total <= MAX_MEAN_DIFFERENCE * count;
    if count < MIN_SAMPLES as f32 || !similar {
        return None;
    }
    Some(end)
}

/// Follows each corner from `prev` into `cur` and writes the pairs that survive as
/// `[start x, start y, end x, end y]`, in shrunk pixels, to `out`.
pub fn track(prev: &Pyramid, cur: &Pyramid, corners: &[[f32; 2]], out: &mut Vec<[f64; 4]>) {
    out.clear();
    for &start in corners {
        if let Some(end) = follow(prev, cur, start) {
            out.push([
                f64::from(start[0]),
                f64::from(start[1]),
                f64::from(end[0]),
                f64::from(end[1]),
            ]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::Image;
    use crate::random::SplitMix64;

    const SIDE_PX: usize = 256;

    /// Grey texture from 20 to 140 at two scales, 16 and 4 pixels, so that 60 can be
    /// added without clipping. Coarse levels need texture that is smooth on their
    /// scale: pure noise has no basin for the search.
    fn texture(seed: u64) -> Vec<u8> {
        let mut rng = SplitMix64::new(seed);
        let grids: Vec<(usize, Vec<f64>)> = [16, 4]
            .into_iter()
            .map(|spacing| {
                let n = SIDE_PX / spacing + 2;
                (
                    spacing,
                    (0..n * n)
                        .map(|_| rng.below(1000) as f64 / 1000.0)
                        .collect(),
                )
            })
            .collect();
        (0..SIDE_PX * SIDE_PX)
            .map(|i| {
                let (x, y) = (i % SIDE_PX, i / SIDE_PX);
                let coarse = blend(&grids[0], x, y);
                let fine = blend(&grids[1], x, y);
                (20.0 + 80.0 * coarse + 40.0 * fine) as u8
            })
            .collect()
    }

    /// The bilinear blend of a grid of random values, with `spacing` pixels between them.
    fn blend((spacing, values): &(usize, Vec<f64>), x: usize, y: usize) -> f64 {
        let n = SIDE_PX / spacing + 2;
        let (gx, gy) = (x / spacing, y / spacing);
        let (fx, fy) = (
            (x % spacing) as f64 / *spacing as f64,
            (y % spacing) as f64 / *spacing as f64,
        );
        let at = |c: usize, r: usize| values[r * n + c];
        let top = (1.0 - fx) * at(gx, gy) + fx * at(gx + 1, gy);
        let bottom = (1.0 - fx) * at(gx, gy + 1) + fx * at(gx + 1, gy + 1);
        (1.0 - fy) * top + fy * bottom
    }

    /// The texture moved left by `shift` pixels: pixel x of the result is pixel
    /// x + shift of the source, with the last column repeated at the right.
    fn moved(source: &[u8], shift: usize) -> Vec<u8> {
        let mut out = vec![0_u8; SIDE_PX * SIDE_PX];
        for y in 0..SIDE_PX {
            for x in 0..SIDE_PX {
                out[y * SIDE_PX + x] = source[y * SIDE_PX + (x + shift).min(SIDE_PX - 1)];
            }
        }
        out
    }

    fn pyramid(data: &[u8]) -> Pyramid {
        let mut pyramid = Pyramid::default();
        let image = Image {
            data,
            height: SIDE_PX,
            width: SIDE_PX,
            channels: 1,
        };
        pyramid.build(image, 1);
        pyramid
    }

    #[test]
    fn a_corner_that_ends_within_its_window_of_the_edge_is_dropped() {
        let source = texture(1);
        let before = pyramid(&source);
        // The texture moves left by 15 pixels, so the corner at (20, 128) ends at (5, 128).
        // Its window reaches 7 pixels, so it would read past the edge.
        let after = pyramid(&moved(&source, 15));
        assert_eq!(follow(&before, &after, [20.0, 128.0]), None);
        // The same move from further in is followed, as a control.
        assert!(follow(&before, &after, [100.0, 128.0]).is_some());
    }

    #[test]
    fn a_corner_whose_window_changed_is_dropped() {
        let source = texture(2);
        let before = pyramid(&source);
        // The same texture 60 grey levels brighter. The windows differ by 60 on
        // average, above the limit of 20, so the corner is dropped.
        let brighter: Vec<u8> = source.iter().map(|&v| v + 60).collect();
        assert_eq!(follow(&before, &pyramid(&brighter), [128.0, 128.0]), None);
        // The same image again is followed, as a control.
        assert!(follow(&before, &pyramid(&source), [128.0, 128.0]).is_some());
    }
}
