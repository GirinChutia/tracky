//! Grey images at several scales, with their gradients.
//!
//! Pixel centres are at integer coordinates. A shrunk pixel `p` of a block of
//! `f` by `f` full-size pixels is centred at full-size `f * p + (f - 1) / 2`.
//! Level `k` of the pyramid is half the size of level `k - 1`, and its pixel `p`
//! is centred at `2 p` in level `k - 1`, so a level-`k` coordinate times `2^k`
//! is a coordinate of the shrunk image.

/// Pixels that a pyramid level may have on its shorter side at least.
pub const MIN_SIDE: usize = 32;

/// Most levels in a pyramid, counting the shrunk image. Beyond the first four, a level
/// is made only while the longer side is above `HALVE_ABOVE`, so the cap binds only for
/// a shrunk longer side of about 3200 pixels or more.
pub const MAX_LEVELS: usize = 6;

/// Levels that are made whenever the shorter side allows: four, as before. Coarser
/// levels then follow the longer side. This keeps small images at four levels, so a
/// shift of a tenth of the frame is followed on them too.
const ALWAYS_LEVELS: usize = 4;

/// Beyond `ALWAYS_LEVELS`, a level is made while its longer side is above this many
/// pixels. At size 1920 a 1080p frame has six levels, the coarsest at 1/32 of its size;
/// at 640 a 16:9 frame has four levels.
const HALVE_ABOVE: usize = 100;

/// The number of levels for a shrunk image of `width` by `height`. Each level is half
/// the one before, while the halved shorter side stays at least `MIN_SIDE`, and, from
/// level `ALWAYS_LEVELS` on, while the longer side is above `HALVE_ABOVE`. Up to
/// `MAX_LEVELS`.
#[must_use]
pub fn depth(width: usize, height: usize) -> usize {
    let (mut w, mut h) = (width, height);
    let mut count = 1;
    while count < MAX_LEVELS
        && (count < ALWAYS_LEVELS || w.max(h) > HALVE_ABOVE)
        && (w / 2).min(h / 2) >= MIN_SIDE
    {
        w /= 2;
        h /= 2;
        count += 1;
    }
    count
}

/// A grey image of `f32` values in grey levels (0 to 255), row by row, with its
/// gradients. The gradients are central differences, clamped at the edges.
#[derive(Clone, Debug, Default)]
pub struct Plane {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) value: Vec<f32>,
    pub(crate) dx: Vec<f32>,
    pub(crate) dy: Vec<f32>,
}

impl Plane {
    /// A plane of the given size, from its values, row by row, with no
    /// gradients yet.
    ///
    /// # Panics
    ///
    /// If `values` is not `width * height` long.
    #[must_use]
    pub fn from_values(width: usize, height: usize, values: Vec<f32>) -> Self {
        assert_eq!(values.len(), width * height, "one value per pixel");
        Self {
            width,
            height,
            value: values,
            dx: Vec::new(),
            dy: Vec::new(),
        }
    }

    /// Width in pixels.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// The values, row by row.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.value
    }

    /// Sets the size and keeps the buffers, so that a level that has been used
    /// once needs no new memory.
    fn resize(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
        self.value.resize(width * height, 0.0);
    }
}

/// An image as the caller gives it: `channels` interleaved bytes per pixel,
/// rows one after another, with no padding.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    /// The bytes, `height * width * channels` long.
    pub data: &'a [u8],
    /// Rows.
    pub height: usize,
    /// Columns.
    pub width: usize,
    /// 1 for grey, 3 for colour.
    pub channels: usize,
}

/// Shrinks `image` by a whole `factor`. Each output pixel is the mean of its block of
/// `factor` by `factor` input pixels. Rows and columns left over at the right and
/// bottom are cut.
///
/// A colour image counts as `(c0 + 2 c1 + c2) / 4`, a weighted mean of the three
/// channels, so RGB and BGR order give the same grey image. `column` is scratch, reused
/// between calls. The block sums are accumulated exactly in `u32`: the largest block
/// sum is `factor * factor * 1020`, far inside `u32` for ordinary shrink factors, and
/// only the one final multiplication rounds. Huge factors fall back to `f32`.
pub fn shrink(image: Image<'_>, factor: usize, out: &mut Plane, column: &mut Vec<u32>) {
    let (width, height) = (image.width / factor, image.height / factor);
    out.resize(width, height);
    let weight = if image.channels == 3 { 4.0 } else { 1.0 };
    let scale = 1.0 / (weight * (factor * factor) as f32);
    let per_pixel = if image.channels == 3 { 1020 } else { 255 };
    let max_sum = factor
        .checked_mul(factor)
        .and_then(|blocks| blocks.checked_mul(per_pixel));
    if max_sum.is_none_or(|sum| u32::try_from(sum).is_err()) {
        shrink_float(image, factor, out);
        return;
    }
    if image.channels == 3 {
        match factor {
            1 => shrink_colour_by_one(image, width, height, scale, out),
            2 => shrink_colour_by_two(image, width, height, scale, out, column),
            3 => shrink_colour_by_three(image, width, height, scale, out, column),
            _ => shrink_colour_generic(image, factor, width, height, scale, out, column),
        }
    } else {
        match factor {
            1 => shrink_grey_by_one(image, width, height, out),
            2 => shrink_grey_by_two(image, width, height, scale, out),
            3 => shrink_grey_by_three(image, width, height, scale, out),
            _ => shrink_grey_generic(image, factor, width, height, scale, out, column),
        }
    }
}

/// Colour shrink without shrinking: keep each pixel's weighted grey level.
fn shrink_colour_by_one(
    image: Image<'_>,
    width: usize,
    height: usize,
    scale: f32,
    out: &mut Plane,
) {
    let stride = image.width * 3;
    for oy in 0..height {
        let bytes = &image.data[oy * stride..][..width * 3];
        let out_row = &mut out.value[oy * width..][..width];
        for (o, px) in out_row.iter_mut().zip(bytes.chunks_exact(3)) {
            let sum = u32::from(px[0]) + 2 * u32::from(px[1]) + u32::from(px[2]);
            *o = sum as f32 * scale;
        }
    }
}

/// Colour shrink by the common 720p factor of two: fuse the 2 by 2 block in one pass
/// through a per-column scratch, then write each output pixel once.
fn shrink_colour_by_two(
    image: Image<'_>,
    width: usize,
    height: usize,
    scale: f32,
    out: &mut Plane,
    column: &mut Vec<u32>,
) {
    let stride = image.width * 3;
    column.resize(width * 2, 0);
    for oy in 0..height {
        let row0 = &image.data[(2 * oy) * stride..][..width * 6];
        let row1 = &image.data[(2 * oy + 1) * stride..][..width * 6];
        for ((sum, a), b) in column
            .iter_mut()
            .zip(row0.chunks_exact(3))
            .zip(row1.chunks_exact(3))
        {
            *sum = (u32::from(a[0]) + 2 * u32::from(a[1]) + u32::from(a[2]))
                + (u32::from(b[0]) + 2 * u32::from(b[1]) + u32::from(b[2]));
        }
        let out_row = &mut out.value[oy * width..][..width];
        for (o, chunk) in out_row.iter_mut().zip(column.chunks_exact(2)) {
            *o = (chunk[0] + chunk[1]) as f32 * scale;
        }
    }
}

/// Colour shrink by the common 1080p factor of three: fuse the 3 by 3 block in one
/// pass through a per-column scratch, then write each output pixel once.
fn shrink_colour_by_three(
    image: Image<'_>,
    width: usize,
    height: usize,
    scale: f32,
    out: &mut Plane,
    column: &mut Vec<u32>,
) {
    let stride = image.width * 3;
    column.resize(width * 3, 0);
    for oy in 0..height {
        let row0 = &image.data[(3 * oy) * stride..][..width * 9];
        let row1 = &image.data[(3 * oy + 1) * stride..][..width * 9];
        let row2 = &image.data[(3 * oy + 2) * stride..][..width * 9];
        for (((sum, a), b), c) in column
            .iter_mut()
            .zip(row0.chunks_exact(3))
            .zip(row1.chunks_exact(3))
            .zip(row2.chunks_exact(3))
        {
            *sum = (u32::from(a[0]) + 2 * u32::from(a[1]) + u32::from(a[2]))
                + (u32::from(b[0]) + 2 * u32::from(b[1]) + u32::from(b[2]))
                + (u32::from(c[0]) + 2 * u32::from(c[1]) + u32::from(c[2]));
        }
        let out_row = &mut out.value[oy * width..][..width];
        for (o, chunk) in out_row.iter_mut().zip(column.chunks_exact(3)) {
            *o = (chunk[0] + chunk[1] + chunk[2]) as f32 * scale;
        }
    }
}

/// Colour shrink by any other factor: sum `(c0 + 2 c1 + c2)` per input column over
/// the block's rows, then add the columns of each output block.
fn shrink_colour_generic(
    image: Image<'_>,
    factor: usize,
    width: usize,
    height: usize,
    scale: f32,
    out: &mut Plane,
    column: &mut Vec<u32>,
) {
    let stride = image.width * 3;
    column.resize(width * factor, 0);
    for oy in 0..height {
        column.fill(0);
        for row in oy * factor..(oy + 1) * factor {
            let bytes = &image.data[row * stride..(row + 1) * stride];
            for (sum, px) in column.iter_mut().zip(bytes.chunks_exact(3)) {
                *sum += u32::from(px[0]) + 2 * u32::from(px[1]) + u32::from(px[2]);
            }
        }
        let out_row = &mut out.value[oy * width..(oy + 1) * width];
        for (o, chunk) in out_row.iter_mut().zip(column.chunks_exact(factor)) {
            *o = chunk.iter().sum::<u32>() as f32 * scale;
        }
    }
}

/// Grey shrink without shrinking.
fn shrink_grey_by_one(image: Image<'_>, width: usize, height: usize, out: &mut Plane) {
    for oy in 0..height {
        let bytes = &image.data[oy * width..][..width];
        let out_row = &mut out.value[oy * width..][..width];
        for (o, &v) in out_row.iter_mut().zip(bytes) {
            *o = f32::from(v);
        }
    }
}

/// Grey shrink by the common 720p factor of two: fuse the 2 by 2 block in one pass.
fn shrink_grey_by_two(image: Image<'_>, width: usize, height: usize, scale: f32, out: &mut Plane) {
    let stride = image.width;
    for oy in 0..height {
        let row0 = &image.data[(2 * oy) * stride..][..2 * width];
        let row1 = &image.data[(2 * oy + 1) * stride..][..2 * width];
        let out_row = &mut out.value[oy * width..][..width];
        for ((o, a), b) in out_row
            .iter_mut()
            .zip(row0.chunks_exact(2))
            .zip(row1.chunks_exact(2))
        {
            let sum = (u32::from(a[0]) + u32::from(a[1])) + (u32::from(b[0]) + u32::from(b[1]));
            *o = sum as f32 * scale;
        }
    }
}

/// Grey shrink by the common 1080p factor of three: fuse the 3 by 3 block in one pass
/// and write each output pixel once.
fn shrink_grey_by_three(
    image: Image<'_>,
    width: usize,
    height: usize,
    scale: f32,
    out: &mut Plane,
) {
    let stride = image.width;
    for oy in 0..height {
        let row0 = &image.data[3 * oy * stride..][..3 * width];
        let row1 = &image.data[(3 * oy + 1) * stride..][..3 * width];
        let row2 = &image.data[(3 * oy + 2) * stride..][..3 * width];
        let out_row = &mut out.value[oy * width..][..width];
        for (((o, c0), c1), c2) in out_row
            .iter_mut()
            .zip(row0.chunks_exact(3))
            .zip(row1.chunks_exact(3))
            .zip(row2.chunks_exact(3))
        {
            let sum = (u32::from(c0[0]) + u32::from(c0[1]) + u32::from(c0[2]))
                + (u32::from(c1[0]) + u32::from(c1[1]) + u32::from(c1[2]))
                + (u32::from(c2[0]) + u32::from(c2[1]) + u32::from(c2[2]));
            *o = sum as f32 * scale;
        }
    }
}

/// Grey shrink by any other factor: sum each row's blocks into an output-width
/// accumulator, then convert once.
fn shrink_grey_generic(
    image: Image<'_>,
    factor: usize,
    width: usize,
    height: usize,
    scale: f32,
    out: &mut Plane,
    column: &mut Vec<u32>,
) {
    let stride = image.width;
    column.resize(width, 0);
    for oy in 0..height {
        column.fill(0);
        for row in oy * factor..(oy + 1) * factor {
            let bytes = &image.data[row * stride..(row + 1) * stride];
            for (sum, chunk) in column.iter_mut().zip(bytes.chunks_exact(factor)) {
                let mut s = 0_u32;
                for &v in chunk {
                    s += u32::from(v);
                }
                *sum += s;
            }
        }
        let out_row = &mut out.value[oy * width..(oy + 1) * width];
        for (o, &s) in out_row.iter_mut().zip(column.iter()) {
            *o = s as f32 * scale;
        }
    }
}

/// The old `f32` accumulation, for shrink factors so large that an exact integer block
/// sum would overflow `u32`.
fn shrink_float(image: Image<'_>, factor: usize, out: &mut Plane) {
    let (width, height) = (image.width / factor, image.height / factor);
    let weight = if image.channels == 3 { 4.0 } else { 1.0 };
    let scale = 1.0 / (weight * (factor * factor) as f32);
    let stride = image.width * image.channels;
    let mut column = vec![0.0_f32; width * factor];
    for oy in 0..height {
        column.fill(0.0);
        for row in oy * factor..(oy + 1) * factor {
            let bytes = &image.data[row * stride..(row + 1) * stride];
            if image.channels == 3 {
                for (sum, px) in column.iter_mut().zip(bytes.chunks_exact(3)) {
                    *sum += f32::from(px[0]) + 2.0 * f32::from(px[1]) + f32::from(px[2]);
                }
            } else {
                for (sum, &v) in column.iter_mut().zip(bytes) {
                    *sum += f32::from(v);
                }
            }
        }
        let out_row = &mut out.value[oy * width..(oy + 1) * width];
        for (ox, o) in out_row.iter_mut().enumerate() {
            let block = &column[ox * factor..(ox + 1) * factor];
            *o = block.iter().sum::<f32>() * scale;
        }
    }
}

/// The level below `src`, half its size: the kernel `[1 4 6 4 1] / 16` along the rows
/// and then the columns, keeping every other pixel. Edges repeat their last value.
///
/// That kernel is `[1 2 1] / 4` applied twice. A single `[1 2 1]` lets fine texture alias
/// into the coarse levels, and then a shift of a few pixels there is not followed. On
/// synthetic texture of that kind, the second pass lifted the share of warps within
/// 0.5 px from 87 % to 97 %, and changed nothing on smooth texture.
pub fn downsample(src: &Plane, dst: &mut Plane, row: &mut Vec<f32>) {
    let (w, h) = (src.width, src.height);
    let (out_w, out_h) = (w / 2, h / 2);
    dst.resize(out_w, out_h);
    // One row of the blur along the columns, with two spare values at each end
    // standing in for the repeated edge.
    row.resize(w + 4, 0.0);
    let last = h - 1;
    for j in 0..out_h {
        let y = 2 * j;
        let at = |r: usize| &src.value[r.min(last) * w..][..w];
        let (r0, r1, r2, r3, r4) = (
            at(y.saturating_sub(2)),
            at(y.saturating_sub(1)),
            at(y),
            at(y + 1),
            at(y + 2),
        );
        for (((((r, &a), &b), &c), &d), &e) in row[2..w + 2]
            .iter_mut()
            .zip(r0)
            .zip(r1)
            .zip(r2)
            .zip(r3)
            .zip(r4)
        {
            *r = (a + 4.0 * b + 6.0 * c + 4.0 * d + e) / 16.0;
        }
        row[0] = row[2];
        row[1] = row[2];
        row[w + 2] = row[w + 1];
        row[w + 3] = row[w + 1];
        // Output pixel i keeps source column 2 i, which sits at 2 i + 2 in the padded
        // row, so its neighbours are at 2 i .. 2 i + 4.
        let out_row = &mut dst.value[j * out_w..(j + 1) * out_w];
        for (i, o) in out_row.iter_mut().enumerate() {
            let p = &row[2 * i..2 * i + 5];
            *o = (p[0] + 4.0 * p[1] + 6.0 * p[2] + 4.0 * p[3] + p[4]) / 16.0;
        }
    }
}

/// Fills the gradients of `plane`: `dx` along a row, `dy` down a column, both
/// central differences, so `(next - previous) / 2` with the edge repeated.
pub fn gradients(plane: &mut Plane) {
    let (w, h) = (plane.width, plane.height);
    let n = w * h;
    plane.dx.resize(n, 0.0);
    plane.dy.resize(n, 0.0);
    let Plane { value, dx, dy, .. } = plane;
    for y in 0..h {
        let r = &value[y * w..][..w];
        let d = &mut dx[y * w..][..w];
        d[0] = 0.5 * (r[1] - r[0]);
        d[w - 1] = 0.5 * (r[w - 1] - r[w - 2]);
        for ((o, &next), &prev) in d[1..w - 1].iter_mut().zip(&r[2..]).zip(&r[..w - 2]) {
            *o = 0.5 * (next - prev);
        }
    }
    for y in 0..h {
        let up = &value[y.saturating_sub(1) * w..][..w];
        let down = &value[(y + 1).min(h - 1) * w..][..w];
        for ((o, &next), &prev) in dy[y * w..][..w].iter_mut().zip(down).zip(up) {
            *o = 0.5 * (next - prev);
        }
    }
}

/// Levels of one image, the shrunk one first. The buffers are kept, so a pyramid
/// of a given size allocates only on its first use.
#[derive(Debug, Default)]
pub struct Pyramid {
    /// Level 0 is the shrunk image.
    pub(crate) levels: Vec<Plane>,
    row: Vec<f32>,
    column: Vec<u32>,
}

impl Pyramid {
    /// Shrinks `image` by `factor` into level 0. The image must be at least `MIN_SIDE`
    /// pixels on each side after shrinking. `finish` then makes the other levels.
    pub fn shrink(&mut self, image: Image<'_>, factor: usize) {
        if self.levels.is_empty() {
            self.levels.push(Plane::default());
        }
        shrink(image, factor, &mut self.levels[0], &mut self.column);
    }

    /// Makes the levels below level 0, each half the one before, and the gradients of
    /// every level. Call it after `shrink`.
    pub fn finish(&mut self) {
        let count = depth(self.levels[0].width, self.levels[0].height);
        self.levels.resize_with(count, Plane::default);
        gradients(&mut self.levels[0]);
        for k in 1..count {
            let (below, above) = self.levels.split_at_mut(k);
            downsample(&below[k - 1], &mut above[0], &mut self.row);
            gradients(&mut above[0]);
        }
    }

    /// `shrink` and then `finish`.
    pub fn build(&mut self, image: Image<'_>, factor: usize) {
        self.shrink(image, factor);
        self.finish();
    }

    /// The number of levels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Whether there are no levels, which is the state before the first build.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_levels_when_the_shorter_side_allows_then_halve_above_100() {
        // 640 x 360 gives 640, 320, 160 and 80 (the last is not above 100).
        assert_eq!(depth(640, 360), 4);
        // 1920 x 1080 gives 1920, 960, 480, 240, 120 and 60.
        assert_eq!(depth(1920, 1080), 6);
        // Size 1280 shrinks 1920 x 1080 by 2: 960, 480, 240, 120 and 60.
        assert_eq!(depth(960, 540), 5);
        // 3200 x 3200 gives 3200, 1600, 800, 400, 200 and 100, which is not above 100.
        assert_eq!(depth(3200, 3200), 6);
        // 400 x 300 gives 400, 200, 100 and 50: four levels, as the first four always are.
        assert_eq!(depth(400, 300), 4);
        // 64 x 64 gives 64 and 32; 16 would be below the minimum.
        assert_eq!(depth(64, 64), 2);
        // 100 x 100 gives 100 and 50, as 25 would be below the minimum.
        assert_eq!(depth(100, 100), 2);
    }

    #[test]
    fn the_shorter_side_stays_at_least_the_minimum() {
        // 4096 x 64 halves once to 2048 x 32. Halving again would give a shorter side
        // of 16.
        assert_eq!(depth(4096, 64), 2);
    }

    #[test]
    fn the_depth_is_capped_at_max_levels() {
        // 3300 x 3300 would have seven levels: 3300, 1650, 825, 412, 206, 103 and 51.
        assert_eq!(depth(3300, 3300), MAX_LEVELS);
        assert_eq!(depth(4096, 4096), MAX_LEVELS);
    }

    #[test]
    fn build_makes_the_depth_it_reports() {
        let data = vec![0_u8; 360 * 640];
        let image = Image {
            data: &data,
            height: 360,
            width: 640,
            channels: 1,
        };
        let mut pyramid = Pyramid::default();
        pyramid.build(image, 1);
        assert_eq!(pyramid.len(), depth(640, 360));
    }
}
