//! Crops for appearance embeddings: boxes cut out of an image and resized to one size.
//!
//! Pixel `i` covers `[i, i + 1)`, so a box `[x1, x2)` is `x2 - x1` pixels wide. The box
//! is clipped to the image. Each output pixel is sampled at the centre of its share of
//! the box, and takes a weighted mean of the input pixels around it. The weights come
//! from a triangle with radius `max(1, scale)`, where `scale` is the number of input
//! pixels per output pixel: when shrinking, the triangle is wide enough to reach the
//! input pixels that the output pixel stands for; when enlarging, it is bilinear.
//! Input pixels past the edge of the image count as the edge pixel.
//!
//! The work is separable and uses only loops over long contiguous slices, which the
//! compiler can vectorise. The input rows of the box are mixed first (vertical pass).
//! The result is turned around, so that each output column is a whole line of pixels,
//! and the columns are mixed (horizontal pass). The result is turned back, and rounded
//! to bytes. The buffers are reused across the boxes of one call. The crate has no
//! dependencies and no `unsafe` code.

use std::fmt;

/// An RGB image: `height * width * 3` bytes, rows one after another.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    /// The bytes.
    pub data: &'a [u8],
    /// Rows.
    pub height: usize,
    /// Columns.
    pub width: usize,
}

/// A rejected input. Nothing is written when an update returns one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// `image` is empty, or its data is not `height * width * 3` bytes.
    Image,
    /// `size` has a side of zero.
    Size,
    /// `boxes` is not whole `x1, y1, x2, y2` numbers, or a value is not finite, or a box
    /// has `x2 < x1` or `y2 < y1`.
    Boxes,
    /// `out` is not `boxes * height * width * 3` bytes.
    Output,
    /// The crops need more memory than can be had, or their size overflows.
    Memory,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Image => write!(f, "image must hold pixels: height and width of at least 1"),
            Self::Size => write!(f, "size must be at least 1 by 1"),
            Self::Boxes => write!(
                f,
                "boxes must be finite x1, y1, x2, y2 with x2 >= x1 and y2 >= y1"
            ),
            Self::Output => write!(f, "output has the wrong length for the boxes and size"),
            Self::Memory => write!(
                f,
                "not enough memory for the crops: use fewer boxes or a smaller size"
            ),
        }
    }
}

impl std::error::Error for Error {}

/// The weights of one axis. Output pixel `j` reads `count[j]` consecutive input pixels,
/// starting at `first[j]`, with the weights `weight[offset[j]..offset[j] + count[j]]`.
/// The weights of an output pixel sum to 1.
#[derive(Default)]
struct Axis {
    first: Vec<usize>,
    count: Vec<usize>,
    offset: Vec<usize>,
    weight: Vec<f32>,
}

/// Empties `buffer` and reserves room for `len` elements, failing instead of aborting when
/// the memory is not there. Reserved room is kept for later calls.
fn reserve_for<T>(buffer: &mut Vec<T>, len: usize) -> Result<(), Error> {
    buffer.clear();
    buffer.try_reserve_exact(len).map_err(|_| Error::Memory)
}

/// Sets `buffer` to `len` copies of `fill`, reserving room first, as `reserve_for` does.
fn fit<T: Clone>(buffer: &mut Vec<T>, len: usize, fill: T) -> Result<(), Error> {
    if len > buffer.len() {
        buffer
            .try_reserve_exact(len - buffer.len())
            .map_err(|_| Error::Memory)?;
    }
    buffer.resize(len, fill);
    Ok(())
}

/// The triangle filter at input pixel `i`, for a sample at `centre`, in input coordinates.
fn triangle(i: i64, centre: f64, radius: f64) -> f64 {
    (1.0 - ((i as f64 + 0.5) - centre).abs() / radius).max(0.0)
}

impl Axis {
    /// Builds the weights for the clipped box `[start, end)` of an axis `len` input
    /// pixels long, sampled at `n` output pixels.
    fn build(&mut self, start: f64, end: f64, n: usize, len: usize) -> Result<(), Error> {
        let scale = (end - start) / n as f64;
        let radius = scale.max(1.0);
        // The input pixels whose centres lie strictly within `radius` of a sample are
        // consecutive, and an open interval of length `2 * radius` holds at most this many
        // whole numbers.
        let taps = (2.0 * radius).ceil() as i64;
        let last = len as i64 - 1;
        // Each output has at most `taps` weights, so the room for all of them is known now.
        let weights = n.checked_mul(taps as usize).ok_or(Error::Memory)?;
        reserve_for(&mut self.first, n)?;
        reserve_for(&mut self.count, n)?;
        reserve_for(&mut self.offset, n)?;
        reserve_for(&mut self.weight, weights)?;
        for j in 0..n {
            // Output pixel centre, in input coordinates where input pixel `i` is centred at
            // `i + 0.5`.
            let centre = start + (j as f64 + 0.5) * scale;
            let begin = (centre - radius - 0.5).floor() as i64 + 1;
            // Divide by the whole sum, which is not exactly `radius` when the radius is not
            // a whole number, so that a constant image stays constant.
            let total: f64 = (0..taps).map(|k| triangle(begin + k, centre, radius)).sum();
            let offset = self.weight.len();
            let mut previous = None;
            for k in 0..taps {
                let i = begin + k;
                let w = triangle(i, centre, radius) / total;
                // Taps with weight 0 are left out. The rest are consecutive.
                if w <= 0.0 {
                    continue;
                }
                // Input pixels past the edge count as the edge pixel, so their weights add up
                // on it. That keeps the indices consecutive.
                let index = i.clamp(0, last);
                if previous == Some(index) {
                    if let Some(last_weight) = self.weight.last_mut() {
                        *last_weight += w as f32;
                    }
                } else {
                    if previous.is_none() {
                        self.first.push(index as usize);
                        self.offset.push(offset);
                    }
                    self.weight.push(w as f32);
                    previous = Some(index);
                }
            }
            self.count.push(self.weight.len() - offset);
        }
        Ok(())
    }

    /// The smallest input pixel that any output reads, and one past the largest.
    fn span(&self) -> (usize, usize) {
        let low = self.first.iter().copied().min().unwrap_or(0);
        let high = self
            .first
            .iter()
            .zip(&self.count)
            .map(|(&f, &c)| f + c)
            .max()
            .unwrap_or(0);
        (low, high)
    }
}

/// Rounds a row of values to bytes: adds one half and truncates, which rounds to nearest.
/// Values are never negative, and float to integer casts saturate.
fn store(line: &[f32], out: &mut [u8]) {
    for (o, &v) in out.iter_mut().zip(line) {
        *o = (v + 0.5) as u8;
    }
}

/// `acc = w * src`, one byte of `src` per value of `acc`. The loops are kept this simple
/// so that the compiler can turn them into vector code. Taps are done in pairs, which
/// halves the traffic over `acc`: `assign` starts the sum, `accumulate` adds to it.
fn assign1(acc: &mut [f32], src: &[u8], w: f32) {
    let src = &src[..acc.len()];
    for (a, &s) in acc.iter_mut().zip(src) {
        *a = w * f32::from(s);
    }
}

fn assign2(acc: &mut [f32], a: &[u8], wa: f32, b: &[u8], wb: f32) {
    let a = &a[..acc.len()];
    let b = &b[..acc.len()];
    for ((o, &x), &y) in acc.iter_mut().zip(a).zip(b) {
        *o = wa * f32::from(x) + wb * f32::from(y);
    }
}

fn accumulate(acc: &mut [f32], src: &[u8], w: f32) {
    let src = &src[..acc.len()];
    for (a, &s) in acc.iter_mut().zip(src) {
        *a += w * f32::from(s);
    }
}

fn accumulate2(acc: &mut [f32], a: &[u8], wa: f32, b: &[u8], wb: f32) {
    let a = &a[..acc.len()];
    let b = &b[..acc.len()];
    for ((o, &x), &y) in acc.iter_mut().zip(a).zip(b) {
        *o += wa * f32::from(x) + wb * f32::from(y);
    }
}

/// The same as `assign1`, `assign2`, `accumulate` and `accumulate2`, for values that are
/// already `f32`.
fn assign1_f32(acc: &mut [f32], src: &[f32], w: f32) {
    let src = &src[..acc.len()];
    for (a, &s) in acc.iter_mut().zip(src) {
        *a = w * s;
    }
}

fn assign2_f32(acc: &mut [f32], a: &[f32], wa: f32, b: &[f32], wb: f32) {
    let a = &a[..acc.len()];
    let b = &b[..acc.len()];
    for ((o, &x), &y) in acc.iter_mut().zip(a).zip(b) {
        *o = wa * x + wb * y;
    }
}

fn accumulate_f32(acc: &mut [f32], src: &[f32], w: f32) {
    let src = &src[..acc.len()];
    for (a, &s) in acc.iter_mut().zip(src) {
        *a += w * s;
    }
}

fn accumulate2_f32(acc: &mut [f32], a: &[f32], wa: f32, b: &[f32], wb: f32) {
    let a = &a[..acc.len()];
    let b = &b[..acc.len()];
    for ((o, &x), &y) in acc.iter_mut().zip(a).zip(b) {
        *o += wa * x + wb * y;
    }
}

/// Rows that are turned around together, so that the copies between the row-wise and the
/// column-wise buffers are runs of `BLOCK` pixels.
const BLOCK: usize = 8;

/// The buffers of one call, reused across its boxes. Pixels are `[f32; 3]`, so that moving
/// a pixel is one copy. `block` holds the mixed rows of a block, one row after another.
/// `turned` holds each input column as a line of `height` pixels, `resized` the same for
/// the output columns, and `gathered` a block of output rows.
struct Scratch {
    horizontal: Axis,
    vertical: Axis,
    block: Vec<[f32; 3]>,
    turned: Vec<[f32; 3]>,
    resized: Vec<[f32; 3]>,
    gathered: Vec<[f32; 3]>,
    /// The first input column that the horizontal weights read, and the number of columns.
    col_lo: usize,
    columns: usize,
}

impl Scratch {
    fn new(width: usize) -> Result<Self, Error> {
        let mut gathered = Vec::new();
        let gathered_len = BLOCK.checked_mul(width).ok_or(Error::Memory)?;
        fit(&mut gathered, gathered_len, [0.0; 3])?;
        Ok(Self {
            horizontal: Axis::default(),
            vertical: Axis::default(),
            block: Vec::new(),
            turned: Vec::new(),
            resized: Vec::new(),
            gathered,
            col_lo: 0,
            columns: 0,
        })
    }

    /// Writes one crop: `dst` is `height * width * 3` bytes.
    fn crop(
        &mut self,
        image: Image<'_>,
        coords: &[f64],
        height: usize,
        width: usize,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        // Clip to the image, so that the box lies between 0 and the size.
        let x0 = coords[0].max(0.0);
        let x1 = coords[2].min(image.width as f64);
        let y0 = coords[1].max(0.0);
        let y1 = coords[3].min(image.height as f64);
        if x1 <= x0 || y1 <= y0 {
            dst.fill(0);
            return Ok(());
        }
        self.horizontal.build(x0, x1, width, image.width)?;
        self.vertical.build(y0, y1, height, image.height)?;
        (self.col_lo, self.columns) = {
            let (low, high) = self.horizontal.span();
            (low, high - low)
        };
        self.mix_rows(image, height)?;
        self.mix_columns(height, width)?;
        self.write_rows(height, width, dst)
    }

    /// Vertical pass, in blocks of output rows. Each row is mixed over the window of input
    /// columns. Its pixels then go into `turned`, where the rows of a block are a run of
    /// each column.
    fn mix_rows(&mut self, image: Image<'_>, height: usize) -> Result<(), Error> {
        let stride = image.width.checked_mul(3).ok_or(Error::Image)?;
        let (columns, col_lo) = (self.columns, self.col_lo);
        let window = columns.checked_mul(3).ok_or(Error::Memory)?;
        let turned_len = columns.checked_mul(height).ok_or(Error::Memory)?;
        fit(&mut self.turned, turned_len, [0.0; 3])?;
        let block_len = BLOCK.checked_mul(columns).ok_or(Error::Memory)?;
        fit(&mut self.block, block_len, [0.0; 3])?;
        for first_row in (0..height).step_by(BLOCK) {
            let rows = BLOCK.min(height - first_row);
            for k in 0..rows {
                let y = first_row + k;
                let mixed = self.block[k * columns..(k + 1) * columns].as_flattened_mut();
                let (start, count, offset) = (
                    self.vertical.first[y],
                    self.vertical.count[y],
                    self.vertical.offset[y],
                );
                let input = |t: usize| {
                    let at = (start + t) * stride + col_lo * 3;
                    &image.data[at..at + window]
                };
                let weight = &self.vertical.weight[offset..offset + count];
                // Every output reads at least one input pixel, so the first tap or pair
                // assigns the row, and the row needs no zeroing.
                let mut t = if count >= 2 {
                    assign2(mixed, input(0), weight[0], input(1), weight[1]);
                    2
                } else {
                    assign1(mixed, input(0), weight[0]);
                    1
                };
                while t + 1 < count {
                    accumulate2(mixed, input(t), weight[t], input(t + 1), weight[t + 1]);
                    t += 2;
                }
                if t < count {
                    accumulate(mixed, input(t), weight[t]);
                }
            }
            for (u, column) in self
                .turned
                .chunks_exact_mut(height)
                .take(columns)
                .enumerate()
            {
                let run = &mut column[first_row..first_row + rows];
                for (k, pixel) in run.iter_mut().enumerate() {
                    *pixel = self.block[k * columns + u];
                }
            }
        }
        Ok(())
    }

    /// Horizontal pass: each output column is a weighted sum of whole input columns.
    fn mix_columns(&mut self, height: usize, width: usize) -> Result<(), Error> {
        let resized_len = width.checked_mul(height).ok_or(Error::Memory)?;
        fit(&mut self.resized, resized_len, [0.0; 3])?;
        let (col_lo, horizontal) = (self.col_lo, &self.horizontal);
        let turned = &self.turned;
        for (j, column) in self.resized.chunks_exact_mut(height).enumerate() {
            let column = column.as_flattened_mut();
            let (start, count, offset) = (
                horizontal.first[j],
                horizontal.count[j],
                horizontal.offset[j],
            );
            let input = |t: usize| {
                let u = start - col_lo + t;
                turned[u * height..(u + 1) * height].as_flattened()
            };
            let weight = &horizontal.weight[offset..offset + count];
            let mut t = if count >= 2 {
                assign2_f32(column, input(0), weight[0], input(1), weight[1]);
                2
            } else {
                assign1_f32(column, input(0), weight[0]);
                1
            };
            while t + 1 < count {
                accumulate2_f32(column, input(t), weight[t], input(t + 1), weight[t + 1]);
                t += 2;
            }
            if t < count {
                accumulate_f32(column, input(t), weight[t]);
            }
        }
        Ok(())
    }

    /// Turns the output back, a block of rows at a time: each output column gives a run of
    /// the block, and then each row is rounded to bytes.
    fn write_rows(&mut self, height: usize, width: usize, dst: &mut [u8]) -> Result<(), Error> {
        let wide = width.checked_mul(3).ok_or(Error::Memory)?;
        for first_row in (0..height).step_by(BLOCK) {
            let rows = BLOCK.min(height - first_row);
            for (j, column) in self.resized.chunks_exact(height).take(width).enumerate() {
                for (k, &pixel) in column[first_row..first_row + rows].iter().enumerate() {
                    self.gathered[k * width + j] = pixel;
                }
            }
            let rows_out = &mut dst[first_row * wide..(first_row + rows) * wide];
            for (k, out_row) in rows_out.chunks_exact_mut(wide).enumerate() {
                store(
                    self.gathered[k * width..(k + 1) * width].as_flattened(),
                    out_row,
                );
            }
        }
        Ok(())
    }
}

/// Writes one crop per box into `out`: `boxes` is `[N * 4]` values, `x1, y1, x2, y2` per
/// box, and `out` is `[N, height, width, 3]` bytes, row by row.
///
/// A box with no pixel inside the image gives a black crop.
///
/// # Errors
///
/// If `image`, `size`, `boxes` or `out` has the wrong shape or a value that is not
/// allowed, then `out` is not written. If the scratch buffers would be too large for the
/// memory available, or their size overflows, `Error::Memory`; then `out` may already
/// hold some crops, and the caller should discard it.
pub fn crops_into(
    image: Image<'_>,
    boxes: &[f64],
    height: usize,
    width: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    let image_size = image
        .height
        .checked_mul(image.width)
        .and_then(|pixels| pixels.checked_mul(3));
    if image.height == 0 || image.width == 0 || image_size != Some(image.data.len()) {
        return Err(Error::Image);
    }
    if height == 0 || width == 0 {
        return Err(Error::Size);
    }
    if boxes.len() % 4 != 0 {
        return Err(Error::Boxes);
    }
    let count = boxes.len() / 4;
    let crop = height
        .checked_mul(width)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or(Error::Memory)?;
    let total = count.checked_mul(crop).ok_or(Error::Memory)?;
    if out.len() != total {
        return Err(Error::Output);
    }
    for coords in boxes.chunks_exact(4) {
        let [x1, y1, x2, y2] = [coords[0], coords[1], coords[2], coords[3]];
        if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite())
            || x2 < x1
            || y2 < y1
        {
            return Err(Error::Boxes);
        }
    }
    let mut scratch = Scratch::new(width)?;
    for (coords, dst) in boxes.chunks_exact(4).zip(out.chunks_exact_mut(crop)) {
        scratch.crop(image, coords, height, width, dst)?;
    }
    Ok(())
}
