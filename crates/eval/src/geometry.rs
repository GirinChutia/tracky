//! Box similarity in `f64` for the evaluator.

use tracky_core::oriented::{normalize_angle, oriented_iou};

use crate::Error;

/// Box layout of an evaluated sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    /// Boxes are `[x1, y1, x2, y2]`, the top-left and bottom-right corners.
    AxisAligned,
    /// Boxes are `[cx, cy, w, h, angle]`, the centre, size and rotation in radians.
    Oriented,
}

impl Geometry {
    /// Parses the Python spelling: `"axis_aligned"` or `"oriented"`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for any other name.
    pub fn parse(name: &str) -> Result<Self, Error> {
        match name {
            "axis_aligned" => Ok(Self::AxisAligned),
            "oriented" => Ok(Self::Oriented),
            _ => Err(Error::Invalid(format!(
                "geometry must be 'axis_aligned' or 'oriented', got {name:?}"
            ))),
        }
    }

    /// Number of coordinates read from each box.
    #[must_use]
    pub fn coordinates(self) -> usize {
        match self {
            Self::AxisAligned => 4,
            Self::Oriented => 5,
        }
    }
}

/// Intersection over union of two boxes.
///
/// Both boxes use the layout chosen by `geometry`. The fifth coordinate is
/// ignored for [`Geometry::AxisAligned`].
#[must_use]
pub fn iou(a: &[f64; 5], b: &[f64; 5], geometry: Geometry) -> f64 {
    match geometry {
        Geometry::AxisAligned => axis_aligned_iou(a, b),
        Geometry::Oriented => oriented_box_iou(a, b),
    }
}

/// Row-major `gt.len() x pred.len()` matrix of `IoU` values.
#[must_use]
pub fn similarity_matrix(gt: &[[f64; 5]], pred: &[[f64; 5]], geometry: Geometry) -> Vec<f64> {
    let mut matrix = vec![0.0; gt.len() * pred.len()];
    for (i, a) in gt.iter().enumerate() {
        for (j, b) in pred.iter().enumerate() {
            matrix[i * pred.len() + j] = iou(a, b, geometry);
        }
    }
    matrix
}

fn axis_aligned_iou(a: &[f64; 5], b: &[f64; 5]) -> f64 {
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let intersection = width * height;
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    let union = area_a + area_b - intersection;
    if area_a <= f64::EPSILON || area_b <= f64::EPSILON || union <= f64::EPSILON {
        0.0
    } else {
        intersection / union
    }
}

#[allow(clippy::float_cmp)] // Exact equality means the same box, whose IoU is 1.
fn oriented_box_iou(a: &[f64; 5], b: &[f64; 5]) -> f64 {
    if a == b {
        return 1.0;
    }
    let to_core = |box_: &[f64; 5]| {
        [
            box_[0] as f32,
            box_[1] as f32,
            box_[2] as f32,
            box_[3] as f32,
            normalize_angle(box_[4] as f32),
        ]
    };
    let value = f64::from(oriented_iou(to_core(a), to_core(b)));
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
