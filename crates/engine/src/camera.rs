//! The camera matrix of a frame: checked, and combined with the matrices of frames
//! that were skipped since the last tracked one.

use tracky_core::tracks::Affine;

use crate::error::Error;

/// A camera matrix as the caller gave it: its shape and its values in row order.
#[derive(Clone, Copy, Debug)]
pub struct CameraInput<'a> {
    /// The dimensions of the array. A matrix is `[2, 3]`.
    pub shape: &'a [usize],
    /// The values of the matrix, `a, b, tx, c, d, ty`, or nothing if the shape is wrong.
    pub values: &'a [f64],
}

/// The smallest stretch along x or y. Below it a box would shrink to nothing.
const SMALLEST_STRETCH: f64 = 0.01;
/// The largest stretch along x or y.
const LARGEST_STRETCH: f64 = 100.0;
/// The largest shift, in pixels.
const LARGEST_SHIFT: f64 = 1e6;

impl CameraInput<'_> {
    /// Check the matrix. The first problem found is reported.
    pub(crate) fn check(&self) -> Result<Affine, Error> {
        if self.shape.len() != 2 || self.shape[0] != 2 || self.shape[1] != 3 {
            return Err(Error::CameraShape {
                ndim: self.shape.len(),
                dims: [
                    self.shape.first().copied().unwrap_or(0),
                    self.shape.get(1).copied().unwrap_or(0),
                ],
            });
        }
        if self.values.len() != 6 {
            return Err(Error::CameraLength {
                len: self.values.len(),
            });
        }
        let v = self.values;
        if let Some(&value) = v.iter().find(|value| !value.is_finite()) {
            return Err(Error::CameraValue { value });
        }
        let m = Affine {
            a: v[0],
            b: v[1],
            tx: v[2],
            c: v[3],
            d: v[4],
            ty: v[5],
        };
        let determinant = m.a * m.d - m.b * m.c;
        if determinant.is_nan() || determinant <= 0.0 {
            return Err(Error::CameraDeterminant { value: determinant });
        }
        for (axis, stretch) in [("x", m.stretch_x()), ("y", m.stretch_y())] {
            if !(SMALLEST_STRETCH..=LARGEST_STRETCH).contains(&stretch) {
                return Err(Error::CameraStretch {
                    axis,
                    value: stretch,
                });
            }
        }
        for (name, shift) in [("tx", m.tx), ("ty", m.ty)] {
            if shift.abs() > LARGEST_SHIFT {
                return Err(Error::CameraShift { name, value: shift });
            }
        }
        Ok(m)
    }
}

/// Whether a matrix made by multiplying allowed ones is still allowed. Its shifts and
/// stretches are not checked again elsewhere, so they are checked here.
fn within_limits(m: &Affine) -> bool {
    [m.a, m.b, m.tx, m.c, m.d, m.ty]
        .iter()
        .all(|v| v.is_finite())
        && [m.stretch_x(), m.stretch_y()]
            .iter()
            .all(|s| (SMALLEST_STRETCH..=LARGEST_STRETCH).contains(s))
        && m.tx.abs() <= LARGEST_SHIFT
        && m.ty.abs() <= LARGEST_SHIFT
}

/// The motion to apply to the tracks at this call: the matrix given now, after the
/// motion kept from skipped frames, if any. Nothing is stored here.
pub(crate) fn effective(
    kept: Option<Affine>,
    camera: Option<CameraInput<'_>>,
) -> Result<Option<Affine>, Error> {
    match (camera, kept) {
        (None, kept) => Ok(kept),
        (Some(given), None) => given.check().map(Some),
        (Some(given), Some(kept)) => {
            // The given matrix starts from the frame of the skipped call, so it comes
            // after the kept one.
            let combined = kept.then(given.check()?);
            if within_limits(&combined) {
                Ok(Some(combined))
            } else {
                Err(Error::CameraCombined)
            }
        }
    }
}
