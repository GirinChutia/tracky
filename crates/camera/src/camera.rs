//! `CameraMotion`: the camera motion from each image to the one after it.

use std::fmt;

use crate::corners::Corners;
use crate::fit::{self, Similarity};
use crate::flow;
use crate::pyramid::{Image, MIN_SIDE, Pyramid};
use crate::random::SplitMix64;

/// The range of the `size` option, in pixels.
pub const MIN_SIZE: usize = 64;
/// See `MIN_SIZE`.
pub const MAX_SIZE: usize = 4096;

/// Fewest followed corners for a fit, and fewest agreeing with it.
const MIN_FOLLOWED: usize = 12;
const MIN_AGREEING: usize = 10;
/// The share of followed corners that must agree, in percent.
const MIN_AGREEING_PERCENT: usize = 30;

/// Whether a fit with `agreeing` of the `followed` corners is kept: enough corners
/// followed, enough of them agreeing, and a large enough share.
fn accepted(followed: usize, agreeing: usize) -> bool {
    followed >= MIN_FOLLOWED
        && agreeing >= MIN_AGREEING
        && agreeing * 100 >= MIN_AGREEING_PERCENT * followed
}

/// Fixed, so that the same images always give the same motion. It is set again at
/// every update, so the answer does not depend on earlier frames.
const SEED: u64 = 0x7A11_C0DE_5EED_0001;

/// Image shape: height, width and channels.
type Shape = (usize, usize, usize);

/// The result of one update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    /// `[[a, b, tx], [c, d, ty]]` maps pixels of the previous image to this one.
    pub matrix: [[f64; 3]; 2],
    /// Whether a motion was measured. If not, `matrix` is the identity.
    pub ok: bool,
}

/// A rejected input. Nothing changes when an update returns one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// `size` is outside `MIN_SIZE..=MAX_SIZE`.
    Size(usize),
    /// `image` is not bytes of shape `[height, width]` or `[height, width, 3]`.
    Shape,
    /// The image is not the shape of the first one. The shape is `(height, width,
    /// channels)`.
    Changed {
        /// The shape of the first image.
        before: Shape,
        /// The shape given now.
        after: Shape,
    },
    /// The image is too small after shrinking.
    TooSmall {
        /// Height of the shrunk image.
        height: usize,
        /// Width of the shrunk image.
        width: usize,
    },
    /// `boxes` is not a whole number of `[x1, y1, x2, y2]` with finite values.
    Boxes,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Size(size) => write!(f, "size must be from {MIN_SIZE} to {MAX_SIZE}, got {size}"),
            Self::Shape => write!(
                f,
                "image must be uint8 with shape [height, width] or [height, width, 3]"
            ),
            Self::Changed { before, after } => write!(
                f,
                "image has shape {after:?}, but the first image had {before:?}. Call reset() \
                 before a video of another size"
            ),
            Self::TooSmall { height, width } => write!(
                f,
                "image must be at least {MIN_SIDE} pixels on each side after shrinking, got \
                 {height} x {width}. Use a larger image or a larger size"
            ),
            Self::Boxes => write!(f, "boxes must be [N, 4] with finite values"),
        }
    }
}

impl std::error::Error for Error {}

/// Estimates how the camera moved between consecutive images. Each call takes
/// the next image; the motion is from the image before it.
#[derive(Debug)]
pub struct CameraMotion {
    size: usize,
    /// The shape of the first image since the last reset.
    shape: Option<Shape>,
    /// The shrink factor for that shape.
    factor: usize,
    /// The image before this one, and this one, with their levels.
    previous: Pyramid,
    current: Pyramid,
    /// Corners of the previous image, in shrunk pixels.
    corners: Vec<[f32; 2]>,
    /// The boxes of the image taken by `load`, for `run`.
    boxes: Vec<f64>,
    /// Whether `previous` holds an image.
    primed: bool,
    finder: Corners,
    pairs: Vec<[f64; 4]>,
    agreeing: Vec<[f64; 4]>,
}

impl CameraMotion {
    /// An estimator that shrinks images until their longer side is at most `size`.
    ///
    /// # Errors
    ///
    /// `Error::Size` if `size` is outside `MIN_SIZE..=MAX_SIZE`.
    pub fn new(size: usize) -> Result<Self, Error> {
        if !(MIN_SIZE..=MAX_SIZE).contains(&size) {
            return Err(Error::Size(size));
        }
        Ok(Self {
            size,
            shape: None,
            factor: 1,
            previous: Pyramid::default(),
            current: Pyramid::default(),
            corners: Vec::new(),
            boxes: Vec::new(),
            primed: false,
            finder: Corners::default(),
            pairs: Vec::new(),
            agreeing: Vec::new(),
        })
    }

    /// Forgets the previous image and the shape, for a new video. The buffers stay.
    pub fn reset(&mut self) {
        self.shape = None;
        self.primed = false;
        self.corners.clear();
    }

    /// Takes the next image and returns the motion from the previous one.
    ///
    /// `boxes` are flat `[x1, y1, x2, y2]` values in image pixels, four per box,
    /// where objects may move on their own. No corners are taken within 4 shrunk pixels
    /// of them.
    ///
    /// # Errors
    ///
    /// See `Error`. Nothing changes when an error is returned.
    pub fn update(&mut self, image: Image<'_>, boxes: &[f64]) -> Result<Estimate, Error> {
        Ok(self.load(image, boxes)?.run())
    }

    /// Takes the next image and its boxes. Only the image is shrunk, and the boxes are
    /// copied, so the caller's memory is not needed after this returns, and `run` can
    /// then work without it. Nothing changes when an error is returned.
    ///
    /// # Errors
    ///
    /// See `Error`.
    pub fn load(&mut self, image: Image<'_>, boxes: &[f64]) -> Result<Frame<'_>, Error> {
        let shape = (image.height, image.width, image.channels);
        let expected = image
            .height
            .checked_mul(image.width)
            .and_then(|n| n.checked_mul(image.channels));
        if !matches!(image.channels, 1 | 3) || expected != Some(image.data.len()) {
            return Err(Error::Shape);
        }
        match self.shape {
            Some(before) if before != shape => {
                return Err(Error::Changed {
                    before,
                    after: shape,
                });
            }
            _ => {}
        }
        // The longer side goes to at most `size`, by a whole factor.
        let factor = image.height.max(image.width).div_ceil(self.size).max(1);
        let (height, width) = (image.height / factor, image.width / factor);
        if height.min(width) < MIN_SIDE {
            return Err(Error::TooSmall { height, width });
        }
        if boxes.len() % 4 != 0 || !boxes.iter().all(|v| v.is_finite()) {
            return Err(Error::Boxes);
        }

        self.shape = Some(shape);
        self.factor = factor;
        self.current.shrink(image, factor);
        self.boxes.clear();
        self.boxes.extend_from_slice(boxes);
        Ok(Frame { camera: self })
    }
}

/// An image taken by `CameraMotion::load`, waiting for `run`.
#[derive(Debug)]
#[must_use = "the motion is measured by `run`"]
pub struct Frame<'a> {
    camera: &'a mut CameraMotion,
}

impl Frame<'_> {
    /// Measures the motion from the previous image and makes this one the previous.
    /// It reads only the copies that `load` made.
    #[must_use]
    pub fn run(self) -> Estimate {
        let camera = self.camera;
        camera.current.finish();
        let mut estimate = Estimate {
            matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ok: false,
        };
        if camera.primed {
            flow::track(
                &camera.previous,
                &camera.current,
                &camera.corners,
                &mut camera.pairs,
            );
            estimate = fit_motion(&camera.pairs, camera.factor, &mut camera.agreeing);
        }
        // The corners are for the next call, so they are taken in this image.
        camera.finder.pick(
            &camera.current.levels[0],
            camera.factor,
            &camera.boxes,
            &mut camera.corners,
        );
        std::mem::swap(&mut camera.previous, &mut camera.current);
        camera.primed = true;
        estimate
    }
}

/// The motion that the followed corners `pairs` show, in full-size pixels, if it is
/// kept. Otherwise the identity, with `ok` false. `agreeing` is scratch space.
#[must_use]
fn fit_motion(pairs: &[[f64; 4]], factor: usize, agreeing: &mut Vec<[f64; 4]>) -> Estimate {
    let followed = pairs.len();
    let mut rng = SplitMix64::new(SEED);
    if let Some((model, count)) = fit::robust(pairs, &mut rng, agreeing) {
        if accepted(followed, count) {
            return Estimate {
                matrix: full_matrix(model, factor),
                ok: true,
            };
        }
    }
    Estimate {
        matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ok: false,
    }
}

/// The model in shrunk pixels as a matrix for full-size pixels.
///
/// A shrunk pixel `p` is centred at full-size `f p + c`, with `c = (f - 1) / 2`. So a
/// shrunk map `x' = A x + t` is `X' = A X + (f t + c - A c)` in full size.
fn full_matrix(model: Similarity, factor: usize) -> [[f64; 3]; 2] {
    let f = factor as f64;
    let c = (f - 1.0) / 2.0;
    let (a00, a01, a10, a11) = (model.a, -model.b, model.b, model.a);
    [
        [a00, a01, f * model.tx + c * (1.0 - a00 - a01)],
        [a10, a11, f * model.ty + c * (1.0 - a10 - a11)],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zoom_about_the_centre_of_a_shrunk_image_keeps_full_size_pixel_centres() {
        // Factor 3: shrunk pixel p is centred at full-size 3 p + 1. A zoom by 2 maps
        // shrunk p to 2 p, which is full-size 6 p + 1 = 2 (3 p + 1) - 1, so the
        // full-size shift is -1 in each direction. Without the half-pixel term it is 0.
        let zoom = Similarity {
            a: 2.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
        };
        assert_eq!(full_matrix(zoom, 3), [[2.0, 0.0, -1.0], [0.0, 2.0, -1.0]]);
        // A shift of 5 shrunk pixels is 15 full-size pixels, with no half-pixel term.
        let shift = Similarity {
            a: 1.0,
            b: 0.0,
            tx: 5.0,
            ty: -2.0,
        };
        assert_eq!(full_matrix(shift, 3), [[1.0, 0.0, 15.0], [0.0, 1.0, -6.0]]);
    }

    /// `followed` pairs, of which `moving` move by 5 px in x, as the camera does, and the
    /// rest end at points that no one shift explains.
    fn pairs(followed: usize, moving: usize) -> Vec<[f64; 4]> {
        (0..followed)
            .map(|k| {
                let x = 10.0 + 20.0 * k as f64;
                if k < moving {
                    [x, 30.0, x + 5.0, 30.0]
                } else {
                    [
                        x,
                        70.0,
                        x + 13.0 + 3.0 * k as f64,
                        70.0 - 7.0 - 2.0 * k as f64,
                    ]
                }
            })
            .collect()
    }

    #[test]
    fn enough_agreeing_corners_keep_the_motion() {
        // 10 of 12 agree: 10 is enough, and it is 83 %.
        let estimate = fit_motion(&pairs(12, 10), 1, &mut Vec::new());
        assert!(estimate.ok);
        assert_eq!(estimate.matrix, [[1.0, 0.0, 5.0], [0.0, 1.0, 0.0]]);
    }

    #[test]
    fn too_few_agreeing_corners_give_the_identity_and_ok_false() {
        // 6 of 12 agree: 6 is below 10, though it is 50 %. The motion must not be kept.
        let estimate = fit_motion(&pairs(12, 6), 1, &mut Vec::new());
        assert!(!estimate.ok);
        assert_eq!(estimate.matrix, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    }

    #[test]
    fn a_fit_needs_twelve_followed_corners() {
        assert!(accepted(12, 12));
        assert!(!accepted(11, 11));
    }

    #[test]
    fn a_fit_needs_ten_agreeing_corners() {
        assert!(accepted(12, 10));
        assert!(!accepted(12, 9));
    }

    #[test]
    fn a_fit_needs_thirty_percent_of_the_followed_corners() {
        // 12 of 40 is exactly 30 %. 11 of 40 is 27.5 %.
        assert!(accepted(40, 12));
        assert!(!accepted(40, 11));
    }
}
