//! Camera motion for tracky: how the background moved between two images.
//!
//! The method follows BoT-SORT, section 3.2, with our own parts: corners of the
//! background, followed by pyramidal Lucas and Kanade flow, and a robust fit of
//! a similarity by RANSAC. It works on `f32` images, reuses its buffers, and has
//! no dependencies and no `unsafe` code.

pub mod camera;
pub mod corners;
pub mod fit;
pub mod flow;
pub mod pyramid;
pub mod random;

pub use camera::{CameraMotion, Error, Estimate};
pub use pyramid::Image;
