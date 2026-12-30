//! Core building blocks of tracky: box overlap, motion, assignment and track
//! storage.
//!
//! Everything here works on `f32` arrays with one array per field, and reuses
//! the caller's buffers. After warm-up nothing allocates, unless a frame is
//! larger than any before it.

pub mod appearance;
pub mod assignment;
pub mod boxes;
pub mod candidates;
pub mod filter;
pub mod oriented;
pub mod overlap;
pub mod pairs;
pub mod state;
pub mod tracks;
