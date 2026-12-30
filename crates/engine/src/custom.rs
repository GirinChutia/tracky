//! Custom similarity factors: hooks that scale candidate pairs of a stage.
//!
//! A custom factor is called once per stage and frame, with views of the stage's
//! selected tracks and detections and all of its candidate pairs. It fills a slice
//! with one factor per pair, each finite and in `0..=1`, which the engine
//! multiplies into the pair's similarity before pruning. Nothing is allocated by
//! the engine itself for the call beyond buffers it reuses from frame to frame.

use tracky_core::boxes::{BoxesRef, OrientedBoxesRef};

/// Tracks seen by a [`CustomFactor`] for one match stage.
#[derive(Clone, Copy, Debug)]
pub struct CustomTracks<'a> {
    /// Track ids.
    pub ids: &'a [i64],
    /// The stage's track boxes as axis-aligned bounds: predicted, or last seen for
    /// `IoULastSeen`. For an oriented geometry these are the boxes' cached bounds;
    /// the boxes themselves are in [`CustomTracks::oriented_boxes`].
    pub boxes: BoxesRef<'a>,
    /// The stage's oriented track boxes `[cx, cy, w, h, angle]` when the tracker uses
    /// an oriented geometry, or `None` for axis-aligned boxes.
    pub oriented_boxes: Option<OrientedBoxesRef<'a>>,
    /// Score of each track's latest matched detection.
    pub scores: &'a [f32],
    /// Class of each track's latest matched detection.
    pub class_ids: &'a [i32],
    /// Lifecycle state of each track: 0 tentative, 1 confirmed, 2 lost.
    pub states: &'a [u8],
}

impl CustomTracks<'_> {
    /// Number of tracks in the stage.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the stage has no tracks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Detections seen by a [`CustomFactor`] for one match stage.
#[derive(Clone, Copy, Debug)]
pub struct CustomDetections<'a> {
    /// Boxes of the stage's detections as axis-aligned bounds. For an oriented geometry
    /// these are the boxes' cached bounds; the boxes themselves are in
    /// [`CustomDetections::oriented_boxes`].
    pub boxes: BoxesRef<'a>,
    /// The stage's oriented detection boxes `[cx, cy, w, h, angle]` when the tracker
    /// uses an oriented geometry, or `None` for axis-aligned boxes.
    pub oriented_boxes: Option<OrientedBoxesRef<'a>>,
    /// Detection scores.
    pub scores: &'a [f32],
    /// Detection class ids.
    pub class_ids: &'a [i32],
}

/// Shorter name for [`CustomDetections`].
pub type CustomDets<'a> = CustomDetections<'a>;

impl CustomDetections<'_> {
    /// Number of detections in the stage.
    #[must_use]
    pub fn len(&self) -> usize {
        self.boxes.len()
    }

    /// Whether the stage has no detections.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.boxes.is_empty()
    }
}

/// The candidate pairs a [`CustomFactor`] scores.
///
/// Each entry is a row into [`CustomTracks`] and a column into
/// [`CustomDetections`], in candidate order.
#[derive(Clone, Copy, Debug)]
pub struct CustomPairs<'a> {
    /// Track row of each candidate pair.
    pub tracks: &'a [u32],
    /// Detection column of each candidate pair.
    pub dets: &'a [u32],
}

impl CustomPairs<'_> {
    /// Number of candidate pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tracks.len()
    }

    /// Whether there are no candidate pairs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }
}

/// A custom similarity factor, called once per stage and frame with candidates.
///
/// `stage` is the zero-based match stage, and `factor_index` is the index of the
/// custom term in that stage's similarity product. The hook must fill `out` with
/// one factor per candidate pair, each finite and in `0..=1`. The engine
/// multiplies each pair's gain by its factor, then prunes pairs that fall to or
/// below the stage's minimum.
pub trait CustomFactor {
    /// Fill `out` with the factor of each candidate pair.
    ///
    /// # Errors
    ///
    /// A message describing why the factors could not be computed. The engine
    /// then refuses the frame and leaves its state unchanged.
    fn evaluate(
        &mut self,
        stage: usize,
        factor_index: usize,
        tracks: CustomTracks<'_>,
        dets: CustomDetections<'_>,
        pairs: CustomPairs<'_>,
        out: &mut [f32],
    ) -> Result<(), String>;
}
