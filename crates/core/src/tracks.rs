//! Track storage with a fixed capacity and one array per field.
//!
//! Rows `0..len` are live and stay in creation order, so they are also in id
//! order and output order is stable. Every buffer is allocated by
//! [`Tracks::new`] and never grows.
//!
//! A storage made by [`Tracks::with_history`] also keeps each track's latest
//! observations, and can replay the frames a track was missing.
//!
//! # Errors
//!
//! A full storage is a normal condition and returns [`TracksFull`]. Everything
//! else is a bug in the caller and panics: zero capacity, slices of different
//! lengths, or a row or detection index out of range.

use std::fmt;

use crate::appearance::{NO_SLOT, Slots, TrackVectors, mix};
use crate::boxes::{Boxes, BoxesRef, OrientedBoxes, OrientedBoxesRef};
use crate::filter::{Coord, Noise};
use crate::oriented::{align_oriented, normalize_angle};

mod camera;
mod history;
mod state;

pub use camera::Affine;
use history::{History, Replay};
pub use history::{Observation, RewindBoxes};

/// Smallest width and height of a track, in pixels. It keeps sizes positive when
/// a box shrinks, and keeps `x2 > x1` in `f32` for coordinates up to about
/// 100,000. A smaller detection is stored at this size.
pub const MIN_SIZE: f32 = 0.01;

/// Make room for `capacity` values without changing `values`. Used when the tracker's
/// `max_tracks` changes.
pub(super) fn fit_capacity<T>(values: &mut Vec<T>, capacity: usize) {
    if values.capacity() < capacity {
        values.reserve_exact(capacity - values.len());
    } else if values.capacity() > capacity {
        values.shrink_to(capacity);
    }
}

/// Where a track is in its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TrackState {
    /// New and not yet confirmed.
    Tentative = 0,
    /// Confirmed and recently matched.
    Confirmed = 1,
    /// Confirmed and currently unmatched.
    Lost = 2,
}

/// How a track moves between frames for the oriented prediction helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    /// Constant-velocity Kalman prediction.
    ConstantVelocity,
    /// Advance at the average velocity set by [`Tracks::follow_oriented`].
    AverageVelocity {
        /// Observations the average spans.
        steps: usize,
    },
    /// Keep the track where it was last seen.
    Stationary,
}

/// No free row is left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TracksFull {
    /// The fixed capacity.
    pub capacity: usize,
}

impl fmt::Display for TracksFull {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "track storage is full ({} tracks)", self.capacity)
    }
}

impl std::error::Error for TracksFull {}

/// All tracks of one tracker.
#[derive(Debug)]
pub struct Tracks {
    capacity: usize,
    next_id: i64,

    cx: Coord,
    cy: Coord,
    w: Coord,
    h: Coord,
    angle: Option<Coord>,
    id: Vec<i64>,
    state: Vec<TrackState>,
    score: Vec<f32>,
    class_id: Vec<i32>,
    det_index: Vec<i32>,
    hits: Vec<u32>,
    start_time: Vec<f64>,
    last_seen: Vec<f64>,
    last_embedded: Vec<f64>,
    /// 1 if the track was lost at a border while the camera panned, else 0.
    away: Vec<u8>,
    history: History,
    replay: Option<Replay>,
    /// The slot of each track's appearance memory, or [`NO_SLOT`]. Empty until
    /// [`Tracks::set_appearance_width`]. A row moves with its slot number, so the vectors
    /// themselves never move.
    slot: Vec<u32>,
    /// The storage of the appearance memories.
    memory: Slots,

    // Scratch.
    keep: Vec<u32>,
    size_w: Vec<f32>,
    size_h: Vec<f32>,
    z_cx: Vec<f32>,
    z_cy: Vec<f32>,
    z_w: Vec<f32>,
    z_h: Vec<f32>,
    z_angle: Vec<f32>,
    last_time: Option<f64>,
}

impl Tracks {
    /// Empty storage for up to `capacity` tracks, without history.
    ///
    /// # Panics
    ///
    /// If `capacity` is 0 or does not fit in a `u32`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        assert!(
            capacity > 0 && u32::try_from(capacity).is_ok(),
            "capacity must be between 1 and u32::MAX, got {capacity}"
        );
        Self {
            capacity,
            next_id: 1,
            cx: Coord::with_capacity(capacity),
            cy: Coord::with_capacity(capacity),
            w: Coord::with_capacity(capacity),
            h: Coord::with_capacity(capacity),
            angle: None,
            id: Vec::with_capacity(capacity),
            state: Vec::with_capacity(capacity),
            score: Vec::with_capacity(capacity),
            class_id: Vec::with_capacity(capacity),
            det_index: Vec::with_capacity(capacity),
            hits: Vec::with_capacity(capacity),
            start_time: Vec::with_capacity(capacity),
            last_seen: Vec::with_capacity(capacity),
            last_embedded: Vec::with_capacity(capacity),
            away: Vec::with_capacity(capacity),
            history: History::default(),
            replay: None,
            slot: Vec::with_capacity(capacity),
            memory: Slots::default(),
            keep: Vec::with_capacity(capacity),
            size_w: Vec::with_capacity(capacity),
            size_h: Vec::with_capacity(capacity),
            z_cx: Vec::with_capacity(capacity),
            z_cy: Vec::with_capacity(capacity),
            z_w: Vec::with_capacity(capacity),
            z_h: Vec::with_capacity(capacity),
            z_angle: Vec::new(),
            last_time: None,
        }
    }

    /// Number of tracks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id.len()
    }

    /// Whether there are no tracks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }

    /// Most tracks that fit.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Filter state of the box centre x.
    #[must_use]
    pub fn cx(&self) -> &Coord {
        &self.cx
    }

    /// Filter state of the box centre y.
    #[must_use]
    pub fn cy(&self) -> &Coord {
        &self.cy
    }

    /// Filter state of the box width.
    #[must_use]
    pub fn w(&self) -> &Coord {
        &self.w
    }

    /// Filter state of the box height.
    #[must_use]
    pub fn h(&self) -> &Coord {
        &self.h
    }

    /// Filter state of the box angle, or `None` for an axis-aligned storage.
    #[must_use]
    pub fn angle(&self) -> Option<&Coord> {
        self.angle.as_ref()
    }

    /// Whether this storage filters an angle coordinate.
    #[must_use]
    pub fn is_oriented(&self) -> bool {
        self.angle.is_some()
    }

    /// Predicted position variance of each coordinate, in order `cx, cy, w, h`.
    #[must_use]
    pub fn position_variances(&self) -> [&[f32]; 4] {
        [&self.cx.p_pp, &self.cy.p_pp, &self.w.p_pp, &self.h.p_pp]
    }

    /// Track ids, strictly increasing with the row.
    #[must_use]
    pub fn id(&self) -> &[i64] {
        &self.id
    }

    /// Life cycle states.
    #[must_use]
    pub fn state(&self) -> &[TrackState] {
        &self.state
    }

    /// Life cycle states, for the caller's rules to change.
    pub fn state_mut(&mut self) -> &mut [TrackState] {
        &mut self.state
    }

    /// Score of the latest matched detection.
    #[must_use]
    pub fn score(&self) -> &[f32] {
        &self.score
    }

    /// Class of the latest matched detection.
    #[must_use]
    pub fn class_id(&self) -> &[i32] {
        &self.class_id
    }

    /// Row of the matched detection in this frame's input, or -1.
    #[must_use]
    pub fn det_index(&self) -> &[i32] {
        &self.det_index
    }

    /// Detection rows, for the caller to reset to -1 at the start of a frame.
    pub fn det_index_mut(&mut self) -> &mut [i32] {
        &mut self.det_index
    }

    /// Number of detections matched so far, counting the first.
    #[must_use]
    pub fn hits(&self) -> &[u32] {
        &self.hits
    }

    /// Time each track was added, in seconds.
    #[must_use]
    pub fn start_time(&self) -> &[f64] {
        &self.start_time
    }

    /// Time of the latest match, in seconds.
    #[must_use]
    pub fn last_seen(&self) -> &[f64] {
        &self.last_seen
    }

    /// Time of each track's latest appearance embedding, in seconds. 0 for a track
    /// that has not been embedded yet.
    #[must_use]
    pub fn last_embedded(&self) -> &[f64] {
        &self.last_embedded
    }

    /// Whether each track is flagged as carried out of view by the camera.
    #[must_use]
    pub fn away(&self) -> &[u8] {
        &self.away
    }

    /// Whether each track is flagged as carried out of view by the camera, to change.
    pub fn away_mut(&mut self) -> &mut [u8] {
        &mut self.away
    }

    /// Record that track `row` was embedded at `time` seconds.
    ///
    /// # Panics
    ///
    /// If `row` is out of range.
    pub fn set_last_embedded(&mut self, row: usize, time: f64) {
        assert!(row < self.len(), "row {row} out of range");
        self.last_embedded[row] = time;
    }

    /// Remove all tracks. Ids are not reused afterwards.
    pub fn clear(&mut self) {
        self.keep.clear();
        self.compact(0);
        // The width may change after a reset, as the memory is empty again.
        self.memory.set_width(0);
        self.last_time = None;
    }

    /// Change the capacity, history depth and replay storage after a live reconfigure.
    /// The caller has checked that every compatible value fits.
    ///
    /// # Panics
    ///
    /// If `capacity` is smaller than the number of live tracks or is 0, or if replay is
    /// requested without a history.
    pub fn reconfigure(&mut self, capacity: usize, depth: usize, replay: bool) {
        assert!(
            capacity >= self.len() && capacity > 0 && u32::try_from(capacity).is_ok(),
            "capacity must fit the live tracks and be between 1 and u32::MAX, got {capacity}"
        );
        assert!(!replay || depth > 0, "a replay needs the last observation");
        let shrunk = capacity < self.capacity;
        self.capacity = capacity;
        for c in [&mut self.cx, &mut self.cy, &mut self.w, &mut self.h] {
            for v in [
                &mut c.pos,
                &mut c.vel,
                &mut c.p_pp,
                &mut c.p_pv,
                &mut c.p_vv,
            ] {
                fit_capacity(v, capacity);
            }
        }
        if let Some(angle) = &mut self.angle {
            for v in [
                &mut angle.pos,
                &mut angle.vel,
                &mut angle.p_pp,
                &mut angle.p_pv,
                &mut angle.p_vv,
            ] {
                fit_capacity(v, capacity);
            }
        }
        fit_capacity(&mut self.id, capacity);
        fit_capacity(&mut self.state, capacity);
        fit_capacity(&mut self.score, capacity);
        fit_capacity(&mut self.class_id, capacity);
        fit_capacity(&mut self.det_index, capacity);
        fit_capacity(&mut self.hits, capacity);
        fit_capacity(&mut self.start_time, capacity);
        fit_capacity(&mut self.last_seen, capacity);
        fit_capacity(&mut self.last_embedded, capacity);
        fit_capacity(&mut self.away, capacity);
        if self.memory.dim() > 0 {
            fit_capacity(&mut self.slot, capacity);
            if shrunk {
                // The storage invariant is that there are no more slots than tracks that
                // could be alive at once.
                self.memory.compact(&mut self.slot);
            }
        }
        fit_capacity(&mut self.keep, capacity);
        fit_capacity(&mut self.size_w, capacity);
        fit_capacity(&mut self.size_h, capacity);
        fit_capacity(&mut self.z_cx, capacity);
        fit_capacity(&mut self.z_cy, capacity);
        fit_capacity(&mut self.z_w, capacity);
        fit_capacity(&mut self.z_h, capacity);
        if self.angle.is_some() {
            fit_capacity(&mut self.z_angle, capacity);
        }
        let old_depth = self.history.depth;
        self.history.reconfigure(depth, capacity);
        if old_depth == 0 && depth > 0 && !self.is_empty() {
            // Start the history of existing tracks from their current state, so a
            // last-seen stage can be turned on while tracking.
            for row in 0..self.len() {
                let [cx, cy, w, h] = [
                    self.cx.pos[row],
                    self.cy.pos[row],
                    self.w.pos[row],
                    self.h.pos[row],
                ];
                let bbox = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h];
                if let Some(angle) = &self.angle {
                    let angle = normalize_angle(angle.pos[row]);
                    self.start_history_oriented(row, [cx, cy, w, h, angle], self.last_seen[row]);
                } else {
                    self.start_history(row, bbox, self.last_seen[row]);
                }
            }
        }
        match (self.replay.is_some(), replay) {
            (true, true) => {
                if let Some(state) = &mut self.replay {
                    state.fit_capacity(capacity);
                }
            }
            (true, false) => self.replay = None,
            (false, true) => self.replay = Some(Replay::new(capacity, self.angle.is_some())),
            (false, false) => {}
        }
    }

    /// The appearance memory of every track, one row each. A track without a vector has no
    /// row to read.
    #[must_use]
    pub fn appearance(&self) -> TrackVectors<'_> {
        TrackVectors {
            slots: &self.memory,
            slot: &self.slot,
        }
    }

    /// Fix the number of numbers per appearance vector. The memory is allocated
    /// now, not before, and grows with the tracks.
    ///
    /// # Panics
    ///
    /// If there are tracks and `dim` differs from a width already in use, or `dim` is 0.
    pub fn set_appearance_width(&mut self, dim: usize) {
        assert!(dim > 0, "appearance width must be at least 1");
        if self.memory.dim() == dim {
            if self.slot.len() < self.len() {
                self.slot.resize(self.len(), NO_SLOT);
            }
            return;
        }
        assert!(
            self.memory.dim() == 0 || self.is_empty(),
            "appearance width changed while tracks exist"
        );
        self.memory.set_width(dim);
        self.slot.clear();
        self.slot.resize(self.len(), NO_SLOT);
    }

    /// Store `f` as the memory of `row`, which must be a unit vector. The row takes a slot
    /// if it has none; a freed one is reused first.
    pub fn set_vector(&mut self, row: usize, f: &[f32]) {
        if self.slot[row] == NO_SLOT {
            self.slot[row] = self.memory.take();
        }
        self.memory.row_mut(self.slot[row]).copy_from_slice(f);
    }

    /// Mix the unit vector `f` into the memory of `row`:
    /// `e = normalized(share * e + (1 - share) * f)`. A row without memory takes
    /// `f`. A result of length 0 leaves the memory as it was.
    ///
    /// Returns whether the memory was created or mixed; `false` if the mix was
    /// refused because it was too short.
    #[must_use]
    pub fn mix_vector(&mut self, row: usize, f: &[f32], share: f32) -> bool {
        let slot = self.slot[row];
        if slot == NO_SLOT {
            self.set_vector(row, f);
            return true;
        }
        mix(self.memory.row_mut(slot), f, share)
    }

    /// Add a tentative track from a detection box `[x1, y1, x2, y2]` in pixels
    /// and return its row. `time` is in seconds.
    ///
    /// # Errors
    ///
    /// [`TracksFull`] if there is no free row; nothing changes then.
    pub fn add(
        &mut self,
        [x1, y1, x2, y2]: [f32; 4],
        score: f32,
        class_id: i32,
        det_index: i32,
        time: f64,
        noise: Noise,
    ) -> Result<usize, TracksFull> {
        let row = self.len();
        if row == self.capacity {
            return Err(TracksFull {
                capacity: self.capacity,
            });
        }
        let w = at_least_min(x2 - x1);
        let h = at_least_min(y2 - y1);
        for (c, pos, size) in [
            (&mut self.cx, f32::midpoint(x1, x2), w),
            (&mut self.cy, f32::midpoint(y1, y2), h),
            (&mut self.w, w, w),
            (&mut self.h, h, h),
        ] {
            for v in [
                &mut c.pos,
                &mut c.vel,
                &mut c.p_pp,
                &mut c.p_pv,
                &mut c.p_vv,
            ] {
                v.push(0.0);
            }
            c.set_initial(row, pos, size, noise);
        }
        self.id.push(self.next_id);
        self.next_id += 1;
        self.state.push(TrackState::Tentative);
        self.score.push(score);
        self.class_id.push(class_id);
        self.det_index.push(det_index);
        self.hits.push(1);
        self.start_time.push(time);
        self.last_seen.push(time);
        self.last_embedded.push(0.0);
        self.away.push(0);
        self.start_history(row, [x1, y1, x2, y2], time);
        if self.memory.dim() > 0 {
            // No vector yet: the caller stores one with `set_vector`, which takes a slot then.
            self.slot.push(NO_SLOT);
        }
        Ok(row)
    }

    /// Add a tentative oriented track from `[cx, cy, w, h, angle]` and return
    /// its row. `angle` is normalized into the canonical range for the first
    /// state; later states keep it continuous. `time` is in seconds.
    ///
    /// # Errors
    ///
    /// [`TracksFull`] if there is no free row; nothing changes then.
    ///
    /// # Panics
    ///
    /// If the storage was not made oriented, or the box has a non-finite value.
    pub fn add_oriented(
        &mut self,
        [cx, cy, w, h, angle]: [f32; 5],
        score: f32,
        class_id: i32,
        det_index: i32,
        time: f64,
        noise: Noise,
    ) -> Result<usize, TracksFull> {
        assert!(
            self.angle.is_some(),
            "add_oriented needs an oriented storage"
        );
        let row = self.len();
        if row == self.capacity {
            return Err(TracksFull {
                capacity: self.capacity,
            });
        }
        let w = at_least_min(w);
        let h = at_least_min(h);
        for (c, pos, size) in [
            (&mut self.cx, cx, w),
            (&mut self.cy, cy, h),
            (&mut self.w, w, w),
            (&mut self.h, h, h),
        ] {
            for v in [
                &mut c.pos,
                &mut c.vel,
                &mut c.p_pp,
                &mut c.p_pv,
                &mut c.p_vv,
            ] {
                v.push(0.0);
            }
            c.set_initial(row, pos, size, noise);
        }
        let initial_angle = normalize_angle(angle);
        let angle_coord = self.angle.as_mut().expect("oriented storage has an angle");
        for v in [
            &mut angle_coord.pos,
            &mut angle_coord.vel,
            &mut angle_coord.p_pp,
            &mut angle_coord.p_pv,
            &mut angle_coord.p_vv,
        ] {
            v.push(0.0);
        }
        angle_coord.set_initial(row, initial_angle, 1.0, noise);
        self.id.push(self.next_id);
        self.next_id += 1;
        self.state.push(TrackState::Tentative);
        self.score.push(score);
        self.class_id.push(class_id);
        self.det_index.push(det_index);
        self.hits.push(1);
        self.start_time.push(time);
        self.last_seen.push(time);
        self.last_embedded.push(0.0);
        self.away.push(0);
        self.start_history_oriented(row, [cx, cy, w, h, initial_angle], time);
        if self.memory.dim() > 0 {
            self.slot.push(NO_SLOT);
        }
        if self.last_time.is_none() {
            self.last_time = Some(time);
        }
        Ok(row)
    }

    /// Record that `row` matched a detection at `time` seconds: set score, class
    /// and detection row, and count the hit. The filter and the state are not
    /// changed.
    pub fn set_match(&mut self, row: usize, score: f32, class_id: i32, det_index: i32, time: f64) {
        self.score[row] = score;
        self.class_id[row] = class_id;
        self.det_index[row] = det_index;
        self.hits[row] = self.hits[row].saturating_add(1);
        self.last_seen[row] = time;
    }

    /// Remove one row. Later rows move down by one and keep their order.
    ///
    /// # Panics
    ///
    /// If `row` is out of range.
    pub fn remove(&mut self, row: usize) {
        assert!(row < self.len(), "row {row} out of range");
        self.release_slot(row);
        self.for_each_array(|a| a.remove(row));
    }

    /// Give the memory slot of `row`, if it has one, back for reuse. Nothing moves.
    fn release_slot(&mut self, row: usize) {
        if self.memory.dim() > 0 {
            self.memory.release(self.slot[row]);
        }
    }

    /// Keep the rows for which `keep` returns true, in their order. `keep` is
    /// called once per row, in order, and always sees the storage unchanged.
    pub fn retain(&mut self, mut keep: impl FnMut(&Self, usize) -> bool) {
        let mut kept = std::mem::take(&mut self.keep);
        kept.clear();
        let n = self.len();
        kept.extend((0..n as u32).filter(|&i| keep(self, i as usize)));
        // The slots of the rows that go are freed before any row moves.
        if self.memory.dim() > 0 {
            let mut next = kept.iter().peekable();
            for i in 0..n as u32 {
                if next.peek() == Some(&&i) {
                    next.next();
                } else {
                    self.memory.release(self.slot[i as usize]);
                }
            }
        }
        // Rows before the first removed one do not move.
        let first = kept
            .iter()
            .enumerate()
            .position(|(new, &old)| new != old as usize)
            .unwrap_or(kept.len());
        self.keep = kept;
        if self.keep.len() < n {
            self.compact(first);
        }
    }

    /// Move row `keep[i]` to row `i` for `i >= first` and drop the rest.
    fn compact(&mut self, first: usize) {
        let kept = std::mem::take(&mut self.keep);
        self.for_each_array(|a| a.gather(&kept, first));
        self.keep = kept;
    }

    /// Apply `f` to every per-track array.
    fn for_each_array(&mut self, mut f: impl FnMut(&mut dyn Column)) {
        for c in [&mut self.cx, &mut self.cy, &mut self.w, &mut self.h] {
            f(&mut c.pos);
            f(&mut c.vel);
            f(&mut c.p_pp);
            f(&mut c.p_pv);
            f(&mut c.p_vv);
        }
        if let Some(angle) = &mut self.angle {
            f(&mut angle.pos);
            f(&mut angle.vel);
            f(&mut angle.p_pp);
            f(&mut angle.p_pv);
            f(&mut angle.p_vv);
        }
        f(&mut self.id);
        f(&mut self.state);
        f(&mut self.score);
        f(&mut self.class_id);
        f(&mut self.det_index);
        f(&mut self.hits);
        f(&mut self.start_time);
        f(&mut self.last_seen);
        f(&mut self.last_embedded);
        f(&mut self.away);
        if self.history.depth > 0 {
            f(&mut self.history);
        }
        if let Some(replay) = &mut self.replay {
            f(&mut replay.snapshot);
            if replay.oriented {
                f(&mut replay.angle_snapshot);
            }
            f(&mut replay.missed);
        }
        // Only the slot numbers move. The vectors stay in their slots.
        if self.memory.dim() > 0 {
            f(&mut self.slot);
        }
    }

    /// The lost track seen longest ago, the one to evict when full. Ties go to
    /// the oldest id. `None` if no track is lost.
    #[must_use]
    pub fn longest_unseen_lost(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for row in 0..self.len() {
            // Strictly earlier only: the first of a tie has the lowest id.
            if self.state[row] == TrackState::Lost
                && best.is_none_or(|b| self.last_seen[row] < self.last_seen[b])
            {
                best = Some(row);
            }
        }
        best
    }

    /// Stop the width and height velocities of every track not matched since
    /// `previous_time` (that is, missed on the previous frame).
    pub fn freeze_unseen_sizes(&mut self, previous_time: f64) {
        for row in 0..self.len() {
            if self.last_seen[row] < previous_time {
                self.w.vel[row] = 0.0;
                self.h.vel[row] = 0.0;
            }
        }
    }

    /// Clear every track's away flag.
    pub fn clear_away(&mut self) {
        self.away.fill(0);
    }

    /// Move every track forward by `dt >= 0` seconds. Process noise of `cx` and
    /// `w` scales with the width before this call, that of `cy` and `h` with the
    /// height. A size that would fall below [`MIN_SIZE`] stops there and stops
    /// shrinking.
    pub fn predict(&mut self, dt: f32, noise: Noise) {
        predict_box(
            [&mut self.cx, &mut self.cy, &mut self.w, &mut self.h],
            [&mut self.size_w, &mut self.size_h],
            dt,
            noise,
        );
        if let Some(angle) = &mut self.angle {
            angle.predict_unit(dt, noise);
        }
    }

    /// Move an oriented storage to `time` seconds and write the predicted boxes
    /// to `boxes` with normalized angles. The filter keeps each angle continuous
    /// and unwrapped.
    ///
    /// # Panics
    ///
    /// If the storage is axis-aligned.
    pub fn predict_oriented(
        &mut self,
        time: f64,
        noise: Noise,
        motion: Motion,
        boxes: &mut OrientedBoxes,
    ) {
        assert!(
            self.angle.is_some(),
            "predict_oriented needs an oriented storage"
        );
        let dt = match self.last_time {
            Some(previous) => ((time - previous).max(0.0) as f32).min(f32::MAX),
            None => 0.0,
        };
        self.last_time = Some(time);
        match motion {
            Motion::ConstantVelocity => self.predict(dt, noise),
            Motion::AverageVelocity { .. } => self.advance(dt),
            Motion::Stationary => {}
        }
        self.last_boxes_oriented(boxes);
    }

    /// Correct the filters of `rows` with their matched detections: entry `k`
    /// matches row `rows[k]` to box `det_cols[k]` of `dets`, and `r_scale[k] > 0`
    /// scales its measurement variance. Noise scales with the track's size
    /// before this call. Only filter state changes; see [`Tracks::set_match`].
    ///
    /// Precondition: the rows are unique.
    ///
    /// # Panics
    ///
    /// If the slice lengths differ, there are more matches than tracks, or a
    /// row or detection index is out of range.
    pub fn correct(
        &mut self,
        rows: &[u32],
        dets: BoxesRef<'_>,
        det_cols: &[u32],
        r_scale: &[f32],
        noise: Noise,
    ) {
        let m = rows.len();
        assert!(
            det_cols.len() == m && r_scale.len() == m,
            "rows, det_cols and r_scale must have the same length"
        );
        // Unique rows cannot outnumber the tracks, so the scratch never grows.
        assert!(m <= self.len(), "more matches than tracks");
        debug_assert!(
            (1..m).all(|k| !rows[..k].contains(&rows[k])),
            "rows must be unique"
        );
        let n = dets.len();
        let (x1, y1) = (&dets.x1[..n], &dets.y1[..n]);
        let (x2, y2) = (&dets.x2[..n], &dets.y2[..n]);

        self.z_cx.clear();
        self.z_cy.clear();
        self.z_w.clear();
        self.z_h.clear();
        for &d in det_cols {
            let d = d as usize;
            self.z_cx.push(f32::midpoint(x1[d], x2[d]));
            self.z_cy.push(f32::midpoint(y1[d], y2[d]));
            self.z_w.push(x2[d] - x1[d]);
            self.z_h.push(y2[d] - y1[d]);
        }
        self.size_w.clear();
        self.size_h.clear();
        for &row in rows {
            self.size_w.push(self.w.pos[row as usize]);
            self.size_h.push(self.h.pos[row as usize]);
        }

        let (sw, sh) = (&self.size_w, &self.size_h);
        self.cx.correct(rows, &self.z_cx, sw, r_scale, noise);
        self.cy.correct(rows, &self.z_cy, sh, r_scale, noise);
        self.w.correct(rows, &self.z_w, sw, r_scale, noise);
        self.h.correct(rows, &self.z_h, sh, r_scale, noise);
        for &row in rows {
            let row = row as usize;
            self.w.pos[row] = at_least_min(self.w.pos[row]);
            self.h.pos[row] = at_least_min(self.h.pos[row]);
        }
    }

    /// Oriented counterpart of [`Tracks::correct`]: each matched detection
    /// `(w, h, angle)` is aligned to the track's predicted continuous angle
    /// before updating all five coordinates. The angle measurement uses unit
    /// box size.
    ///
    /// Precondition: the rows are unique, and the storage is oriented.
    ///
    /// # Panics
    ///
    /// If the slice lengths differ, there are more matches than tracks, or a
    /// row or detection index is out of range.
    pub fn correct_oriented(
        &mut self,
        rows: &[u32],
        dets: OrientedBoxesRef<'_>,
        det_cols: &[u32],
        r_scale: &[f32],
        noise: Noise,
    ) {
        let m = rows.len();
        assert!(
            det_cols.len() == m && r_scale.len() == m,
            "rows, det_cols and r_scale must have the same length"
        );
        assert!(m <= self.len(), "more matches than tracks");
        debug_assert!(
            (1..m).all(|k| !rows[..k].contains(&rows[k])),
            "rows must be unique"
        );
        let angle_pos = &self
            .angle
            .as_ref()
            .expect("correct_oriented needs an oriented storage")
            .pos;
        for &d in det_cols {
            assert!(
                (d as usize) < dets.len(),
                "detection index {d} out of range"
            );
        }
        self.z_cx.clear();
        self.z_cy.clear();
        self.z_w.clear();
        self.z_h.clear();
        self.z_angle.clear();
        for (k, &d) in det_cols.iter().enumerate() {
            let d = d as usize;
            let row = rows[k] as usize;
            let target = angle_pos[row];
            let (w, h, aligned) = align_oriented(target, dets.w[d], dets.h[d], dets.angle[d]);
            self.z_cx.push(dets.cx[d]);
            self.z_cy.push(dets.cy[d]);
            self.z_w.push(w);
            self.z_h.push(h);
            self.z_angle.push(aligned);
        }
        self.size_w.clear();
        self.size_h.clear();
        for &row in rows {
            let row = row as usize;
            self.size_w.push(self.w.pos[row]);
            self.size_h.push(self.h.pos[row]);
        }
        let (sw, sh) = (&self.size_w, &self.size_h);
        self.cx.correct(rows, &self.z_cx, sw, r_scale, noise);
        self.cy.correct(rows, &self.z_cy, sh, r_scale, noise);
        self.w.correct(rows, &self.z_w, sw, r_scale, noise);
        self.h.correct(rows, &self.z_h, sh, r_scale, noise);
        if let Some(angle) = &mut self.angle {
            angle.correct_unit(rows, &self.z_angle, r_scale, noise);
        }
        for &row in rows {
            let row = row as usize;
            self.w.pos[row] = at_least_min(self.w.pos[row]);
            self.h.pos[row] = at_least_min(self.h.pos[row]);
        }
    }

    /// Replace `out` with the current oriented box of every track, with
    /// normalized angles.
    ///
    /// # Panics
    ///
    /// If the storage is axis-aligned.
    pub fn last_boxes_oriented(&self, out: &mut OrientedBoxes) {
        let angle = self
            .angle
            .as_ref()
            .expect("last_boxes_oriented needs an oriented storage");
        out.clear();
        for row in 0..self.len() {
            out.push([
                self.cx.pos[row],
                self.cy.pos[row],
                self.w.pos[row],
                self.h.pos[row],
                normalize_angle(angle.pos[row]),
            ]);
        }
    }

    /// Alias of [`Tracks::last_boxes_oriented`].
    pub fn write_boxes_oriented(&self, out: &mut OrientedBoxes) {
        self.last_boxes_oriented(out);
    }

    /// Replace `out` with the box of every track, in row order.
    pub fn write_boxes(&self, out: &mut Boxes) {
        edges(&self.cx.pos, &self.w.pos, &mut out.x1, -0.5);
        edges(&self.cy.pos, &self.h.pos, &mut out.y1, -0.5);
        edges(&self.cx.pos, &self.w.pos, &mut out.x2, 0.5);
        edges(&self.cy.pos, &self.h.pos, &mut out.y2, 0.5);
    }
}

/// [`Tracks::predict`] on the coordinates `cx, cy, w, h`. `size_before` are
/// buffers for the sizes as they were.
fn predict_box(
    [cx, cy, w, h]: [&mut Coord; 4],
    size_before: [&mut Vec<f32>; 2],
    dt: f32,
    noise: Noise,
) {
    cx.predict(dt, noise, &w.pos);
    cy.predict(dt, noise, &h.pos);
    for (c, before) in [w, h].into_iter().zip(size_before) {
        before.clear();
        before.extend_from_slice(&c.pos);
        c.predict(dt, noise, before);
        clamp_size(&mut c.pos, &mut c.vel);
    }
}

fn edges(center: &[f32], size: &[f32], out: &mut Vec<f32>, half: f32) {
    out.clear();
    out.extend(center.iter().zip(size).map(|(&c, &s)| c + half * s));
}

fn at_least_min(size: f32) -> f32 {
    if size < MIN_SIZE { MIN_SIZE } else { size }
}

/// Clamp sizes after a prediction and stop the shrinking of clamped ones.
fn clamp_size(pos: &mut [f32], vel: &mut [f32]) {
    let n = pos.len();
    let vel = &mut vel[..n];
    for i in 0..n {
        let low = pos[i] < MIN_SIZE;
        pos[i] = if low { MIN_SIZE } else { pos[i] };
        vel[i] = if low && vel[i] < 0.0 { 0.0 } else { vel[i] };
    }
}

/// What removal needs from a per-track array, whatever its element type.
trait Column {
    fn remove(&mut self, row: usize);
    /// Move element `keep[i]` to `i` for `i >= first`, then truncate.
    fn gather(&mut self, keep: &[u32], first: usize);
}

impl<T: Copy> Column for Vec<T> {
    fn remove(&mut self, row: usize) {
        Vec::remove(self, row);
    }

    fn gather(&mut self, keep: &[u32], first: usize) {
        // `keep` is increasing, so each source is at or after its target.
        for (new, &old) in keep.iter().enumerate().skip(first) {
            self[new] = self[old as usize];
        }
        self.truncate(keep.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOISE: Noise = Noise {
        q_pos: 0.01,
        q_vel: 0.05,
        r: 0.0025,
        var_pos: 0.01,
        var_vel: 1.0,
    };

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
        }
        fn bbox(&mut self) -> [f32; 4] {
            let (x, y) = (self.range(0.0, 1900.0), self.range(0.0, 1000.0));
            [x, y, x + self.range(5.0, 200.0), y + self.range(5.0, 300.0)]
        }
    }

    /// One track of the obviously correct version: a struct per row.
    #[derive(Clone, Debug, PartialEq)]
    struct Row {
        /// `[pos, vel, p_pp, p_pv, p_vv]` for cx, cy, w, h.
        filter: [[f32; 5]; 4],
        id: i64,
        state: TrackState,
        score: f32,
        class_id: i32,
        det_index: i32,
        hits: u32,
        start_time: f64,
        last_seen: f64,
    }

    fn rows_of(t: &Tracks) -> Vec<Row> {
        let n = t.len();
        for c in [t.cx(), t.cy(), t.w(), t.h()] {
            for v in [&c.pos, &c.vel, &c.p_pp, &c.p_pv, &c.p_vv] {
                assert_eq!(v.len(), n);
            }
        }
        (0..n)
            .map(|i| Row {
                filter: [t.cx(), t.cy(), t.w(), t.h()]
                    .map(|c| [c.pos[i], c.vel[i], c.p_pp[i], c.p_pv[i], c.p_vv[i]]),
                id: t.id()[i],
                state: t.state()[i],
                score: t.score()[i],
                class_id: t.class_id()[i],
                det_index: t.det_index()[i],
                hits: t.hits()[i],
                start_time: t.start_time()[i],
                last_seen: t.last_seen()[i],
            })
            .collect()
    }

    fn one(c: [f32; 5]) -> Coord {
        Coord {
            pos: vec![c[0]],
            vel: vec![c[1]],
            p_pp: vec![c[2]],
            p_pv: vec![c[3]],
            p_vv: vec![c[4]],
        }
    }

    fn unpack(c: &Coord) -> [f32; 5] {
        [c.pos[0], c.vel[0], c.p_pp[0], c.p_pv[0], c.p_vv[0]]
    }

    fn predict_row(row: &mut Row, dt: f32) {
        let size = [row.filter[2][0], row.filter[3][0]];
        for k in 0..4 {
            let mut c = one(row.filter[k]);
            c.predict(dt, NOISE, &[size[k % 2]]);
            row.filter[k] = unpack(&c);
            if k >= 2 && row.filter[k][0] < MIN_SIZE {
                row.filter[k][0] = MIN_SIZE;
                row.filter[k][1] = row.filter[k][1].max(0.0);
            }
        }
    }

    fn correct_row(row: &mut Row, [x1, y1, x2, y2]: [f32; 4], scale: f32) {
        let size = [row.filter[2][0], row.filter[3][0]];
        let z = [
            f32::midpoint(x1, x2),
            f32::midpoint(y1, y2),
            x2 - x1,
            y2 - y1,
        ];
        for k in 0..4 {
            let mut c = one(row.filter[k]);
            c.correct(&[0], &[z[k]], &[size[k % 2]], &[scale], NOISE);
            row.filter[k] = unpack(&c);
            if k >= 2 {
                row.filter[k][0] = row.filter[k][0].max(MIN_SIZE);
            }
        }
    }

    fn add(t: &mut Tracks, b: [f32; 4]) -> Result<usize, TracksFull> {
        t.add(b, 0.9, 1, 0, 0.0, NOISE)
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn random_operations_match_a_vector_of_structs() {
        let mut rng = Rng(1);
        for capacity in [1, 2, 3, 4, 5, 8, 9, 17, 64] {
            let mut t = Tracks::new(capacity);
            let mut model: Vec<Row> = Vec::new();
            let mut next_id = 1;
            let buffers = (t.cx.pos.capacity(), t.id.capacity(), t.z_w.capacity());
            for step in 0..3000 {
                let time = f64::from(step);
                match rng.below(10) {
                    0..=2 => {
                        let [x1, y1, x2, y2] = rng.bbox();
                        let score = rng.range(0.0, 1.0);
                        let class = rng.below(5) as i32;
                        let got = t.add([x1, y1, x2, y2], score, class, 3, time, NOISE);
                        if model.len() == capacity {
                            assert_eq!(got, Err(TracksFull { capacity }));
                        } else {
                            assert_eq!(got, Ok(model.len()));
                            let (w, h) = (x2 - x1, y2 - y1);
                            let start = |pos, s: f32| {
                                let s2 = s * s;
                                [pos, 0.0, NOISE.var_pos * s2, 0.0, NOISE.var_vel * s2]
                            };
                            model.push(Row {
                                filter: [
                                    start(f32::midpoint(x1, x2), w),
                                    start(f32::midpoint(y1, y2), h),
                                    start(w, w),
                                    start(h, h),
                                ],
                                id: next_id,
                                state: TrackState::Tentative,
                                score,
                                class_id: class,
                                det_index: 3,
                                hits: 1,
                                start_time: time,
                                last_seen: time,
                            });
                            next_id += 1;
                        }
                    }
                    3 => {
                        let dt = rng.range(0.0, 0.5);
                        t.predict(dt, NOISE);
                        for row in &mut model {
                            predict_row(row, dt);
                        }
                    }
                    4 => {
                        let mut dets = Boxes::default();
                        let raw: Vec<[f32; 4]> = (0..model.len() + 2).map(|_| rng.bbox()).collect();
                        for &b in &raw {
                            dets.push(b);
                        }
                        let rows: Vec<u32> = (0..model.len() as u32)
                            .rev()
                            .filter(|_| rng.below(3) != 0)
                            .collect();
                        let cols: Vec<u32> =
                            rows.iter().map(|&r| r + rng.below(3) as u32).collect();
                        let scale: Vec<f32> = rows.iter().map(|_| rng.range(0.5, 2.0)).collect();
                        t.correct(&rows, dets.as_ref(), &cols, &scale, NOISE);
                        for (k, &row) in rows.iter().enumerate() {
                            correct_row(&mut model[row as usize], raw[cols[k] as usize], scale[k]);
                        }
                    }
                    5 if !model.is_empty() => {
                        let row = rng.below(model.len());
                        t.set_match(row, 0.5, 7, 2, time);
                        model[row].score = 0.5;
                        model[row].class_id = 7;
                        model[row].det_index = 2;
                        model[row].hits += 1;
                        model[row].last_seen = time;
                    }
                    6 if !model.is_empty() => {
                        let row = rng.below(model.len());
                        let state = [TrackState::Confirmed, TrackState::Lost][rng.below(2)];
                        t.state_mut()[row] = state;
                        model[row].state = state;
                        t.det_index_mut()[row] = -1;
                        model[row].det_index = -1;
                    }
                    7 if !model.is_empty() => {
                        let row = rng.below(model.len());
                        t.remove(row);
                        model.remove(row);
                    }
                    8 => {
                        let modulus = 1 + rng.below(6) as i64;
                        let before = rows_of(&t);
                        let mut seen = Vec::new();
                        t.retain(|s, i| {
                            assert_eq!(rows_of(s), before);
                            seen.push(i);
                            s.id()[i] % modulus != 0
                        });
                        assert_eq!(seen, (0..model.len()).collect::<Vec<_>>());
                        model.retain(|r| r.id % modulus != 0);
                    }
                    9 if rng.below(20) == 0 => {
                        t.clear();
                        model.clear();
                    }
                    _ => {}
                }
                assert_eq!(rows_of(&t), model, "capacity {capacity}, step {step}");
                let expected = model
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.state == TrackState::Lost)
                    .min_by(|a, b| {
                        a.1.last_seen
                            .total_cmp(&b.1.last_seen)
                            .then(a.1.id.cmp(&b.1.id))
                    })
                    .map(|(i, _)| i);
                assert_eq!(t.longest_unseen_lost(), expected);
                let mut boxes = Boxes::default();
                t.write_boxes(&mut boxes);
                assert_eq!(boxes.x1.len(), model.len());
                for (i, r) in model.iter().enumerate() {
                    let [cx, cy, w, h] = r.filter.map(|c| c[0]);
                    assert_eq!(boxes.x1[i], cx - w / 2.0);
                    assert_eq!(boxes.y1[i], cy - h / 2.0);
                    assert_eq!(boxes.x2[i], cx + w / 2.0);
                    assert_eq!(boxes.y2[i], cy + h / 2.0);
                }
            }
            assert_eq!(
                buffers,
                (t.cx.pos.capacity(), t.id.capacity(), t.z_w.capacity())
            );
        }
    }

    #[test]
    fn ties_in_last_seen_go_to_the_oldest_id() {
        let mut t = Tracks::new(4);
        for _ in 0..4 {
            add(&mut t, [0.0, 0.0, 10.0, 10.0]).unwrap();
        }
        assert_eq!(t.longest_unseen_lost(), None);
        t.state_mut()[1..].fill(TrackState::Lost);
        assert_eq!(t.longest_unseen_lost(), Some(1));
    }

    #[test]
    fn shrinking_sizes_stop_at_the_minimum() {
        let mut t = Tracks::new(1);
        add(&mut t, [100.0, 100.0, 200.0, 200.0]).unwrap();
        t.w.vel[0] = -1000.0;
        t.h.vel[0] = -1000.0;
        t.predict(1.0, NOISE);
        assert_eq!((t.w.pos[0], t.h.pos[0]), (MIN_SIZE, MIN_SIZE));
        assert_eq!((t.w.vel[0], t.h.vel[0]), (0.0, 0.0));
        let mut b = Boxes::default();
        t.write_boxes(&mut b);
        assert!(b.x2[0] > b.x1[0] && b.y2[0] > b.y1[0]);

        // A tiny measurement cannot push the size below the minimum either.
        let mut dets = Boxes::default();
        dets.push([150.0, 150.0, 150.001, 150.001]);
        for _ in 0..50 {
            t.correct(&[0], dets.as_ref(), &[0], &[1e-6], NOISE);
        }
        assert_eq!((t.w.pos[0], t.h.pos[0]), (MIN_SIZE, MIN_SIZE));

        // A growing size at the minimum keeps its velocity.
        t.w.pos[0] = 0.0;
        t.w.vel[0] = 0.001;
        t.predict(1.0, NOISE);
        assert_eq!(t.w.vel[0], 0.001);
    }

    #[test]
    fn empty_storage_is_fine() {
        let mut t = Tracks::new(3);
        t.predict(1.0, NOISE);
        t.correct(&[], Boxes::default().as_ref(), &[], &[], NOISE);
        t.retain(|_, _| false);
        t.clear();
        let mut b = Boxes::default();
        b.push([0.0, 0.0, 1.0, 1.0]);
        t.write_boxes(&mut b);
        assert!(b.x1.is_empty() && b.y2.is_empty());
        assert!(t.is_empty() && t.longest_unseen_lost().is_none());
    }

    #[test]
    fn ids_continue_after_clear() {
        let mut t = Tracks::new(2);
        add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
        t.clear();
        add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
        assert_eq!(t.id(), [2]);
        add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
        let err = add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap_err();
        assert_eq!(err.to_string(), "track storage is full (2 tracks)");
    }

    #[test]
    fn removing_a_row_moves_no_vector() {
        let mut t = Tracks::new(4);
        t.set_appearance_width(2);
        for v in [[1.0_f32, 0.0], [0.0, 1.0], [0.6, 0.8]] {
            let row = add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
            t.set_vector(row, &v);
        }
        let slots = t.slot.clone();
        let held = t.memory.held();
        t.remove(0);
        // The rows after it keep their slots, and the numbers stay where they were.
        assert_eq!(t.slot, slots[1..].to_vec());
        assert_eq!(t.memory.held(), held);
        assert_eq!(t.appearance().row(0), Some(&[0.0, 1.0][..]));
        assert_eq!(t.appearance().row(1), Some(&[0.6, 0.8][..]));
        assert_eq!(t.appearance().row(2), None);
    }

    #[test]
    fn only_tracks_with_a_vector_take_memory_and_freed_slots_come_back() {
        let mut t = Tracks::new(100);
        t.set_appearance_width(512);
        for _ in 0..100 {
            add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
        }
        assert_eq!(t.memory.held(), 0);
        t.set_vector(0, &[1.0; 512]);
        assert_eq!(t.memory.held(), 512);
        t.remove(0);
        let row = add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
        t.set_vector(row, &[2.0; 512]);
        // The freed slot is reused, so the memory did not grow.
        assert_eq!(t.memory.held(), 512);
        assert_eq!(t.appearance().row(row), Some(&[2.0; 512][..]));
    }

    #[test]
    fn churn_keeps_the_memory_at_the_most_tracks_used() {
        let mut t = Tracks::new(8);
        t.set_appearance_width(4);
        for step in 0..1000 {
            if t.len() == t.capacity() {
                t.remove(0);
            }
            let row = add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
            t.set_vector(row, &[step as f32, 1.0, 0.0, 0.0]);
            assert!(t.memory.held() <= 8 * 4);
        }
        assert_eq!(t.memory.held(), 8 * 4);
    }

    #[test]
    fn retain_gives_back_the_slots_of_the_tracks_it_removes() {
        let mut t = Tracks::new(8);
        t.set_appearance_width(4);
        for step in 0..100 {
            let row = add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
            t.set_vector(row, &[step as f32, 1.0, 0.0, 0.0]);
            t.retain(|_, _| false);
            // The one slot is freed by `retain` and taken again by the next track.
            assert_eq!(t.memory.held(), 4);
        }
    }

    #[test]
    #[should_panic(expected = "capacity")]
    fn zero_capacity_panics() {
        let _ = Tracks::new(0);
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn mismatched_correct_panics() {
        let mut t = Tracks::new(1);
        add(&mut t, [0.0, 0.0, 1.0, 1.0]).unwrap();
        t.correct(&[0], Boxes::default().as_ref(), &[], &[1.0], NOISE);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn removing_a_missing_row_panics() {
        Tracks::new(1).remove(0);
    }
}
