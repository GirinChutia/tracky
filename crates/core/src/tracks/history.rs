//! What a track keeps of its past, and the motion that needs it.
//!
//! Nothing here costs anything for a storage made by [`Tracks::new`].

use std::f64::consts::FRAC_PI_2;

use super::camera::{Affine, move_box};
use super::{Column, MIN_SIZE, Tracks, at_least_min, clamp_size, fit_capacity, predict_box};
use crate::boxes::{Boxes, BoxesRef, OrientedBoxes, OrientedBoxesRef};
use crate::filter::{Coord, Noise};
use crate::oriented::normalize_angle;
use crate::state::{Reader, StateError, Writer};

/// A replay steps through at most this many missed frames.
const MOST_REPLAYED: u32 = 1000;

/// A matched detection: its box exactly as given, and the time of its frame.
///
/// For an oriented track, `bbox` holds the unrotated centre-and-size edges
/// `[cx - w/2, cy - h/2, cx + w/2, cy + h/2]` and the angle is stored beside it in
/// the history ring.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Observation {
    /// `[x1, y1, x2, y2]` in pixels.
    pub bbox: [f32; 4],
    /// In seconds.
    pub time: f64,
}

/// Detection boxes accepted by [`Tracks::rewind`].
pub trait RewindBoxes {
    /// Box `j` as `[cx, cy, w, h, angle]`, with angle 0 for axis-aligned boxes.
    fn box5(&self, j: usize) -> [f32; 5];
}

impl RewindBoxes for BoxesRef<'_> {
    fn box5(&self, j: usize) -> [f32; 5] {
        let (x1, y1, x2, y2) = (self.x1[j], self.y1[j], self.x2[j], self.y2[j]);
        [
            f32::midpoint(x1, x2),
            f32::midpoint(y1, y2),
            x2 - x1,
            y2 - y1,
            0.0,
        ]
    }
}

impl RewindBoxes for OrientedBoxesRef<'_> {
    fn box5(&self, j: usize) -> [f32; 5] {
        [self.cx[j], self.cy[j], self.w[j], self.h[j], self.angle[j]]
    }
}

impl<T: RewindBoxes + ?Sized> RewindBoxes for &T {
    fn box5(&self, j: usize) -> [f32; 5] {
        (**self).box5(j)
    }
}

fn oriented_edges([cx, cy, w, h, _angle]: [f32; 5]) -> [f32; 4] {
    [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
}

fn align64(target: f64, w: f64, h: f64, angle: f64) -> (f64, f64, f64) {
    let k = ((target - angle) / FRAC_PI_2 + 0.5).floor() as i64;
    let aligned = angle + k as f64 * FRAC_PI_2;
    if k.rem_euclid(2) != 0 {
        (h, w, aligned)
    } else {
        (w, h, aligned)
    }
}

/// The latest `depth` observations of every track, a ring per row. A depth of 0
/// stores nothing.
#[derive(Debug, Default)]
pub(super) struct History {
    pub(super) depth: usize,
    oriented: bool,
    /// `depth` slots per track.
    slots: Vec<Observation>,
    /// Angle of each slot when oriented, parallel to `slots`.
    angles: Vec<f32>,
    /// Observations of each track so far. Says where its ring begins.
    count: Vec<u32>,
}

impl History {
    pub(super) fn new(depth: usize, capacity: usize, oriented: bool) -> Self {
        Self {
            depth,
            oriented,
            slots: Vec::with_capacity(capacity * depth),
            angles: if oriented {
                Vec::with_capacity(capacity * depth)
            } else {
                Vec::new()
            },
            count: Vec::with_capacity(if depth > 0 { capacity } else { 0 }),
        }
    }

    fn push(&mut self, row: usize, observation: Observation, angle: Option<f32>) {
        let slot = self.count[row] as usize % self.depth;
        let index = row * self.depth + slot;
        self.slots[index] = observation;
        if self.oriented {
            self.angles[index] = angle.unwrap_or(0.0);
        }
        self.count[row] = self.count[row].saturating_add(1);
    }

    /// Observation `k` of `row`, counting back from the latest.
    fn get(&self, row: usize, k: usize) -> Observation {
        let count = self.count[row] as usize;
        assert!(k < count.min(self.depth), "observation {k} is not stored");
        self.slots[row * self.depth + (count - 1 - k) % self.depth]
    }

    fn get_angle(&self, row: usize, k: usize) -> f32 {
        assert!(self.oriented, "observation has no angle");
        let count = self.count[row] as usize;
        assert!(k < count.min(self.depth), "observation {k} is not stored");
        self.angles[row * self.depth + (count - 1 - k) % self.depth]
    }

    /// Change the ring depth and capacity after a live reconfigure. When growing, every
    /// stored observation is kept, which the caller has checked is possible.
    pub(super) fn reconfigure(&mut self, depth: usize, capacity: usize) {
        if depth == self.depth {
            if depth > 0 {
                fit_capacity(&mut self.slots, capacity * depth);
                if self.oriented {
                    fit_capacity(&mut self.angles, capacity * depth);
                }
                fit_capacity(&mut self.count, capacity);
            }
            return;
        }
        let rows = self.count.len();
        let mut slots = Vec::with_capacity(capacity * depth);
        let mut angles = if self.oriented {
            Vec::with_capacity(capacity * depth)
        } else {
            Vec::new()
        };
        let mut count = Vec::with_capacity(if depth > 0 { capacity } else { 0 });
        if depth > 0 {
            slots.resize(rows * depth, Observation::default());
            if self.oriented {
                angles.resize(rows * depth, 0.0);
            }
            for row in 0..rows {
                let total = self.count[row] as usize;
                let stored = total.min(self.depth).min(depth);
                for k in 0..stored {
                    let observation = self.get(row, k);
                    let slot = (total - 1 - k) % depth;
                    slots[row * depth + slot] = observation;
                    if self.oriented {
                        angles[row * depth + slot] = self.get_angle(row, k);
                    }
                }
                count.push(self.count[row]);
            }
        }
        self.depth = depth;
        self.slots = slots;
        self.angles = angles;
        self.count = count;
    }

    pub(super) fn move_by(&mut self, m: &Affine) {
        for observation in &mut self.slots {
            observation.bbox = move_box(observation.bbox, m);
        }
        if self.oriented {
            let rot = (m.b - m.c).atan2(m.a + m.d) as f32;
            for angle in &mut self.angles {
                *angle = normalize_angle(*angle + rot);
            }
        }
    }

    /// Write the depth, counts and observation slots.
    pub(super) fn encode_state(&self, writer: &mut Writer) {
        writer.u32(self.depth as u32);
        if self.depth == 0 {
            return;
        }
        for &count in &self.count {
            writer.u32(count);
        }
        for observation in &self.slots {
            for &value in &observation.bbox {
                writer.f32(value);
            }
            writer.f64(observation.time);
        }
    }

    pub(super) fn encode_angles(&self, writer: &mut Writer) {
        if self.oriented {
            for &angle in &self.angles {
                writer.f32(angle);
            }
        }
    }

    pub(super) fn decode_angles(&mut self, reader: &mut Reader<'_>) -> Result<(), StateError> {
        let count = self.slots.len();
        reader.expect(
            count
                .checked_mul(4)
                .ok_or_else(|| StateError::new("invalid state: history angles are too large"))?,
            "history angles",
        )?;
        self.angles.clear();
        self.angles.reserve(count);
        for _ in 0..count {
            self.angles.push(reader.finite_f32()?);
        }
        self.oriented = true;
        Ok(())
    }

    /// Read and check a history for `rows` tracks.
    pub(super) fn decode_state(
        reader: &mut Reader<'_>,
        rows: usize,
        capacity: usize,
        expected_depth: usize,
    ) -> Result<Self, StateError> {
        let depth = reader.u32()? as usize;
        if depth != expected_depth {
            return Err(StateError::new(format!(
                "invalid state: history depth {depth} does not match {expected_depth}"
            )));
        }
        if depth == 0 {
            return Ok(Self::default());
        }
        let count_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| StateError::new("invalid state: history count is too large"))?;
        reader.expect(count_bytes, "history counts")?;
        let mut count = Vec::with_capacity(capacity);
        for _ in 0..rows {
            let value = reader.u32()?;
            if value == 0 {
                return Err(StateError::new(
                    "invalid state: a track history has no observations",
                ));
            }
            count.push(value);
        }
        let slots_count = rows
            .checked_mul(depth)
            .ok_or_else(|| StateError::new("invalid state: history is too large"))?;
        let slots_bytes = slots_count
            .checked_mul(20)
            .ok_or_else(|| StateError::new("invalid state: history is too large"))?;
        reader.expect(slots_bytes, "history slots")?;
        let capacity_slots = capacity
            .checked_mul(depth)
            .ok_or_else(|| StateError::new("invalid state: history is too large"))?;
        let mut slots = Vec::with_capacity(capacity_slots);
        for _ in 0..slots_count {
            let bbox = [
                reader.finite_f32()?,
                reader.finite_f32()?,
                reader.finite_f32()?,
                reader.finite_f32()?,
            ];
            let time = reader.finite_f64()?;
            slots.push(Observation { bbox, time });
        }
        Ok(Self {
            depth,
            oriented: false,
            slots,
            angles: Vec::new(),
            count,
        })
    }
}

impl Column for History {
    fn remove(&mut self, row: usize) {
        self.slots.drain(row * self.depth..(row + 1) * self.depth);
        if self.oriented {
            self.angles.drain(row * self.depth..(row + 1) * self.depth);
        }
        self.count.remove(row);
    }

    fn gather(&mut self, keep: &[u32], first: usize) {
        for (new, &old) in keep.iter().enumerate().skip(first) {
            let from = old as usize * self.depth;
            self.slots
                .copy_within(from..from + self.depth, new * self.depth);
            if self.oriented {
                self.angles
                    .copy_within(from..from + self.depth, new * self.depth);
            }
        }
        self.slots.truncate(keep.len() * self.depth);
        if self.oriented {
            self.angles.truncate(keep.len() * self.depth);
        }
        self.count.gather(keep, first);
    }
}

/// Filter state of one track: `[pos, vel, p_pp, p_pv, p_vv]` of `cx, cy, w, h`.
type State = [[f32; 5]; 4];

/// What is needed to run a filter again over the frames a track was missing.
#[derive(Debug)]
pub(super) struct Replay {
    /// State of each track right after its latest correction.
    pub(super) snapshot: Vec<State>,
    /// Angle state of each track when oriented.
    pub(super) angle_snapshot: Vec<[f32; 5]>,
    /// Tracked frames without a match since then.
    pub(super) missed: Vec<u32>,
    pub(super) oriented: bool,
    /// A filter of one row, which the replay runs on.
    filter: [Coord; 4],
    filter_angle: Option<Coord>,
    size: [Vec<f32>; 2],
}

impl Replay {
    pub(super) fn new(capacity: usize, oriented: bool) -> Self {
        let one = || {
            let mut c = Coord::default();
            for v in [
                &mut c.pos,
                &mut c.vel,
                &mut c.p_pp,
                &mut c.p_pv,
                &mut c.p_vv,
            ] {
                v.push(0.0);
            }
            c
        };
        Self {
            snapshot: Vec::with_capacity(capacity),
            angle_snapshot: if oriented {
                Vec::with_capacity(capacity)
            } else {
                Vec::new()
            },
            missed: Vec::with_capacity(capacity),
            oriented,
            filter: [one(), one(), one(), one()],
            filter_angle: oriented.then(one),
            size: [Vec::with_capacity(1), Vec::with_capacity(1)],
        }
    }

    /// Make room for `capacity` tracks after a live reconfigure.
    pub(super) fn fit_capacity(&mut self, capacity: usize) {
        fit_capacity(&mut self.snapshot, capacity);
        if self.oriented {
            fit_capacity(&mut self.angle_snapshot, capacity);
        }
        fit_capacity(&mut self.missed, capacity);
    }

    /// Write the snapshot of every track and its missed-frame counts.
    pub(super) fn encode_state(&self, writer: &mut Writer) {
        for state in &self.snapshot {
            for coord in state {
                for &value in coord {
                    writer.f32(value);
                }
            }
        }
        for &missed in &self.missed {
            writer.u32(missed);
        }
    }

    pub(super) fn encode_angles(&self, writer: &mut Writer) {
        if self.oriented {
            for state in &self.angle_snapshot {
                for &value in state {
                    writer.f32(value);
                }
            }
        }
    }

    pub(super) fn decode_angles(
        &mut self,
        reader: &mut Reader<'_>,
        rows: usize,
    ) -> Result<(), StateError> {
        let bytes = rows
            .checked_mul(20)
            .ok_or_else(|| StateError::new("invalid state: replay angles are too large"))?;
        reader.expect(bytes, "replay angles")?;
        self.oriented = true;
        self.angle_snapshot.clear();
        self.angle_snapshot.reserve(rows);
        for _ in 0..rows {
            let state = [
                reader.finite_f32()?,
                reader.finite_f32()?,
                reader.finite_f32()?,
                reader.finite_f32()?,
                reader.finite_f32()?,
            ];
            self.angle_snapshot.push(state);
        }
        if self.filter_angle.is_none() {
            let mut c = Coord::default();
            for v in [
                &mut c.pos,
                &mut c.vel,
                &mut c.p_pp,
                &mut c.p_pv,
                &mut c.p_vv,
            ] {
                v.push(0.0);
            }
            self.filter_angle = Some(c);
        }
        Ok(())
    }

    /// Read and check a replay for `rows` tracks.
    pub(super) fn decode_state(
        reader: &mut Reader<'_>,
        rows: usize,
        capacity: usize,
    ) -> Result<Self, StateError> {
        let snapshot_bytes = rows
            .checked_mul(20 * 4)
            .ok_or_else(|| StateError::new("invalid state: replay snapshot is too large"))?;
        reader.expect(snapshot_bytes, "replay snapshots")?;
        let mut replay = Self::new(capacity, false);
        replay.snapshot.clear();
        for _ in 0..rows {
            let mut state = [[0.0_f32; 5]; 4];
            for coord in &mut state {
                for value in coord {
                    *value = reader.finite_f32()?;
                }
            }
            replay.snapshot.push(state);
        }
        let missed_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| StateError::new("invalid state: replay hits are too large"))?;
        reader.expect(missed_bytes, "replay missed counts")?;
        replay.missed.clear();
        for _ in 0..rows {
            replay.missed.push(reader.u32()?);
        }
        Ok(replay)
    }

    /// Run the filter from `state` through `steps` predictions of `dt`, each but
    /// the last followed by a correction on the straight line from `from` to
    /// `to`, both `cx, cy, w, h`. The last correction is the caller's.
    fn run(
        &mut self,
        state: State,
        from: [f32; 4],
        to: [f32; 4],
        steps: u32,
        dt: f32,
        noise: Noise,
    ) -> State {
        for (c, [pos, vel, p_pp, p_pv, p_vv]) in self.filter.iter_mut().zip(state) {
            (c.pos[0], c.vel[0]) = (pos, vel);
            (c.p_pp[0], c.p_pv[0], c.p_vv[0]) = (p_pp, p_pv, p_vv);
        }
        let [size_w, size_h] = &mut self.size;
        for i in 1..=steps {
            let [cx, cy, w, h] = &mut self.filter;
            predict_box([cx, cy, w, h], [size_w, size_h], dt, noise);
            if i == steps {
                break;
            }
            let fraction = f64::from(i) / f64::from(steps);
            let z: [f32; 4] = std::array::from_fn(|k| {
                (f64::from(from[k]) + f64::from(to[k] - from[k]) * fraction) as f32
            });
            let (width, height) = (w.pos[0], h.pos[0]);
            cx.correct(&[0], &[z[0]], &[width], &[1.0], noise);
            cy.correct(&[0], &[z[1]], &[height], &[1.0], noise);
            w.correct(&[0], &[z[2]], &[width], &[1.0], noise);
            h.correct(&[0], &[z[3]], &[height], &[1.0], noise);
            w.pos[0] = at_least_min(w.pos[0]);
            h.pos[0] = at_least_min(h.pos[0]);
        }
        std::array::from_fn(|k| state_of(&self.filter[k], 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_oriented(
        &mut self,
        state: [[f32; 5]; 5],
        from: [f32; 5],
        to: [f32; 5],
        steps: u32,
        dt: f32,
        noise: Noise,
    ) -> [[f32; 5]; 5] {
        for (c, [pos, vel, p_pp, p_pv, p_vv]) in self.filter.iter_mut().zip(&state[..4]) {
            (c.pos[0], c.vel[0]) = (*pos, *vel);
            (c.p_pp[0], c.p_pv[0], c.p_vv[0]) = (*p_pp, *p_pv, *p_vv);
        }
        let angle_filter = self
            .filter_angle
            .as_mut()
            .expect("oriented replay needs an angle filter");
        let [pos, vel, p_pp, p_pv, p_vv] = state[4];
        (angle_filter.pos[0], angle_filter.vel[0]) = (pos, vel);
        (
            angle_filter.p_pp[0],
            angle_filter.p_pv[0],
            angle_filter.p_vv[0],
        ) = (p_pp, p_pv, p_vv);
        let [size_w, size_h] = &mut self.size;
        for i in 1..=steps {
            let [cx, cy, w, h] = &mut self.filter;
            predict_box([cx, cy, w, h], [size_w, size_h], dt, noise);
            if let Some(angle) = &mut self.filter_angle {
                angle.predict_unit(dt, noise);
            }
            if i == steps {
                break;
            }
            let fraction = f64::from(i) / f64::from(steps);
            let z: [f32; 5] = std::array::from_fn(|k| {
                (f64::from(from[k]) + f64::from(to[k] - from[k]) * fraction) as f32
            });
            let (width, height) = (w.pos[0], h.pos[0]);
            cx.correct(&[0], &[z[0]], &[width], &[1.0], noise);
            cy.correct(&[0], &[z[1]], &[height], &[1.0], noise);
            w.correct(&[0], &[z[2]], &[width], &[1.0], noise);
            h.correct(&[0], &[z[3]], &[height], &[1.0], noise);
            if let Some(angle) = &mut self.filter_angle {
                angle.correct_unit(&[0], &[z[4]], &[1.0], noise);
            }
            w.pos[0] = at_least_min(w.pos[0]);
            h.pos[0] = at_least_min(h.pos[0]);
        }
        let angle = state_of(
            self.filter_angle
                .as_ref()
                .expect("oriented replay needs an angle filter"),
            0,
        );
        std::array::from_fn(|k| {
            if k < 4 {
                state_of(&self.filter[k], 0)
            } else {
                angle
            }
        })
    }
}

fn state_of(c: &Coord, row: usize) -> [f32; 5] {
    [
        c.pos[row],
        c.vel[row],
        c.p_pp[row],
        c.p_pv[row],
        c.p_vv[row],
    ]
}

/// `cx, cy, w, h` of a box in `f64`. A centre in `f32` rounds by up to 3e-5 px near 1000
/// px, and a velocity over a gap of tens of microseconds turns that into px/s, so a
/// velocity is taken from these.
fn measured64([x1, y1, x2, y2]: [f32; 4]) -> [f64; 4] {
    let (x1, y1, x2, y2) = (f64::from(x1), f64::from(y1), f64::from(x2), f64::from(y2));
    [
        f64::midpoint(x1, x2),
        f64::midpoint(y1, y2),
        x2 - x1,
        y2 - y1,
    ]
}

/// `cx, cy, w, h` of a box, as the filter measures it.
fn measured([x1, y1, x2, y2]: [f32; 4]) -> [f32; 4] {
    [
        f32::midpoint(x1, x2),
        f32::midpoint(y1, y2),
        x2 - x1,
        y2 - y1,
    ]
}

impl Tracks {
    /// Empty storage like [`Tracks::new`] that keeps the latest `depth`
    /// observations of each track, and with `replay` what
    /// [`Tracks::rewind`] needs.
    ///
    /// # Panics
    ///
    /// As [`Tracks::new`], and if `replay` is asked for with a `depth` of 0.
    #[must_use]
    pub fn with_history(capacity: usize, depth: usize, replay: bool) -> Self {
        Self::with_history_oriented(capacity, depth, replay, false)
    }

    /// Empty storage like [`Tracks::new`] that keeps the latest `depth`
    /// observations of each track, and with `replay` what
    /// [`Tracks::rewind`] needs. When `oriented` is true, tracks carry an angle
    /// filter and their observations carry an angle too.
    ///
    /// # Panics
    ///
    /// As [`Tracks::new`], and if `replay` is asked for with a `depth` of 0.
    #[must_use]
    pub fn with_history_oriented(
        capacity: usize,
        depth: usize,
        replay: bool,
        oriented: bool,
    ) -> Self {
        assert!(!replay || depth > 0, "a replay needs the last observation");
        let mut tracks = Self::new(capacity);
        tracks.history = History::new(depth, capacity, oriented);
        tracks.replay = replay.then(|| Replay::new(capacity, oriented));
        if oriented {
            tracks.angle = Some(Coord::with_capacity(capacity));
            tracks.z_angle = Vec::with_capacity(capacity);
        }
        tracks
    }

    /// The first entries of a row that [`Tracks::add`] has just made.
    pub(super) fn start_history(&mut self, row: usize, bbox: [f32; 4], time: f64) {
        if self.history.depth > 0 {
            let empty = Observation::default();
            self.history
                .slots
                .resize((row + 1) * self.history.depth, empty);
            self.history.count.push(0);
            self.history.push(row, Observation { bbox, time }, None);
        }
        if let Some(replay) = &mut self.replay {
            let state = [&self.cx, &self.cy, &self.w, &self.h].map(|c| state_of(c, row));
            replay.snapshot.push(state);
            replay.missed.push(0);
        }
    }

    /// The first entries of a row that [`Tracks::add_oriented`] has just made.
    pub(super) fn start_history_oriented(
        &mut self,
        row: usize,
        [cx, cy, w, h, angle]: [f32; 5],
        time: f64,
    ) {
        let angle = normalize_angle(angle);
        if self.history.depth > 0 {
            let empty = Observation::default();
            let len = (row + 1) * self.history.depth;
            self.history.slots.resize(len, empty);
            if self.history.oriented {
                self.history.angles.resize(len, 0.0);
            }
            self.history.count.push(0);
            self.history.push(
                row,
                Observation {
                    bbox: oriented_edges([cx, cy, w, h, angle]),
                    time,
                },
                Some(angle),
            );
        }
        if let Some(replay) = &mut self.replay {
            let state = [&self.cx, &self.cy, &self.w, &self.h].map(|c| state_of(c, row));
            replay.snapshot.push(state);
            if replay.oriented {
                let a = self
                    .angle
                    .as_ref()
                    .expect("an oriented replay needs an angle filter");
                replay.angle_snapshot.push(state_of(a, row));
            }
            replay.missed.push(0);
        }
    }

    /// Number of observations of `row` so far, also those no longer stored.
    #[must_use]
    pub fn observations(&self, row: usize) -> u32 {
        self.history.count[row]
    }

    /// Observation `k` of `row`: 0 is the latest, 1 the one before, and so on.
    ///
    /// # Panics
    ///
    /// If `k` is not below both the history depth and [`Tracks::observations`].
    #[must_use]
    pub fn observation(&self, row: usize, k: usize) -> Observation {
        self.history.get(row, k)
    }

    /// Angle of observation `k` of `row`, for an oriented storage.
    ///
    /// # Panics
    ///
    /// If the storage is axis-aligned, or `k` is not stored.
    #[must_use]
    pub fn observation_angle(&self, row: usize, k: usize) -> f32 {
        self.history.get_angle(row, k)
    }

    /// Store box `det_cols[k]` of `dets`, seen at `time`, for row `rows[k]`.
    /// Does nothing without a history.
    pub fn observe(&mut self, rows: &[u32], dets: BoxesRef<'_>, det_cols: &[u32], time: f64) {
        if self.history.depth == 0 {
            return;
        }
        debug_assert!(
            !self.history.oriented,
            "use observe_oriented for an oriented storage"
        );
        for (&row, &col) in rows.iter().zip(det_cols) {
            let j = col as usize;
            let bbox = [dets.x1[j], dets.y1[j], dets.x2[j], dets.y2[j]];
            self.history
                .push(row as usize, Observation { bbox, time }, None);
        }
    }

    /// Store oriented box `det_cols[k]` of `dets`, seen at `time`, for row
    /// `rows[k]`. Does nothing without a history.
    ///
    /// # Panics
    ///
    /// If the history is axis-aligned.
    pub fn observe_oriented(
        &mut self,
        rows: &[u32],
        dets: OrientedBoxesRef<'_>,
        det_cols: &[u32],
        time: f64,
    ) {
        if self.history.depth == 0 {
            return;
        }
        assert!(
            self.history.oriented,
            "observe_oriented needs an oriented storage"
        );
        for (&row, &col) in rows.iter().zip(det_cols) {
            let j = col as usize;
            let box5 = [dets.cx[j], dets.cy[j], dets.w[j], dets.h[j], dets.angle[j]];
            let bbox = oriented_edges(box5);
            self.history.push(
                row as usize,
                Observation { bbox, time },
                Some(normalize_angle(dets.angle[j])),
            );
        }
    }

    /// Replace `out` with the latest observed box of every track, in row order.
    /// Needs a history.
    pub fn write_last_boxes(&self, out: &mut Boxes) {
        out.clear();
        for row in 0..self.len() {
            out.push(self.history.get(row, 0).bbox);
        }
    }

    /// Replace `out` with the latest observed oriented box of every track, in
    /// row order. Needs an oriented history.
    ///
    /// # Panics
    ///
    /// If the history is axis-aligned.
    pub fn write_last_boxes_oriented(&self, out: &mut OrientedBoxes) {
        out.clear();
        assert!(
            self.history.oriented,
            "write_last_boxes_oriented needs an oriented history"
        );
        for row in 0..self.len() {
            let bbox = self.history.get(row, 0).bbox;
            out.push([
                f32::midpoint(bbox[0], bbox[2]),
                f32::midpoint(bbox[1], bbox[3]),
                bbox[2] - bbox[0],
                bbox[3] - bbox[1],
                self.history.get_angle(row, 0),
            ]);
        }
    }

    /// Move every track forward by `dt` seconds at its velocity, without any
    /// filter. A size stops at [`MIN_SIZE`] as in [`Tracks::predict`].
    pub fn advance(&mut self, dt: f32) {
        for c in [&mut self.cx, &mut self.cy, &mut self.w, &mut self.h] {
            for (pos, &vel) in c.pos.iter_mut().zip(&c.vel) {
                *pos += vel * dt;
            }
        }
        if let Some(angle) = &mut self.angle {
            for (pos, &vel) in angle.pos.iter_mut().zip(&angle.vel) {
                *pos += vel * dt;
            }
        }
        clamp_size(&mut self.w.pos, &mut self.w.vel);
        clamp_size(&mut self.h.pos, &mut self.h.vel);
    }

    /// Put each of `rows` on its latest observation, with the average velocity
    /// over its last `steps` observations, or over all it has if they are
    /// fewer. 0 steps gives no velocity. Call after [`Tracks::observe`].
    ///
    /// # Panics
    ///
    /// If the history is not deeper than `steps`.
    pub fn follow(&mut self, rows: &[u32], steps: usize) {
        if self.angle.is_some() {
            self.follow_oriented(rows, steps);
            return;
        }
        assert!(steps < self.history.depth, "the history is too short");
        for &row in rows {
            let row = row as usize;
            let k = steps.min(self.history.count[row] as usize - 1);
            let (new, old) = (self.history.get(row, 0), self.history.get(row, k));
            let (to, from) = (measured64(new.bbox), measured64(old.bbox));
            let time = new.time - old.time;
            let coords = [&mut self.cx, &mut self.cy, &mut self.w, &mut self.h];
            for (i, c) in coords.into_iter().enumerate() {
                let pos = to[i] as f32;
                c.pos[row] = if i < 2 { pos } else { pos.max(MIN_SIZE) };
                c.vel[row] = if k == 0 {
                    0.0
                } else {
                    ((to[i] - from[i]) / time) as f32
                };
            }
        }
    }

    /// Oriented counterpart of [`Tracks::follow`]: aligns both endpoints'
    /// angles to the track's continuous angle and swaps `(w, h)` with each
    /// quarter turn so sizes and angle velocities stay continuous.
    ///
    /// # Panics
    ///
    /// If the history is not deeper than `steps`, or the storage is axis-aligned.
    pub fn follow_oriented(&mut self, rows: &[u32], steps: usize) {
        assert!(steps < self.history.depth, "the history is too short");
        assert!(
            self.history.oriented,
            "follow_oriented needs an oriented storage"
        );
        let angle = self.angle.as_mut().expect("oriented storage has an angle");
        for &row in rows {
            let row = row as usize;
            let k = steps.min(self.history.count[row] as usize - 1);
            let (new, old) = (self.history.get(row, 0), self.history.get(row, k));
            let (to, from) = (measured64(new.bbox), measured64(old.bbox));
            let target = f64::from(angle.pos[row]);
            let new_angle = f64::from(self.history.get_angle(row, 0));
            let old_angle = f64::from(self.history.get_angle(row, k));
            let (nw, nh, na) = align64(target, to[2], to[3], new_angle);
            let (ow, oh, oa) = align64(na, from[2], from[3], old_angle);
            let time = new.time - old.time;
            let to_vals = [to[0], to[1], nw, nh, na];
            let from_vals = [from[0], from[1], ow, oh, oa];
            let coords = [&mut self.cx, &mut self.cy, &mut self.w, &mut self.h];
            for (i, c) in coords.into_iter().enumerate() {
                let pos = to_vals[i] as f32;
                c.pos[row] = if i < 2 { pos } else { pos.max(MIN_SIZE) };
                c.vel[row] = if k == 0 {
                    0.0
                } else {
                    ((to_vals[i] - from_vals[i]) / time) as f32
                };
            }
            angle.pos[row] = na as f32;
            angle.vel[row] = if k == 0 {
                0.0
            } else {
                ((na - oa) / time) as f32
            };
        }
    }

    /// For each of `rows` that missed frames, take its filter back to the last
    /// correction and run it again through those frames on a straight path to
    /// box `det_cols[k]` of `dets`, seen at `time`. This leaves it predicted to
    /// `time`, so [`Tracks::correct`] comes next. If the replay is not finite,
    /// the track keeps its state as it was. Call before [`Tracks::observe`].
    /// Does nothing unless the storage replays.
    pub fn rewind<R: RewindBoxes>(
        &mut self,
        rows: &[u32],
        dets: R,
        det_cols: &[u32],
        time: f64,
        noise: Noise,
    ) {
        if self.angle.is_some() {
            self.rewind_oriented_impl(rows, &dets, det_cols, time, noise);
            return;
        }
        let Some(replay) = &mut self.replay else {
            return;
        };
        for (&row, &col) in rows.iter().zip(det_cols) {
            let (row, j) = (row as usize, col as usize);
            let missed = replay.missed[row].min(MOST_REPLAYED);
            if missed == 0 {
                continue;
            }
            let last = self.history.get(row, 0);
            let steps = missed + 1;
            let dt = (((time - last.time) / f64::from(steps)) as f32).min(f32::MAX);
            let box5 = dets.box5(j);
            let to = [box5[0], box5[1], box5[2], box5[3]];
            let state = replay.run(
                replay.snapshot[row],
                measured(last.bbox),
                to,
                steps,
                dt,
                noise,
            );
            // Huge gaps can overflow. Then the track keeps its ordinary prediction.
            if !state.iter().all(|c| c.iter().all(|v| v.is_finite())) {
                continue;
            }
            let coords = [&mut self.cx, &mut self.cy, &mut self.w, &mut self.h];
            for (c, [pos, vel, p_pp, p_pv, p_vv]) in coords.into_iter().zip(state) {
                (c.pos[row], c.vel[row]) = (pos, vel);
                (c.p_pp[row], c.p_pv[row], c.p_vv[row]) = (p_pp, p_pv, p_vv);
            }
        }
    }

    /// Oriented counterpart of [`Tracks::rewind`]: both endpoints' angles are
    /// aligned to the track's continuous angle and `(w, h)` is swapped with each
    /// quarter turn along the replay path.
    ///
    /// # Panics
    ///
    /// If the replay storage is not oriented.
    pub fn rewind_oriented(
        &mut self,
        rows: &[u32],
        dets: OrientedBoxesRef<'_>,
        det_cols: &[u32],
        time: f64,
        noise: Noise,
    ) {
        self.rewind_oriented_impl(rows, &dets, det_cols, time, noise);
    }

    fn rewind_oriented_impl<R: RewindBoxes>(
        &mut self,
        rows: &[u32],
        dets: &R,
        det_cols: &[u32],
        time: f64,
        noise: Noise,
    ) {
        let Some(replay) = &mut self.replay else {
            return;
        };
        assert!(replay.oriented, "oriented rewind needs an oriented replay");
        for (&row, &col) in rows.iter().zip(det_cols) {
            let (row, j) = (row as usize, col as usize);
            let missed = replay.missed[row].min(MOST_REPLAYED);
            if missed == 0 {
                continue;
            }
            let last = self.history.get(row, 0);
            let steps = missed + 1;
            let dt = (((time - last.time) / f64::from(steps)) as f32).min(f32::MAX);
            let target = f64::from(
                self.angle
                    .as_ref()
                    .expect("oriented storage has an angle")
                    .pos[row],
            );
            let last_measured = measured64(last.bbox);
            let (fw, fh, fa) = align64(
                target,
                last_measured[2],
                last_measured[3],
                f64::from(self.history.get_angle(row, 0)),
            );
            let from = [
                last_measured[0] as f32,
                last_measured[1] as f32,
                fw as f32,
                fh as f32,
                fa as f32,
            ];
            let det = dets.box5(j);
            let (tw, th, ta) = align64(
                target,
                f64::from(det[2]),
                f64::from(det[3]),
                f64::from(det[4]),
            );
            let to = [det[0], det[1], tw as f32, th as f32, ta as f32];
            let mut state5 = [[0.0_f32; 5]; 5];
            state5[..4].copy_from_slice(&replay.snapshot[row]);
            state5[4] = replay.angle_snapshot[row];
            let state = replay.run_oriented(state5, from, to, steps, dt, noise);
            if !state.iter().all(|c| c.iter().all(|v| v.is_finite())) {
                continue;
            }
            let coords = [&mut self.cx, &mut self.cy, &mut self.w, &mut self.h];
            for (c, [pos, vel, p_pp, p_pv, p_vv]) in coords.into_iter().zip(&state[..4]) {
                (c.pos[row], c.vel[row]) = (*pos, *vel);
                (c.p_pp[row], c.p_pv[row], c.p_vv[row]) = (*p_pp, *p_pv, *p_vv);
            }
            let angle = self.angle.as_mut().expect("oriented storage has an angle");
            let [pos, vel, p_pp, p_pv, p_vv] = state[4];
            (angle.pos[row], angle.vel[row]) = (pos, vel);
            (angle.p_pp[row], angle.p_pv[row], angle.p_vv[row]) = (p_pp, p_pv, p_vv);
        }
    }

    /// Close a tracked frame for the replay: note the state of the matched
    /// tracks, and count a miss for the others. Call once per frame, after the
    /// corrections and [`Tracks::set_match`].
    ///
    /// # Panics
    ///
    /// If an oriented replay has no angle filter, which cannot happen through
    /// the constructors.
    pub fn remember(&mut self) {
        let Some(replay) = &mut self.replay else {
            return;
        };
        if replay.oriented {
            let angle = self
                .angle
                .as_ref()
                .expect("an oriented replay needs an angle filter");
            for (row, &det) in self.det_index.iter().enumerate() {
                if det < 0 {
                    replay.missed[row] = replay.missed[row].saturating_add(1);
                } else {
                    replay.missed[row] = 0;
                    replay.snapshot[row] =
                        [&self.cx, &self.cy, &self.w, &self.h].map(|c| state_of(c, row));
                    replay.angle_snapshot[row] = state_of(angle, row);
                }
            }
            return;
        }
        for (row, &det) in self.det_index.iter().enumerate() {
            if det < 0 {
                replay.missed[row] = replay.missed[row].saturating_add(1);
            } else {
                replay.missed[row] = 0;
                replay.snapshot[row] =
                    [&self.cx, &self.cy, &self.w, &self.h].map(|c| state_of(c, row));
            }
        }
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

    /// A box of size 10 by 20 at `(x, 0)`.
    fn at(x: f32) -> [f32; 4] {
        [x, 0.0, x + 10.0, 20.0]
    }

    fn one(b: [f32; 4]) -> Boxes {
        let mut boxes = Boxes::default();
        boxes.push(b);
        boxes
    }

    fn state(t: &Tracks, row: usize) -> State {
        [t.cx(), t.cy(), t.w(), t.h()].map(|c| state_of(c, row))
    }

    #[test]
    fn rows_keep_their_history_when_others_go() {
        let depth = 3;
        let mut t = Tracks::with_history(8, depth, true);
        // Every row's observations, newest first.
        let mut model: Vec<Vec<f32>> = Vec::new();
        let mut x = 0.0;
        for step in 0..400_u32 {
            x += 1.0;
            match step % 7 {
                0 | 3 if model.len() < 8 => {
                    t.add(at(x), 0.9, 0, 0, f64::from(step), NOISE).unwrap();
                    model.push(vec![x]);
                }
                5 if !model.is_empty() => {
                    let row = step as usize % model.len();
                    t.remove(row);
                    model.remove(row);
                }
                6 if step % 14 == 6 => {
                    let gone = t.id().first().copied().unwrap_or(0);
                    t.retain(|s, i| s.id()[i] != gone && i % 3 != 1);
                    let mut i = 0;
                    model.retain(|_| {
                        i += 1;
                        i > 1 && (i - 1) % 3 != 1
                    });
                }
                _ if !model.is_empty() => {
                    let row = step as usize % model.len();
                    t.observe(&[row as u32], one(at(x)).as_ref(), &[0], f64::from(step));
                    model[row].insert(0, x);
                }
                _ => {}
            }
            assert_eq!(t.len(), model.len());
            for (row, seen) in model.iter().enumerate() {
                assert_eq!(t.observations(row) as usize, seen.len());
                for (k, &x) in seen.iter().take(depth).enumerate() {
                    assert_eq!(t.observation(row, k).bbox, at(x), "step {step}");
                }
            }
        }
    }

    #[test]
    fn follow_averages_over_the_steps_it_has() {
        let mut t = Tracks::with_history(1, 3, false);
        t.add(at(0.0), 0.9, 0, 0, 1.0, NOISE).unwrap();
        t.follow(&[0], 2);
        assert_eq!(t.cx().vel, [0.0]);
        for (x, time, velocity) in [
            (2.0, 2.0, 2.0),
            (8.0, 4.0, 8.0 / 3.0),
            // Observation 0 has left the window of two steps.
            (8.0, 5.0, 2.0),
        ] {
            t.observe(&[0], one(at(x)).as_ref(), &[0], time);
            t.follow(&[0], 2);
            assert_eq!((t.cx().pos[0], t.cx().vel[0]), (x + 5.0, velocity));
        }
        t.advance(0.5);
        assert_eq!((t.cx().pos[0], t.w().pos[0]), (14.0, 10.0));
        t.w.vel[0] = -100.0;
        t.advance(1.0);
        assert_eq!((t.w().pos[0], t.w().vel[0]), (MIN_SIZE, 0.0));
    }

    /// The velocity over a gap of 15 microseconds comes from exact centres. Centres
    /// rounded to `f32` near 500 px are off by up to 3e-5 px, which this gap turns into
    /// several px/s.
    #[test]
    fn velocity_over_a_short_gap_comes_from_exact_centres() {
        let (old, new) = (
            [521.2304, 289.032, 605.4408, 400.7007],
            [522.963, 289.3935, 607.1734, 401.0621],
        );
        let (old_time, new_time) = (8.1, 8.100_015_361);
        let mut t = Tracks::with_history(1, 2, false);
        t.add(old, 0.9, 0, 0, old_time, NOISE).unwrap();
        t.observe(&[0], one(new).as_ref(), &[0], new_time);
        t.follow(&[0], 1);
        let centre = |b: [f32; 4]| f64::midpoint(f64::from(b[0]), f64::from(b[2]));
        let expected = (centre(new) - centre(old)) / (new_time - old_time);
        assert_eq!(t.cx().vel[0], expected as f32);
    }

    /// A replay is the same as tracking the virtual detections frame by frame.
    #[test]
    fn a_replay_equals_tracking_the_straight_path() {
        for missed in [1_u32, 4, 1500] {
            let mut t = Tracks::with_history(1, 1, true);
            let mut plain = Tracks::new(1);
            for tracks in [&mut t, &mut plain] {
                tracks.add(at(0.0), 0.9, 0, 0, 0.0, NOISE).unwrap();
                tracks.predict(0.25, NOISE);
                tracks.correct(&[0], one(at(3.0)).as_ref(), &[0], &[1.0], NOISE);
            }
            t.observe(&[0], one(at(3.0)).as_ref(), &[0], 0.25);
            t.det_index_mut()[0] = 0;
            t.remember();
            for _ in 0..missed {
                t.predict(0.01, NOISE);
                t.det_index_mut()[0] = -1;
                t.remember();
            }

            let steps = missed.min(MOST_REPLAYED) + 1;
            let time = 0.25 + f64::from(steps) * 0.125;
            let end = 3.0 + steps as f32;
            t.rewind(&[0], one(at(end)).as_ref(), &[0], time, NOISE);
            t.correct(&[0], one(at(end)).as_ref(), &[0], &[1.0], NOISE);
            for i in 1..=steps {
                plain.predict(0.125, NOISE);
                let x = one(at(3.0 + i as f32));
                plain.correct(&[0], x.as_ref(), &[0], &[1.0], NOISE);
            }
            assert_eq!(state(&t, 0), state(&plain, 0), "{missed} frames");
        }
    }

    /// A replay over a gap too long for f32 is not finite, so the track keeps the
    /// state it had before.
    #[test]
    fn an_overflowing_replay_keeps_the_state() {
        let mut t = Tracks::with_history(1, 1, true);
        t.add(at(0.0), 0.9, 0, 0, 0.0, NOISE).unwrap();
        t.predict(0.25, NOISE);
        t.correct(&[0], one(at(3.0)).as_ref(), &[0], &[1.0], NOISE);
        t.observe(&[0], one(at(3.0)).as_ref(), &[0], 0.25);
        t.det_index_mut()[0] = 0;
        t.remember();
        t.predict(0.25, NOISE);
        t.det_index_mut()[0] = -1;
        t.remember();
        let before = state(&t, 0);
        assert!(before.iter().all(|c| c.iter().all(|v| v.is_finite())));

        // A match 1e14 s later: each of the two replay steps covers 5e13 s.
        t.rewind(&[0], one(at(5.0)).as_ref(), &[0], 1e14, NOISE);
        assert_eq!(state(&t, 0), before);
    }
}
