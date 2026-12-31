//! Saving and restoring the live tracks.

use super::history::{History, Replay};
use super::{TrackState, Tracks};
use crate::appearance::{NO_SLOT, Slots};
use crate::filter::Coord;
use crate::state::{Reader, StateError, Writer};

/// Marker before the oriented extension of a saved track storage.
const ORIENTED_MARKER: u32 = 0x4F52_4945;

fn size_of(count: usize, width: usize, what: &str) -> Result<usize, StateError> {
    count
        .checked_mul(width)
        .ok_or_else(|| StateError::new(format!("invalid state: {what} is too large")))
}

fn read_f32_into(
    reader: &mut Reader<'_>,
    count: usize,
    out: &mut Vec<f32>,
    what: &str,
) -> Result<(), StateError> {
    reader.expect(size_of(count, 4, what)?, what)?;
    out.clear();
    for _ in 0..count {
        out.push(reader.finite_f32()?);
    }
    Ok(())
}

fn read_f64_into(
    reader: &mut Reader<'_>,
    count: usize,
    out: &mut Vec<f64>,
    what: &str,
) -> Result<(), StateError> {
    reader.expect(size_of(count, 8, what)?, what)?;
    out.clear();
    for _ in 0..count {
        out.push(reader.finite_f64()?);
    }
    Ok(())
}

fn read_u32_into(
    reader: &mut Reader<'_>,
    count: usize,
    out: &mut Vec<u32>,
    what: &str,
) -> Result<(), StateError> {
    reader.expect(size_of(count, 4, what)?, what)?;
    out.clear();
    for _ in 0..count {
        out.push(reader.u32()?);
    }
    Ok(())
}

fn read_i32_into(
    reader: &mut Reader<'_>,
    count: usize,
    out: &mut Vec<i32>,
    what: &str,
) -> Result<(), StateError> {
    reader.expect(size_of(count, 4, what)?, what)?;
    out.clear();
    for _ in 0..count {
        out.push(reader.i32()?);
    }
    Ok(())
}

impl Tracks {
    /// Append the live tracks, their history, replay state and appearance memory.
    pub fn encode_state(&self, writer: &mut Writer) {
        writer.u32(self.capacity as u32);
        writer.u32(self.len() as u32);
        writer.i64(self.next_id);

        for coord in [&self.cx, &self.cy, &self.w, &self.h] {
            for field in [
                &coord.pos,
                &coord.vel,
                &coord.p_pp,
                &coord.p_pv,
                &coord.p_vv,
            ] {
                for &value in field {
                    writer.f32(value);
                }
            }
        }
        for &value in &self.id {
            writer.i64(value);
        }
        for &state in &self.state {
            writer.u8(state as u8);
        }
        for &value in &self.score {
            writer.f32(value);
        }
        for &value in &self.class_id {
            writer.i32(value);
        }
        for &value in &self.det_index {
            writer.i32(value);
        }
        for &value in &self.hits {
            writer.u32(value);
        }
        for &value in &self.start_time {
            writer.f64(value);
        }
        for &value in &self.last_seen {
            writer.f64(value);
        }
        for &value in &self.last_embedded {
            writer.f64(value);
        }
        for &value in &self.away {
            writer.u8(value);
        }

        self.history.encode_state(writer);
        if let Some(replay) = &self.replay {
            writer.u8(1);
            replay.encode_state(writer);
        } else {
            writer.u8(0);
        }

        let dim = self.memory.dim();
        writer.u32(dim as u32);
        writer.u32(self.slot.len() as u32);
        for &slot in &self.slot {
            writer.u32(slot);
        }
        let values = self.memory.state_values();
        writer.u32(values.len() as u32);
        for &value in values {
            writer.f32(value);
        }
        let free = self.memory.state_free();
        writer.u32(free.len() as u32);
        for &slot in free {
            writer.u32(slot);
        }
        if let Some(angle) = &self.angle {
            writer.u32(ORIENTED_MARKER);
            for field in [
                &angle.pos,
                &angle.vel,
                &angle.p_pp,
                &angle.p_pv,
                &angle.p_vv,
            ] {
                for &value in field {
                    writer.f32(value);
                }
            }
            self.history.encode_angles(writer);
            if let Some(replay) = &self.replay {
                replay.encode_angles(writer);
            }
        }
    }

    /// Read and check the live tracks against the plan's capacity, history and replay.
    ///
    /// # Errors
    ///
    /// [`StateError`] on any truncated, extra, inconsistent or invalid value.
    pub fn decode_state(
        reader: &mut Reader<'_>,
        capacity: usize,
        depth: usize,
        replay: bool,
        appearance: bool,
    ) -> Result<Self, StateError> {
        Self::decode_state_impl(reader, capacity, depth, replay, appearance, None)
    }

    /// Decode live tracks, requiring the stored state to match `oriented`.
    ///
    /// # Errors
    ///
    /// [`StateError`] on any truncated, extra, inconsistent or invalid value, or
    /// if the stored orientation differs from `oriented`.
    pub fn decode_state_oriented(
        reader: &mut Reader<'_>,
        capacity: usize,
        depth: usize,
        replay: bool,
        appearance: bool,
        oriented: bool,
    ) -> Result<Self, StateError> {
        Self::decode_state_impl(reader, capacity, depth, replay, appearance, Some(oriented))
    }

    #[allow(clippy::too_many_lines)]
    fn decode_state_impl(
        reader: &mut Reader<'_>,
        capacity: usize,
        depth: usize,
        replay: bool,
        _appearance: bool,
        expected_oriented: Option<bool>,
    ) -> Result<Self, StateError> {
        let stored_capacity = reader.u32()? as usize;
        if stored_capacity != capacity {
            return Err(StateError::new(format!(
                "invalid state: track capacity {stored_capacity} does not match {capacity}"
            )));
        }
        let len = reader.u32()? as usize;
        if len > capacity {
            return Err(StateError::new(format!(
                "invalid state: {len} tracks exceed capacity {capacity}"
            )));
        }
        let next_id = reader.i64()?;
        if next_id <= 0 {
            return Err(StateError::new(
                "invalid state: next track id must be positive",
            ));
        }

        let mut tracks = Self::new(capacity);
        tracks.next_id = next_id;
        for coord in [&mut tracks.cx, &mut tracks.cy, &mut tracks.w, &mut tracks.h] {
            read_f32_into(reader, len, &mut coord.pos, "track positions")?;
            read_f32_into(reader, len, &mut coord.vel, "track velocities")?;
            read_f32_into(reader, len, &mut coord.p_pp, "track position variances")?;
            read_f32_into(reader, len, &mut coord.p_pv, "track covariances")?;
            read_f32_into(reader, len, &mut coord.p_vv, "track velocity variances")?;
        }

        reader.expect(size_of(len, 8, "track ids")?, "track ids")?;
        tracks.id.clear();
        let mut previous = 0_i64;
        for _ in 0..len {
            let id = reader.i64()?;
            if id <= previous {
                return Err(StateError::new(format!(
                    "invalid state: track id {id} is not above {previous}"
                )));
            }
            if id >= next_id {
                return Err(StateError::new(format!(
                    "invalid state: track id {id} is not below next id {next_id}"
                )));
            }
            previous = id;
            tracks.id.push(id);
        }

        reader.expect(size_of(len, 1, "track states")?, "track states")?;
        tracks.state.clear();
        for _ in 0..len {
            let state = match reader.u8()? {
                0 => TrackState::Tentative,
                1 => TrackState::Confirmed,
                2 => TrackState::Lost,
                other => {
                    return Err(StateError::new(format!(
                        "invalid state: unknown track state {other}"
                    )));
                }
            };
            tracks.state.push(state);
        }
        read_f32_into(reader, len, &mut tracks.score, "track scores")?;
        read_i32_into(reader, len, &mut tracks.class_id, "track classes")?;
        read_i32_into(reader, len, &mut tracks.det_index, "track detections")?;
        read_u32_into(reader, len, &mut tracks.hits, "track hits")?;
        if tracks.hits.contains(&0) {
            return Err(StateError::new(
                "invalid state: track hits must be at least 1",
            ));
        }
        read_f64_into(reader, len, &mut tracks.start_time, "track start times")?;
        read_f64_into(reader, len, &mut tracks.last_seen, "track last seen times")?;
        read_f64_into(
            reader,
            len,
            &mut tracks.last_embedded,
            "track last embedded times",
        )?;
        reader.expect(size_of(len, 1, "track away flags")?, "track away flags")?;
        tracks.away.clear();
        for _ in 0..len {
            let away = reader.u8()?;
            if away > 1 {
                return Err(StateError::new(format!(
                    "invalid state: unknown away flag {away}"
                )));
            }
            tracks.away.push(away);
        }

        tracks.history = History::decode_state(reader, len, capacity, depth)?;
        let present = reader.u8()?;
        if present > 1 || (present == 1) != replay {
            return Err(StateError::new(format!(
                "invalid state: replay marker {present} does not match {replay}"
            )));
        }
        tracks.replay = if present == 1 {
            Some(Replay::decode_state(reader, len, capacity)?)
        } else {
            None
        };

        let dim = reader.u32()? as usize;
        if dim > 8192 {
            return Err(StateError::new(format!(
                "invalid state: appearance width {dim} is above 8192"
            )));
        }
        let slot_count = reader.u32()? as usize;
        if dim == 0 && slot_count != 0 {
            return Err(StateError::new(
                "invalid state: appearance slots without an appearance width",
            ));
        }
        if dim > 0 && slot_count != len {
            return Err(StateError::new(format!(
                "invalid state: {slot_count} appearance slots for {len} tracks"
            )));
        }
        reader.expect(
            size_of(slot_count, 4, "appearance slots")?,
            "appearance slots",
        )?;
        tracks.slot.clear();
        for _ in 0..slot_count {
            tracks.slot.push(reader.u32()?);
        }
        let values_count = reader.u32()? as usize;
        let total_slots = if dim == 0 {
            if values_count != 0 {
                return Err(StateError::new(
                    "invalid state: appearance values without an appearance width",
                ));
            }
            0
        } else {
            if values_count % dim != 0 {
                return Err(StateError::new(format!(
                    "invalid state: {values_count} appearance values are not a whole number of \
                     width-{dim} vectors"
                )));
            }
            let slots = values_count / dim;
            if slots > capacity {
                return Err(StateError::new(format!(
                    "invalid state: {slots} appearance slots exceed capacity {capacity}"
                )));
            }
            slots
        };
        reader.expect(
            size_of(values_count, 4, "appearance values")?,
            "appearance values",
        )?;
        let mut values = Vec::with_capacity(values_count);
        for _ in 0..values_count {
            values.push(reader.finite_f32()?);
        }
        let free_count = reader.u32()? as usize;
        if free_count > total_slots {
            return Err(StateError::new(format!(
                "invalid state: {free_count} free appearance slots exceed {total_slots}"
            )));
        }
        reader.expect(
            size_of(free_count, 4, "free appearance slots")?,
            "free appearance slots",
        )?;
        let mut free = Vec::with_capacity(capacity);
        for _ in 0..free_count {
            free.push(reader.u32()?);
        }

        let mut occupied = vec![false; total_slots];
        let mut used = 0_usize;
        for &slot in &tracks.slot {
            if slot == NO_SLOT {
                continue;
            }
            let index = slot as usize;
            if index >= total_slots {
                return Err(StateError::new(format!(
                    "invalid state: appearance slot {slot} is out of range"
                )));
            }
            if occupied[index] {
                return Err(StateError::new(format!(
                    "invalid state: appearance slot {slot} is used twice"
                )));
            }
            occupied[index] = true;
            used += 1;
        }
        for &slot in &free {
            let index = slot as usize;
            if index >= total_slots {
                return Err(StateError::new(format!(
                    "invalid state: free appearance slot {slot} is out of range"
                )));
            }
            if occupied[index] {
                return Err(StateError::new(format!(
                    "invalid state: appearance slot {slot} is both used and free, or freed twice"
                )));
            }
            occupied[index] = true;
        }
        if used + free_count != total_slots {
            return Err(StateError::new(format!(
                "invalid state: {used} used and {free_count} free appearance slots do not cover \
                 {total_slots}"
            )));
        }
        tracks.memory = Slots::from_state(dim, values, free);
        let oriented = match expected_oriented {
            Some(true) => {
                if reader.peek_u32() != Some(ORIENTED_MARKER) {
                    return Err(StateError::new(
                        "invalid state: expected an oriented track storage",
                    ));
                }
                true
            }
            Some(false) => false,
            None => reader.peek_u32() == Some(ORIENTED_MARKER),
        };
        if oriented {
            let marker = reader.u32()?;
            if marker != ORIENTED_MARKER {
                return Err(StateError::new("invalid state: bad oriented track marker"));
            }
            let mut angle = Coord::with_capacity(capacity);
            read_f32_into(reader, len, &mut angle.pos, "track angle positions")?;
            read_f32_into(reader, len, &mut angle.vel, "track angle velocities")?;
            read_f32_into(reader, len, &mut angle.p_pp, "track angle variances")?;
            read_f32_into(reader, len, &mut angle.p_pv, "track angle covariances")?;
            read_f32_into(
                reader,
                len,
                &mut angle.p_vv,
                "track angle velocity variances",
            )?;
            tracks.history.decode_angles(reader)?;
            if let Some(replay) = &mut tracks.replay {
                replay.decode_angles(reader, len)?;
            }
            tracks.angle = Some(angle);
            tracks.z_angle = Vec::with_capacity(capacity);
        }
        Ok(tracks)
    }
}
