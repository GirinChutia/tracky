//! Little-endian byte writer and reader for saved tracker state.
//!
//! Every value is written explicitly in little-endian byte order, and every
//! `f32` and `f64` by its IEEE-754 bits, so a saved state reads back exactly.

use std::fmt;

/// Invalid or corrupt saved state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateError {
    message: String,
}

impl StateError {
    /// A state error with `message`.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for StateError {}

/// Appends explicit little-endian values to a byte buffer.
#[derive(Debug, Default)]
pub struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    /// An empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty writer with room for `capacity` bytes.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
        }
    }

    /// The bytes written so far.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// The bytes written so far.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Empty the writer, keeping its capacity for reuse.
    pub fn clear(&mut self) {
        self.bytes.clear();
    }

    /// Write one byte.
    pub fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    /// Write a `u32` in little-endian order.
    pub fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// Write a `u64` in little-endian order.
    pub fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// Write an `i32` in little-endian order.
    pub fn i32(&mut self, value: i32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// Write an `i64` in little-endian order.
    pub fn i64(&mut self, value: i64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// Write an `f32` by its IEEE-754 bits, in little-endian order.
    pub fn f32(&mut self, value: f32) {
        self.u32(value.to_bits());
    }

    /// Write an `f64` by its IEEE-754 bits, in little-endian order.
    pub fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }
}

/// Reads explicit little-endian values from a byte slice.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    /// A reader at the start of `data`.
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }

    /// Bytes left to read.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.data.len() - self.offset
    }

    /// Check that at least `count` bytes remain, naming what is missing.
    ///
    /// # Errors
    ///
    /// [`StateError`] if fewer than `count` bytes remain.
    pub fn expect(&self, count: usize, what: &str) -> Result<(), StateError> {
        if count > self.remaining() {
            return Err(StateError::new(format!(
                "invalid state: not enough bytes for {what}"
            )));
        }
        Ok(())
    }

    /// Check that nothing remains after the state.
    ///
    /// # Errors
    ///
    /// [`StateError`] if any bytes remain.
    pub fn finish(self) -> Result<(), StateError> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(StateError::new(format!(
                "invalid state: {} trailing bytes",
                self.remaining()
            )))
        }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], StateError> {
        self.expect(count, "a value")?;
        let start = self.offset;
        self.offset += count;
        Ok(&self.data[start..self.offset])
    }

    /// Peek the next little-endian `u32` without consuming it.
    pub(crate) fn peek_u32(&self) -> Option<u32> {
        let end = self.offset.checked_add(4)?;
        if end > self.data.len() {
            return None;
        }
        let mut bytes = [0_u8; 4];
        bytes.copy_from_slice(&self.data[self.offset..end]);
        Some(u32::from_le_bytes(bytes))
    }

    /// Read one byte.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends.
    pub fn u8(&mut self) -> Result<u8, StateError> {
        Ok(self.take(1)?[0])
    }

    /// Read a little-endian `u32`.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends.
    pub fn u32(&mut self) -> Result<u32, StateError> {
        let mut bytes = [0_u8; 4];
        bytes.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(bytes))
    }

    /// Read a little-endian `u64`.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends.
    pub fn u64(&mut self) -> Result<u64, StateError> {
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(bytes))
    }

    /// Read a little-endian `i32`.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends.
    pub fn i32(&mut self) -> Result<i32, StateError> {
        let mut bytes = [0_u8; 4];
        bytes.copy_from_slice(self.take(4)?);
        Ok(i32::from_le_bytes(bytes))
    }

    /// Read a little-endian `i64`.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends.
    pub fn i64(&mut self) -> Result<i64, StateError> {
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(self.take(8)?);
        Ok(i64::from_le_bytes(bytes))
    }

    /// Read an `f32` by its IEEE-754 bits.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends.
    pub fn f32(&mut self) -> Result<f32, StateError> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// Read an `f64` by its IEEE-754 bits.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends.
    pub fn f64(&mut self) -> Result<f64, StateError> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// Read an `f32` that must be finite.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends or the value is not finite.
    pub fn finite_f32(&mut self) -> Result<f32, StateError> {
        let value = self.f32()?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(StateError::new("invalid state: non-finite f32"))
        }
    }

    /// Read an `f64` that must be finite.
    ///
    /// # Errors
    ///
    /// [`StateError`] if the input ends or the value is not finite.
    pub fn finite_f64(&mut self) -> Result<f64, StateError> {
        let value = self.f64()?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(StateError::new("invalid state: non-finite f64"))
        }
    }
}
