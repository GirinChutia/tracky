//! Sparse table of the track and detection pairs worth matching.

/// Candidate pairs grouped by row, where a row is a track and a column is a
/// detection.
///
/// Row `i` owns the entries `row_start[i]..row_start[i + 1]` of `col` and
/// `gain`. Columns ascend within a row, so the table does not depend on how the
/// pairs were found.
#[derive(Clone, Debug, Default)]
pub struct Candidates {
    /// Start of each row, plus the total at the end: `rows + 1` values.
    pub row_start: Vec<u32>,
    /// Detection of each pair.
    pub col: Vec<u32>,
    /// Value of matching each pair. Higher is better.
    pub gain: Vec<f32>,
    /// Number of detections, including those without any pair.
    pub cols: usize,
}

impl Candidates {
    /// Number of tracks, including those without any pair.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.row_start.len().saturating_sub(1)
    }

    /// Remove all rows, set the number of columns and keep the memory.
    pub fn reset(&mut self, cols: usize) {
        self.row_start.clear();
        self.row_start.push(0);
        self.col.clear();
        self.gain.clear();
        self.cols = cols;
    }

    /// End the current row. Call once per track, after pushing its pairs.
    pub fn finish_row(&mut self) {
        self.row_start.push(self.col.len() as u32);
    }
}
