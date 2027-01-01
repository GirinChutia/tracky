//! Reading `MOTChallenge` text files (`frame,id,x,y,w,h,conf,...`).

use std::collections::BTreeMap;
use std::path::Path;

use crate::geometry::similarity_matrix;
use crate::{Error, Frame, Geometry, assign::linear_sum_assignment_max};

/// One row read from a `MOTChallenge` text file.
#[derive(Clone, Debug, PartialEq)]
pub struct MotRow {
    /// 1-based frame number.
    pub frame: u64,
    /// Track id.
    pub id: i64,
    /// Left edge of the box.
    pub x: f64,
    /// Top edge of the box.
    pub y: f64,
    /// Box width.
    pub width: f64,
    /// Box height.
    pub height: f64,
    /// Column 7: confidence for results, zero-marked flag for ground truth.
    pub score: f64,
    /// Column 8 (class id) when the row has at least 8 columns.
    pub class_id: Option<i64>,
    /// Number of columns the row had.
    pub columns: usize,
}

/// Parse the text of a `MOTChallenge` file.
///
/// Blank lines are skipped. Fields are comma separated (or whitespace
/// separated if the line has no comma), and at least six columns are needed:
/// `frame,id,x,y,w,h`. Extra columns are kept as `score`, `class_id` and
/// ignored after that.
///
/// # Errors
///
/// Returns [`Error::Invalid`] for a line with too few columns or a value that
/// is not a finite whole number where one is needed.
pub fn parse_mot_text(text: &str) -> Result<Vec<MotRow>, Error> {
    let mut rows = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim().trim_start_matches('\u{feff}').trim();
        if line.is_empty() {
            continue;
        }
        let mut fields: Vec<&str> = if line.contains(',') {
            line.split(',').map(str::trim).collect()
        } else {
            line.split_whitespace().collect()
        };
        while fields.last().is_some_and(|field| field.is_empty()) {
            fields.pop();
        }
        let number = index + 1;
        if fields.len() < 6 {
            return Err(Error::Invalid(format!(
                "line {number}: expected at least 6 columns (frame,id,x,y,w,h), got {}",
                fields.len()
            )));
        }
        let frame = whole(fields[0], "frame", number)?;
        if frame < 1 {
            return Err(Error::Invalid(format!(
                "line {number}: frame must be at least 1, got {frame}"
            )));
        }
        let id = whole(fields[1], "id", number)?;
        let x = finite(fields[2], "x", number)?;
        let y = finite(fields[3], "y", number)?;
        let width = finite(fields[4], "width", number)?;
        let height = finite(fields[5], "height", number)?;
        if width < 0.0 || height < 0.0 {
            return Err(Error::Invalid(format!(
                "line {number}: width and height must be non-negative, got {width} and {height}"
            )));
        }
        let score = if fields.len() > 6 {
            finite(fields[6], "score", number)?
        } else {
            1.0
        };
        let class_id = if fields.len() > 7 {
            Some(whole(fields[7], "class", number)?)
        } else {
            None
        };
        rows.push(MotRow {
            frame: frame as u64,
            id,
            x,
            y,
            width,
            height,
            score,
            class_id,
            columns: fields.len(),
        });
    }
    Ok(rows)
}

/// Read and parse a `MOTChallenge` file.
///
/// # Errors
///
/// Returns [`Error::Io`] if the file cannot be read, or [`Error::Invalid`] for
/// a malformed row.
pub fn parse_mot_file(path: &Path) -> Result<Vec<MotRow>, Error> {
    let text = std::fs::read_to_string(path)?;
    parse_mot_text(&text)
}

fn finite(value: &str, name: &str, line: usize) -> Result<f64, Error> {
    let number: f64 = value.parse().map_err(|_| {
        Error::Invalid(format!(
            "line {line}: {name} must be a number, got {value:?}"
        ))
    })?;
    if !number.is_finite() {
        return Err(Error::Invalid(format!(
            "line {line}: {name} must be finite, got {value:?}"
        )));
    }
    Ok(number)
}

fn whole(value: &str, name: &str, line: usize) -> Result<i64, Error> {
    const EXACT_LIMIT: f64 = 9_007_199_254_740_992.0;

    if let Ok(number) = value.parse::<i64>() {
        return Ok(number);
    }
    let number = finite(value, name, line)?;
    if number.fract() != 0.0 {
        return Err(Error::Invalid(format!(
            "line {line}: {name} must be a whole number, got {value:?}"
        )));
    }
    // At 2^53 a decimal form is ambiguous with 2^53 + 1 in f64.
    if number.abs() >= EXACT_LIMIT {
        return Err(Error::Invalid(format!(
            "line {line}: {name} is too large; write it as a plain 64-bit integer, got {value:?}"
        )));
    }
    Ok(number as i64)
}

fn to_box(row: &MotRow) -> [f64; 5] {
    [row.x, row.y, row.x + row.width, row.y + row.height, 0.0]
}

/// Convert raw MOT rows into evaluator frames, applying the standard MOT
/// pedestrian preprocessing when the ground truth has the 8-column format:
/// keep `class == 1` rows that are not zero-marked, and remove tracker boxes
/// matched to distractor classes.
pub(crate) fn build_frames(gt_rows: &[MotRow], pred_rows: &[MotRow]) -> (Vec<Frame>, Vec<Frame>) {
    const DISTRACTORS: [i64; 4] = [2, 7, 8, 12];
    let mut gt_by_frame: BTreeMap<u64, Vec<&MotRow>> = BTreeMap::new();
    for row in gt_rows {
        gt_by_frame.entry(row.frame).or_default().push(row);
    }
    let mut pred_by_frame: BTreeMap<u64, Vec<&MotRow>> = BTreeMap::new();
    for row in pred_rows {
        pred_by_frame.entry(row.frame).or_default().push(row);
    }
    let mut frame_numbers: Vec<u64> = gt_by_frame
        .keys()
        .chain(pred_by_frame.keys())
        .copied()
        .collect();
    frame_numbers.sort_unstable();
    frame_numbers.dedup();

    // TrackEval's MOTChallenge preprocessing assumes ground-truth rows in the
    // 8-column format (zero-marked and class columns with MOT class ids 1..=13).
    // Synthetic files in result layout, such as class -1 or only 6/7 columns, are
    // read as plain boxes without filtering.
    let preprocess_gt = !gt_rows.is_empty()
        && gt_rows.iter().all(|row| {
            row.columns >= 8 && row.class_id.is_some_and(|class| (1..=13).contains(&class))
        });
    let mut gt_frames = Vec::new();
    let mut pred_frames = Vec::new();
    for frame_number in frame_numbers {
        let raw_gt = gt_by_frame
            .get(&frame_number)
            .map_or(&[][..], Vec::as_slice);
        let raw_pred = pred_by_frame
            .get(&frame_number)
            .map_or(&[][..], Vec::as_slice);
        let mut removed = vec![false; raw_pred.len()];
        if preprocess_gt && !raw_gt.is_empty() && !raw_pred.is_empty() {
            let has_distractor = raw_gt.iter().any(|row| {
                row.class_id
                    .is_some_and(|class| DISTRACTORS.contains(&class))
            });
            if has_distractor {
                let gt_boxes: Vec<[f64; 5]> = raw_gt.iter().map(|row| to_box(row)).collect();
                let pred_boxes: Vec<[f64; 5]> = raw_pred.iter().map(|row| to_box(row)).collect();
                let mut scores = similarity_matrix(&gt_boxes, &pred_boxes, Geometry::AxisAligned);
                for score in &mut scores {
                    if *score < 0.5 - f64::EPSILON {
                        *score = 0.0;
                    }
                }
                let pairs = linear_sum_assignment_max(&scores, raw_gt.len(), raw_pred.len());
                for (gt_index, pred_index) in pairs {
                    if scores[gt_index * raw_pred.len() + pred_index] > f64::EPSILON
                        && raw_gt[gt_index]
                            .class_id
                            .is_some_and(|class| DISTRACTORS.contains(&class))
                    {
                        removed[pred_index] = true;
                    }
                }
            }
        }

        let mut gt_frame = Frame::new();
        for row in raw_gt {
            if preprocess_gt && (row.score == 0.0 || row.class_id != Some(1)) {
                continue;
            }
            gt_frame.ids.push(row.id);
            gt_frame.boxes.push(to_box(row));
        }
        let mut pred_frame = Frame::new();
        for (index, row) in raw_pred.iter().enumerate() {
            if removed[index] {
                continue;
            }
            pred_frame.ids.push(row.id);
            pred_frame.boxes.push(to_box(row));
        }
        if gt_frame.is_empty() && pred_frame.is_empty() {
            continue;
        }
        gt_frames.push(gt_frame);
        pred_frames.push(pred_frame);
    }
    (gt_frames, pred_frames)
}
