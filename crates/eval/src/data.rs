//! Validation and id relabeling shared by the three metrics.

use std::collections::{BTreeSet, HashMap};

use crate::geometry::similarity_matrix;
use crate::{Error, Frame, Geometry};

/// One validated frame with ids mapped to `0..num_ids`.
pub(crate) struct PreparedFrame {
    /// Global ground-truth id of each ground-truth box.
    pub(crate) gt: Vec<usize>,
    /// Global predicted id of each predicted box.
    pub(crate) pred: Vec<usize>,
    /// Row-major `gt.len() x pred.len()` similarity matrix.
    pub(crate) sim: Vec<f64>,
}

/// One validated sequence, ready for the three metrics.
pub(crate) struct PreparedSequence {
    /// Frames in order.
    pub(crate) frames: Vec<PreparedFrame>,
    /// Number of distinct ground-truth ids.
    pub(crate) num_gt_ids: usize,
    /// Number of distinct predicted ids.
    pub(crate) num_pred_ids: usize,
    /// Total ground-truth boxes.
    pub(crate) gt_dets: usize,
    /// Total predicted boxes.
    pub(crate) pred_dets: usize,
}

fn validate_box_values(
    name: &str,
    frame: usize,
    value: &[f64; 5],
    geometry: Geometry,
) -> Result<(), Error> {
    let used = geometry.coordinates();
    for (index, &coordinate) in value[..used].iter().enumerate() {
        if !coordinate.is_finite() {
            return Err(Error::Invalid(format!(
                "{name} frame {frame} box {index} must be finite, got {coordinate}"
            )));
        }
    }
    Ok(())
}

/// Validates a sequence's boxes and ids and builds the prepared frames.
pub(crate) fn prepare_sequence(
    gt: &[Frame],
    pred: &[Frame],
    geometry: Geometry,
) -> Result<PreparedSequence, Error> {
    if gt.len() != pred.len() {
        return Err(Error::Invalid(format!(
            "gt and pred must have the same number of frames, got {} and {}",
            gt.len(),
            pred.len()
        )));
    }
    for (t, frame) in gt.iter().enumerate() {
        validate_frame(frame, "gt", t, geometry)?;
    }
    for (t, frame) in pred.iter().enumerate() {
        validate_frame(frame, "pred", t, geometry)?;
    }

    let mut gt_ids = BTreeSet::new();
    for frame in gt {
        gt_ids.extend(frame.ids.iter().copied());
    }
    let mut pred_ids = BTreeSet::new();
    for frame in pred {
        pred_ids.extend(frame.ids.iter().copied());
    }
    let gt_map: HashMap<i64, usize> = gt_ids
        .iter()
        .enumerate()
        .map(|(index, &id)| (id, index))
        .collect();
    let pred_map: HashMap<i64, usize> = pred_ids
        .iter()
        .enumerate()
        .map(|(index, &id)| (id, index))
        .collect();

    let mut frames = Vec::with_capacity(gt.len());
    let (mut gt_dets, mut pred_dets) = (0usize, 0usize);
    for (gt_frame, pred_frame) in gt.iter().zip(pred) {
        let mapped_gt: Vec<usize> = gt_frame.ids.iter().map(|id| gt_map[id]).collect();
        let mapped_pred: Vec<usize> = pred_frame.ids.iter().map(|id| pred_map[id]).collect();
        let sim = similarity_matrix(&gt_frame.boxes, &pred_frame.boxes, geometry);
        gt_dets += gt_frame.boxes.len();
        pred_dets += pred_frame.boxes.len();
        frames.push(PreparedFrame {
            gt: mapped_gt,
            pred: mapped_pred,
            sim,
        });
    }

    Ok(PreparedSequence {
        frames,
        num_gt_ids: gt_map.len(),
        num_pred_ids: pred_map.len(),
        gt_dets,
        pred_dets,
    })
}

fn validate_frame(
    frame: &Frame,
    name: &str,
    number: usize,
    geometry: Geometry,
) -> Result<(), Error> {
    if frame.ids.len() != frame.boxes.len() {
        return Err(Error::Invalid(format!(
            "{name} frame {number} has {} ids and {} boxes",
            frame.ids.len(),
            frame.boxes.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for &id in &frame.ids {
        if !seen.insert(id) {
            return Err(Error::Invalid(format!(
                "{name} frame {number} has duplicate id {id}"
            )));
        }
    }
    for (index, box_) in frame.boxes.iter().enumerate() {
        validate_box_values(name, number, box_, geometry)?;
        let (width, height) = match geometry {
            Geometry::AxisAligned => {
                if box_[2] < box_[0] || box_[3] < box_[1] {
                    return Err(Error::Invalid(format!(
                        "{name} frame {number} box {index} has x2 < x1 or y2 < y1"
                    )));
                }
                (box_[2] - box_[0], box_[3] - box_[1])
            }
            Geometry::Oriented => {
                if box_[2] < 0.0 || box_[3] < 0.0 {
                    return Err(Error::Invalid(format!(
                        "{name} frame {number} box {index} has negative width or height"
                    )));
                }
                (box_[2], box_[3])
            }
        };
        let area = width * height;
        if !width.is_finite() || !height.is_finite() || !area.is_finite() {
            return Err(Error::Invalid(format!(
                "{name} frame {number} box {index} must have finite width, height and area"
            )));
        }
    }
    Ok(())
}
