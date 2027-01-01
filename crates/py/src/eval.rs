//! Evaluation bindings: passing frames and paths to `tracky-eval`.

use std::path::PathBuf;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyValueError};
use pyo3::prelude::*;
use tracky_eval::{Error, EvalConfig, Frame, Geometry, evaluate, evaluate_mot, evaluate_sequences};

use crate::array::safe_array;

fn py_error(error: Error) -> PyErr {
    match error {
        Error::Invalid(message) => PyValueError::new_err(message),
        Error::Io(io_error) => {
            if io_error.kind() == std::io::ErrorKind::NotFound {
                PyFileNotFoundError::new_err(io_error.to_string())
            } else {
                PyOSError::new_err(io_error.to_string())
            }
        }
    }
}

fn frames_from_arrays(
    ids: Vec<PyReadonlyArray1<'_, i64>>,
    boxes: Vec<PyReadonlyArray2<'_, f64>>,
    geometry: Geometry,
) -> PyResult<Vec<Frame>> {
    if ids.len() != boxes.len() {
        return Err(PyValueError::new_err(format!(
            "ids and boxes must have the same number of frames, got {} and {}",
            ids.len(),
            boxes.len()
        )));
    }
    let coordinates = geometry.coordinates();
    let mut frames = Vec::with_capacity(ids.len());
    for (frame_index, (ids, boxes)) in ids.into_iter().zip(boxes).enumerate() {
        if boxes.shape()[1] != coordinates {
            return Err(PyValueError::new_err(format!(
                "frame {frame_index} boxes must have {coordinates} columns, got {}",
                boxes.shape()[1]
            )));
        }
        let ids = safe_array(ids)?;
        let boxes = safe_array(boxes)?;
        let id_values = ids.as_slice()?;
        let box_values = boxes.as_array();
        if box_values.nrows() != id_values.len() {
            return Err(PyValueError::new_err(format!(
                "frame {frame_index} has {} ids and {} boxes",
                id_values.len(),
                box_values.nrows()
            )));
        }
        let mut frame = Frame::new();
        frame.ids = id_values.to_vec();
        frame.boxes = Vec::with_capacity(box_values.nrows());
        for row in box_values.rows() {
            let mut value = [0.0_f64; 5];
            for (k, slot) in value.iter_mut().enumerate().take(coordinates) {
                *slot = row[k];
            }
            frame.boxes.push(value);
        }
        frames.push(frame);
    }
    Ok(frames)
}

fn summary(result: tracky_eval::EvalResult) -> (Vec<f64>, Vec<u64>) {
    (
        result.summary_floats().to_vec(),
        result.summary_counts().to_vec(),
    )
}

/// Evaluate one axis-aligned or oriented sequence.
#[pyfunction]
pub fn _eval<'py>(
    py: Python<'py>,
    gt_ids: Vec<PyReadonlyArray1<'py, i64>>,
    gt_boxes: Vec<PyReadonlyArray2<'py, f64>>,
    pred_ids: Vec<PyReadonlyArray1<'py, i64>>,
    pred_boxes: Vec<PyReadonlyArray2<'py, f64>>,
    geometry: &str,
    iou_threshold: f64,
) -> PyResult<(Vec<f64>, Vec<u64>)> {
    let geometry = Geometry::parse(geometry).map_err(py_error)?;
    let config = EvalConfig {
        geometry,
        iou_threshold,
    };
    let gt = frames_from_arrays(gt_ids, gt_boxes, geometry)?;
    let pred = frames_from_arrays(pred_ids, pred_boxes, geometry)?;
    let result = py
        .detach(|| evaluate(&gt, &pred, config))
        .map_err(py_error)?;
    Ok(summary(result))
}

/// Evaluate several sequences, whose frames are concatenated and split by
/// `sequence_lengths`.
#[pyfunction]
#[allow(clippy::too_many_arguments)] // Parallel lists of frame arrays, one per side.
pub fn _eval_sequences<'py>(
    py: Python<'py>,
    gt_ids: Vec<PyReadonlyArray1<'py, i64>>,
    gt_boxes: Vec<PyReadonlyArray2<'py, f64>>,
    pred_ids: Vec<PyReadonlyArray1<'py, i64>>,
    pred_boxes: Vec<PyReadonlyArray2<'py, f64>>,
    sequence_lengths: Vec<usize>,
    geometry: &str,
    iou_threshold: f64,
) -> PyResult<(Vec<f64>, Vec<u64>)> {
    let geometry = Geometry::parse(geometry).map_err(py_error)?;
    let config = EvalConfig {
        geometry,
        iou_threshold,
    };
    let gt = frames_from_arrays(gt_ids, gt_boxes, geometry)?;
    let pred = frames_from_arrays(pred_ids, pred_boxes, geometry)?;
    if gt.len() != pred.len() {
        return Err(PyValueError::new_err(format!(
            "gt and pred must have the same number of frames, got {} and {}",
            gt.len(),
            pred.len()
        )));
    }
    let total: usize = sequence_lengths.iter().sum();
    if total != gt.len() {
        return Err(PyValueError::new_err(format!(
            "sequence_lengths sum to {total}, but there are {} frames",
            gt.len()
        )));
    }
    let result = py
        .detach(|| {
            let mut sequences = Vec::with_capacity(sequence_lengths.len());
            let mut start = 0usize;
            for &length in &sequence_lengths {
                let end = start + length;
                sequences.push((&gt[start..end], &pred[start..end]));
                start = end;
            }
            evaluate_sequences(&sequences, config)
        })
        .map_err(py_error)?;
    Ok(summary(result))
}

/// Read two `MOTChallenge` files and evaluate them.
#[pyfunction]
pub fn _eval_mot(
    py: Python<'_>,
    gt_path: &str,
    pred_path: &str,
    iou_threshold: f64,
) -> PyResult<(Vec<f64>, Vec<u64>)> {
    let gt_path = PathBuf::from(gt_path);
    let pred_path = PathBuf::from(pred_path);
    let result = py
        .detach(|| evaluate_mot(&gt_path, &pred_path, iou_threshold))
        .map_err(py_error)?;
    Ok(summary(result))
}
