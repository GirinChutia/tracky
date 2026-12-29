//! The `_CameraMotion` class: conversion between Python objects and `tracky-camera`.

use std::sync::{Mutex, MutexGuard, TryLockError};

use numpy::{
    PyArray2, PyArrayMethods, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tracky_camera::camera::{MAX_SIZE, MIN_SIZE};
use tracky_camera::{CameraMotion, Error, Image};

/// Why the camera could not be entered.
enum Busy {
    /// Another thread is inside it.
    Taken,
    /// A call panicked while it held the lock.
    Poisoned,
}

/// One camera motion estimator. It serves one video, so a call made while another
/// thread is inside it raises `RuntimeError`.
#[pyclass(frozen, name = "_CameraMotion", module = "tracky._core")]
pub struct PyCameraMotion {
    camera: Mutex<CameraMotion>,
}

impl PyCameraMotion {
    /// Never blocks, so two threads cannot deadlock.
    fn lock(&self) -> Result<MutexGuard<'_, CameraMotion>, Busy> {
        self.camera.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => Busy::Taken,
            TryLockError::Poisoned(_) => Busy::Poisoned,
        })
    }
}

fn busy(error: Busy) -> PyErr {
    PyRuntimeError::new_err(match error {
        Busy::Taken => {
            "this CameraMotion is already in use by another thread. Use one CameraMotion per video"
        }
        Busy::Poisoned => "this CameraMotion is unusable after an internal error. Create a new one",
    })
}

fn value_error(error: Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pymethods]
impl PyCameraMotion {
    #[new]
    fn new(size: i64) -> PyResult<Self> {
        let size = usize::try_from(size).map_err(|_| {
            PyValueError::new_err(format!(
                "size must be from {MIN_SIZE} to {MAX_SIZE}, got {size}"
            ))
        })?;
        let camera = CameraMotion::new(size).map_err(value_error)?;
        Ok(Self {
            camera: Mutex::new(camera),
        })
    }

    /// Take the next image. `image` is C-contiguous `uint8`, `[H, W]` or `[H, W, 3]`,
    /// and `boxes` is `[N, 4]` `float64`. Returns the matrix `[2, 3]` and whether a
    /// motion was measured.
    fn update<'py>(
        &self,
        py: Python<'py>,
        image: PyReadonlyArrayDyn<'py, u8>,
        boxes: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, bool)> {
        let (height, width, channels) = match *image.shape() {
            [height, width] => (height, width, 1),
            [height, width, channels] => (height, width, channels),
            _ => {
                return Err(PyValueError::new_err(
                    "image must have shape [height, width] or [height, width, 3]",
                ));
            }
        };
        if boxes.shape()[1] != 4 {
            return Err(PyValueError::new_err(format!(
                "boxes must have shape [N, 4], got {:?}",
                boxes.shape()
            )));
        }
        let data = image
            .as_slice()
            .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?;
        let boxes = boxes
            .as_slice()
            .map_err(|_| PyValueError::new_err("boxes must be C-contiguous"))?;
        // The image and the boxes are read here, with the interpreter lock held, and
        // shrunk or copied. The caller may reuse its memory after this. The rest is
        // pure Rust on copies, so the interpreter lock is released for it. The lock
        // of this estimator stays held until the end, as in `Tracker`.
        let mut camera = self.lock().map_err(busy)?;
        let frame = camera
            .load(
                Image {
                    data,
                    height,
                    width,
                    channels,
                },
                boxes,
            )
            .map_err(value_error)?;
        let estimate = py.detach(|| frame.run());
        drop(camera);
        let matrix = PyArray2::<f64>::zeros(py, [2, 3], false);
        let flat: Vec<f64> = estimate.matrix.iter().flatten().copied().collect();
        matrix.readwrite().as_slice_mut()?.copy_from_slice(&flat);
        Ok((matrix, estimate.ok))
    }

    /// Forget the previous image and the shape, for a new video.
    fn reset(&self) -> PyResult<()> {
        self.lock().map_err(busy)?.reset();
        Ok(())
    }
}
