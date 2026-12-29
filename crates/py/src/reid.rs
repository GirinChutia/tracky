//! The `_crops` function: conversion between `NumPy` arrays and `tracky-reid`.

use numpy::{
    PyArray1, PyArray4, PyArrayMethods, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use tracky_reid::{Error, Image, crops_into};

/// Copies `source` into a new vector, failing with `MemoryError` when there is no room.
fn copy_checked<T: Copy>(source: &[T]) -> PyResult<Vec<T>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(source.len())
        .map_err(|_| memory_error())?;
    copy.extend_from_slice(source);
    Ok(copy)
}

fn memory_error() -> PyErr {
    PyMemoryError::new_err("not enough memory for the crops: use fewer boxes or a smaller size")
}

/// Cuts the boxes out of an RGB image and resizes each to `height` by `width`.
///
/// `image` is C-contiguous `uint8` `[H, W, 3]`, and `boxes` is `[N, 4]` `float64`. The
/// result is `uint8` `[N, height, width, 3]`.
///
/// The image and the boxes are copied while the interpreter lock is held, and the
/// resizing runs without it. The copy costs a fraction of a millisecond for a 1080p
/// frame, and it means no Python memory is read while the lock is released. Free-threaded
/// builds need no lock at all. Every buffer whose size depends on the input is reserved
/// with `try_reserve_exact`, so a request that does not fit raises `MemoryError`.
#[pyfunction]
pub fn _crops<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    boxes: PyReadonlyArray2<'py, f64>,
    height: usize,
    width: usize,
) -> PyResult<Bound<'py, PyArray4<u8>>> {
    let [image_height, image_width, 3] = *image.shape() else {
        return Err(PyValueError::new_err(format!(
            "image must have shape [height, width, 3], got {:?}",
            image.shape()
        )));
    };
    if boxes.shape()[1] != 4 {
        return Err(PyValueError::new_err(format!(
            "boxes must have shape [N, 4], got {:?}",
            boxes.shape()
        )));
    }
    let data = copy_checked(
        image
            .as_slice()
            .map_err(|_| PyValueError::new_err("image must be C-contiguous"))?,
    )?;
    let coords = copy_checked(
        boxes
            .as_slice()
            .map_err(|_| PyValueError::new_err("boxes must be C-contiguous"))?,
    )?;
    let count = boxes.shape()[0];
    let total = count
        .checked_mul(height)
        .and_then(|value| value.checked_mul(width))
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(memory_error)?;
    let mut pixels: Vec<u8> = Vec::new();
    pixels
        .try_reserve_exact(total)
        .map_err(|_| memory_error())?;
    pixels.resize(total, 0);
    let pixels = py
        .detach(move || {
            let image = Image {
                data: &data,
                height: image_height,
                width: image_width,
            };
            crops_into(image, &coords, height, width, &mut pixels).map(|()| pixels)
        })
        .map_err(|error| match error {
            Error::Memory => memory_error(),
            other => PyValueError::new_err(format!("{other}")),
        })?;
    PyArray1::from_vec(py, pixels).reshape([count, height, width, 3])
}
