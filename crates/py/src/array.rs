//! Shared checks for `NumPy` arrays that enter Rust.

use std::mem::size_of;

use numpy::ndarray::Dimension;
use numpy::{Element, PyArray, PyArrayMethods, PyReadonlyArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Whether `array` can be read directly as an aligned, C-ordered Rust view or slice.
fn is_safe<T, D>(array: &PyReadonlyArray<'_, T, D>) -> bool
where
    T: Element,
    D: Dimension,
{
    if !array.is_c_contiguous() || !array.is_aligned() {
        return false;
    }
    if array.strides().iter().any(|&stride| stride < 0) {
        return false;
    }
    if array.len() == 0 {
        return true;
    }
    let mut step = size_of::<T>() as isize;
    for (&dim, &stride) in array.shape().iter().rev().zip(array.strides().iter().rev()) {
        if dim > 1 && stride != step {
            return false;
        }
        step = step.saturating_mul(dim as isize);
    }
    true
}

/// Returns `array` when it is C-contiguous, aligned and has C-order strides.
///
/// Otherwise `NumPy` first makes an aligned, C-ordered array, so Rust never builds
/// a view or slice from memory with unsupported strides or alignment.
///
/// # Errors
///
/// A Python error from `NumPy` while making the copy.
pub fn safe_array<'py, T, D>(
    array: PyReadonlyArray<'py, T, D>,
) -> PyResult<PyReadonlyArray<'py, T, D>>
where
    T: Element,
    D: Dimension,
{
    if is_safe(&array) {
        return Ok(array);
    }
    let py = array.py();
    let numpy = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("requirements", ("C", "A"))?;
    let converted = numpy
        .getattr("require")?
        .call((array.as_any(),), Some(&kwargs))?;
    let converted = converted.cast::<PyArray<T, D>>()?.readonly();
    if is_safe(&converted) {
        return Ok(converted);
    }
    // A zero-size array can be C-contiguous and aligned with odd or negative strides.
    let kwargs = PyDict::new(py);
    kwargs.set_item("order", "C")?;
    kwargs.set_item("copy", true)?;
    let copied = numpy
        .getattr("array")?
        .call((converted.as_any(),), Some(&kwargs))?;
    Ok(copied.cast::<PyArray<T, D>>()?.readonly())
}
