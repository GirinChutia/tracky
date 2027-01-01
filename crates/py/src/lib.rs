//! Python bindings for tracky, built as the extension module `tracky._core`.
//!
//! The bindings stay thin: they check and convert input, then call the other
//! crates.

// PyO3 arguments are extracted by value, and its generated wrappers call our
// underscore-prefixed functions.
#![allow(clippy::needless_pass_by_value, clippy::used_underscore_items)]

use pyo3::prelude::*;

mod array;
mod camera;
mod engine;
mod eval;
mod reid;
#[cfg(feature = "testing")]
mod testing;

/// The `tracky._core` extension module.
///
/// `gil_used = false` declares the module safe without the GIL. Its only shared
/// mutable state is inside `_Engine`, behind a lock. Recheck this before adding
/// any.
#[pymodule(gil_used = false)]
mod _core {
    use numpy::{PyArray1, PyReadonlyArray1, PyUntypedArrayMethods};
    use pyo3::prelude::*;

    #[pymodule_export]
    use crate::camera::PyCameraMotion;
    #[pymodule_export]
    use crate::engine::PyEngine;
    #[pymodule_export]
    use crate::eval::{_eval, _eval_mot, _eval_sequences};
    #[pymodule_export]
    use crate::reid::_crops;

    #[cfg(feature = "testing")]
    #[pymodule_export]
    use crate::testing::{
        _testing_assign, _testing_corner_scores, _testing_downsample, _testing_filter,
        _testing_least_squares, _testing_overlap, _testing_shrink, _testing_tracky,
    };

    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");

    /// Return a new array that owns a copy of a 1D `float32` array.
    ///
    /// It only exists to prove that `NumPy` arrays cross the boundary in a built
    /// wheel.
    #[pyfunction]
    fn _copy_array<'py>(
        py: Python<'py>,
        array: PyReadonlyArray1<'py, f32>,
    ) -> Bound<'py, PyArray1<f32>> {
        let values: Vec<f32> = match array.as_slice() {
            Ok(slice) => slice.to_vec(),
            // Strided input, such as `a[::2]`.
            Err(_) => array.as_array().iter().copied().collect(),
        };
        debug_assert_eq!(values.len(), array.len());
        PyArray1::from_vec(py, values)
    }
}
