//! The `_Engine` class: conversion between Python objects and `tracky-engine`.

use std::sync::{Mutex, MutexGuard, TryLockError};

use numpy::{
    PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tracky_engine::{
    CameraInput, ConstantVelocity, Direction, Engine, Error, Lifecycle, Motion, Options, Output,
    Plan, ScoreLevels, Spec, Stage, Term,
};

/// Detections plus tracks from which the engine runs without the interpreter
/// lock. Taking the lock back from a thread busy with Python takes about 5 ms
/// (the switch interval), which would turn a frame of a few microseconds into
/// milliseconds. From this size a frame takes about 0.1 ms or more, and it is
/// worth letting other threads run.
const DETACH_FROM: usize = 1000;

/// `(detection bits, track-state bits, [(term, parameter)], min_similarity,
/// min_similarity_per_tenfold, [(per_radian, steps, min_shift)])`.
type StageTuple = (i64, i64, Vec<(i64, f32)>, f32, f32, Vec<(f32, i64, f32)>);

type OutputTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);

fn value_error(error: Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn integer<T: TryFrom<i64>>(value: i64, name: &str) -> PyResult<T> {
    T::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("{name} is out of range, got {value}")))
}

/// `(model, its parameters)`, and whether gaps are replayed.
fn motion((model, parameters): (i64, Vec<f32>), replay_gaps: bool) -> PyResult<Motion> {
    if replay_gaps && model != 0 {
        return Err(PyValueError::new_err(
            "replay_gaps needs ConstantVelocity motion",
        ));
    }
    Ok(match (model, parameters.as_slice()) {
        (
            0,
            &[
                position,
                velocity,
                detection,
                start_position,
                start_velocity,
            ],
        ) => Motion::ConstantVelocity(ConstantVelocity {
            position_noise: position,
            velocity_noise: velocity,
            detection_noise: detection,
            start_position_noise: start_position,
            start_velocity_noise: start_velocity,
            replay_gaps,
        }),
        (1, &[steps]) if steps.fract() == 0.0 => Motion::AverageVelocity {
            // The plan checks the range; the cast saturates.
            steps: steps as u32,
        },
        (2, &[]) => Motion::Stationary,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown motion {model} with parameters {parameters:?}"
            )));
        }
    })
}

fn stage(
    (dets, tracks, terms, min_similarity, min_similarity_per_tenfold, prefer): StageTuple,
) -> PyResult<Stage> {
    let similarity = terms
        .into_iter()
        .map(|(kind, parameter)| match kind {
            0 => Ok(Term::Iou { buffer: parameter }),
            1 => Ok(Term::Score),
            2 => Ok(Term::IouLastSeen { buffer: parameter }),
            3 => Ok(Term::Bbsi),
            _ => Err(PyValueError::new_err(format!(
                "unknown similarity term {kind}"
            ))),
        })
        .collect::<PyResult<_>>()?;
    Ok(Stage {
        dets: integer(dets, "stage dets")?,
        tracks: integer(tracks, "stage tracks")?,
        similarity,
        min_similarity,
        min_similarity_per_tenfold,
        prefer: prefer
            .into_iter()
            .map(|(per_radian, steps, min_shift)| {
                Ok(Direction {
                    per_radian,
                    steps: integer(steps, "Direction.steps")?,
                    min_shift,
                })
            })
            .collect::<PyResult<_>>()?,
    })
}

/// One tracking engine. It serves one stream, so a call made while another
/// thread is inside it raises `RuntimeError`.
#[pyclass(frozen, name = "_Engine", module = "tracky._core")]
pub struct PyEngine {
    stream: Mutex<Stream>,
    /// Frames per second, if frames are timed by counting them.
    fps: Option<f64>,
}

/// Everything that changes from frame to frame, behind one lock.
struct Stream {
    engine: Engine,
    /// Frames taken since the start or the last reset. Only used with `fps`.
    frame: u64,
}

impl PyEngine {
    /// Never blocks, so two threads cannot deadlock.
    fn lock(&self) -> PyResult<MutexGuard<'_, Stream>> {
        self.stream.try_lock().map_err(|error| {
            PyRuntimeError::new_err(match error {
                TryLockError::WouldBlock => {
                    "this tracker is already in use by another thread. Use one tracker per stream"
                }
                TryLockError::Poisoned(_) => {
                    "this tracker is unusable after an internal error. Create a new one"
                }
            })
        })
    }
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (*, strong, weak, new_track, strong_per_tenfold, new_track_per_tenfold,
        motion, replay_gaps, stages, confirm_hits, max_unseen_s, max_tracks, edge_margin,
        edge_unseen_s, same_class, include, drop_invalid, skip_bad_time, image_size=None,
        fps=None))]
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn new(
        strong: f32,
        weak: f32,
        new_track: f32,
        strong_per_tenfold: f32,
        new_track_per_tenfold: f32,
        motion: (i64, Vec<f32>),
        replay_gaps: bool,
        stages: Vec<StageTuple>,
        confirm_hits: i64,
        max_unseen_s: f64,
        max_tracks: i64,
        edge_margin: f64,
        edge_unseen_s: f64,
        same_class: bool,
        include: i64,
        drop_invalid: bool,
        skip_bad_time: bool,
        image_size: Option<(f64, f64)>,
        fps: Option<f64>,
    ) -> PyResult<Self> {
        let spec = Spec {
            scores: ScoreLevels {
                strong,
                weak,
                new_track,
                strong_per_tenfold,
                new_track_per_tenfold,
            },
            motion: self::motion(motion, replay_gaps)?,
            stages: stages.into_iter().map(stage).collect::<PyResult<_>>()?,
            lifecycle: Lifecycle {
                confirm_hits: integer(confirm_hits, "confirm_hits")?,
                max_unseen_s,
                max_tracks: integer(max_tracks, "max_tracks")?,
                edge_margin,
                edge_unseen_s,
            },
            same_class,
            image_size,
        };
        let options = Options {
            include: integer(include, "include")?,
            drop_invalid,
            skip_bad_time,
        };
        let plan = Plan::new(&spec).map_err(value_error)?;
        let engine = Engine::new(plan, options).map_err(value_error)?;
        Ok(Self {
            stream: Mutex::new(Stream { engine, frame: 0 }),
            fps,
        })
    }

    /// Track one frame of `[N, 6]` detections at `time` seconds, which must be
    /// given exactly if the engine has no `fps`. `camera` is the `[2, 3]` matrix from
    /// the previous call to this one, or None.
    #[pyo3(signature = (dets, time, camera=None))]
    fn update<'py>(
        &self,
        py: Python<'py>,
        dets: PyReadonlyArrayDyn<'py, f32>,
        time: Option<f64>,
        camera: Option<PyReadonlyArrayDyn<'py, f64>>,
    ) -> PyResult<OutputTuple<'py>> {
        let shape = dets.shape();
        if shape.len() != 2 || shape[1] != 6 {
            return Err(PyValueError::new_err(format!(
                "dets must have shape [N, 6], got {shape:?}"
            )));
        }
        // The engine reads rows in order from aligned memory. NumPy makes such
        // a copy of anything else. A Fortran-ordered array is "contiguous" but
        // not in row order.
        let copy;
        let dets = if dets.is_c_contiguous() && dets.data().is_aligned() {
            dets
        } else {
            copy = dets.call_method0("copy")?;
            copy.cast::<PyArrayDyn<f32>>()?.readonly()
        };

        let mut stream = self.lock()?;
        let Stream {
            engine,
            frame: count,
        } = &mut *stream;
        // Counted under the lock, so that every frame gets its own time.
        let time = match (time, self.fps) {
            (Some(time), None) => time,
            (None, Some(fps)) => *count as f64 / fps,
            (None, None) => {
                return Err(PyValueError::new_err(
                    "update() needs a timestamp in seconds, because this tracker has no fps. \
                     Pass timestamp=... or create it with Tracker(..., fps=...)",
                ));
            }
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "pass either fps to Tracker or timestamp to update(), not both",
                ));
            }
        };
        let size = engine.tracks().len() + dets.shape()[0];
        // The shape is checked by the engine, after the time, so a frame with a bad
        // time reports the time. Any memory layout is read in order.
        let (shape, values) = match &camera {
            None => (Vec::new(), Vec::new()),
            Some(matrix) => {
                let shape = matrix.shape().to_vec();
                let values = if shape == [2, 3] {
                    matrix.as_array().iter().copied().collect()
                } else {
                    Vec::new()
                };
                (shape, values)
            }
        };
        let input = camera.is_some().then_some(CameraInput {
            shape: &shape,
            values: &values,
        });
        let frame = engine
            .load(dets.as_slice()?, time, input)
            .map_err(value_error)?;
        *count += 1;
        // The array is read; other threads may now change it.
        drop(dets);
        let Some(frame) = frame else {
            return arrays(py, &Output::default());
        };
        let out = if size >= DETACH_FROM {
            py.detach(|| frame.run())
        } else {
            frame.run()
        };
        arrays(py, out)
    }

    /// Remove all tracks and forget the time. Ids and stats continue.
    fn reset(&self) -> PyResult<()> {
        let mut stream = self.lock()?;
        stream.engine.reset();
        stream.frame = 0;
        Ok(())
    }

    /// `(frames, skipped_frames, invalid_boxes, ignored_boxes, tracks_started,
    /// tracks_evicted, tracks_refused)`.
    fn stats(&self) -> PyResult<(u64, u64, u64, u64, u64, u64, u64)> {
        let s = self.lock()?.engine.stats();
        Ok((
            s.frames,
            s.skipped_frames,
            s.invalid_boxes,
            s.ignored_boxes,
            s.tracks_started,
            s.tracks_evicted,
            s.tracks_refused,
        ))
    }
}

/// New `NumPy` arrays that own a copy of the output.
fn arrays<'py>(py: Python<'py>, out: &Output) -> PyResult<OutputTuple<'py>> {
    let boxes = PyArray2::<f32>::zeros(py, [out.boxes.len(), 4], false);
    boxes
        .readwrite()
        .as_slice_mut()?
        .copy_from_slice(out.boxes.as_flattened());
    Ok((
        PyArray1::from_slice(py, &out.ids),
        boxes,
        PyArray1::from_slice(py, &out.scores),
        PyArray1::from_slice(py, &out.class_ids),
        PyArray1::from_slice(py, &out.det_index),
        PyArray1::from_slice(py, &out.states),
        PyArray1::from_slice(py, &out.age_s),
        PyArray1::from_slice(py, &out.unseen_s),
    ))
}
