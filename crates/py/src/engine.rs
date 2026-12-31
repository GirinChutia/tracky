//! The `_Engine` class: conversion between Python objects and `tracky-engine`.

use std::sync::{Mutex, MutexGuard, TryLockError};

use numpy::{
    PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use tracky_engine::{
    AppearanceBonus, AppearanceFloor, BoxesRef, CameraInput, ClassOverride, Confidence,
    ConstantVelocity, CustomDetections, CustomFactor, CustomPairs, CustomTracks, Direction,
    Embedder, EmbeddingInput, Engine, Error, Geometry, Lifecycle, Mahalanobis, Memory, Motion,
    Options, OrientedBoxesRef, Output, Plan, Reader, ScoreLevels, Shape, Spec, Stage, StateError,
    Term, Writer,
};

/// Detections plus tracks from which the engine runs without the interpreter
/// lock. Taking the lock back from a thread busy with Python takes about 5 ms
/// (the switch interval), which would turn a frame of a few microseconds into
/// milliseconds. From this size a frame takes about 0.1 ms or more, and it is
/// worth letting other threads run.
const DETACH_FROM: usize = 1000;
/// The same from the appearance work of a frame, counted as numbers: (tracks plus detections)
/// times the numbers per embedding. Copying and scaling the embeddings and mixing the memories
/// take about 0.4 ns per number, so 1 << 18 numbers take about 0.1 ms, as much as
/// `DETACH_FROM` boxes without appearance.
const DETACH_NUMBERS: usize = 1 << 18;
/// The appearance bonus compares every pair of a stage, counted as tracks times detections
/// times the numbers per embedding. A pair takes one dot product, about 0.07 ns per number,
/// so 1.5 million of them take about 0.1 ms.
const DETACH_PAIRS: usize = 1_500_000;

/// `(detection bits, track-state bits, [(term, parameter)], min_similarity,
/// min_similarity_per_tenfold, [(kind, a, b, c)])`. A term is an `IoU` `(0, buffer)`,
/// a `Score` `(1, 0)`, an `IoULastSeen` `(2, buffer)`, a `BBSI` `(3, 0)`, an
/// `Appearance` `(4, 0)` or a `HeightOverlap` `(5, 0)`. A preference is a `Direction`
/// `(0, per_radian, steps, min_shift)`, an `AppearanceFloor` `(1, max_distance,
/// min_iou, 0)`, an `AppearanceBonus` `(2, weight, boost, 0)`, a `Confidence`
/// `(3, weight, 0, 0)`, a `Shape` `(4, weight, 0, 0)` or a `Mahalanobis`
/// `(5, weight, 0, 0)`.
type StageTuple = (
    i64,
    i64,
    Vec<(i64, f32)>,
    f32,
    f32,
    Vec<(i64, f64, f64, f64)>,
);

type StagePreferences = (
    Vec<Direction>,
    Option<Confidence>,
    Option<Shape>,
    Option<Mahalanobis>,
    Option<AppearanceFloor>,
    Option<AppearanceBonus>,
);

/// `(class_id, strong, weak, new_track, confirm_hits, max_unseen_s, edge_unseen_s,
/// fade_s, fade_to, new_track_max_iou)`, with None where a field is not overridden.
type ClassTuple = (
    i32,
    Option<f32>,
    Option<f32>,
    Option<f32>,
    Option<i64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f32>,
    Option<f32>,
);

fn class_override(
    (
        class_id,
        strong,
        weak,
        new_track,
        confirm_hits,
        max_unseen_s,
        edge_unseen_s,
        fade_s,
        fade_to,
        new_track_max_iou,
    ): ClassTuple,
) -> PyResult<ClassOverride> {
    Ok(ClassOverride {
        class_id,
        strong,
        weak,
        new_track,
        confirm_hits: confirm_hits
            .map(|value| integer(value, "confirm_hits"))
            .transpose()?,
        max_unseen_s,
        edge_unseen_s,
        fade_s,
        fade_to,
        new_track_max_iou,
    })
}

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

fn state_error(error: StateError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn integer<T: TryFrom<i64>>(value: i64, name: &str) -> PyResult<T> {
    T::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("{name} is out of range, got {value}")))
}

/// A flag encoded as 0 or 1 in a motion parameter list.
fn flag(value: f32, name: &str) -> PyResult<bool> {
    if value.to_bits() == 0.0_f32.to_bits() {
        Ok(false)
    } else if value.to_bits() == 1.0_f32.to_bits() {
        Ok(true)
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be 0 or 1, got {value}"
        )))
    }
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
            noise_by_score: false,
            noise_score_scale: 2.5,
            noise_score_floor: 0.25,
            freeze_lost_size: false,
        }),
        (
            0,
            &[
                position,
                velocity,
                detection,
                start_position,
                start_velocity,
                by_score,
                score_scale,
                score_floor,
                freeze,
            ],
        ) => Motion::ConstantVelocity(ConstantVelocity {
            position_noise: position,
            velocity_noise: velocity,
            detection_noise: detection,
            start_position_noise: start_position,
            start_velocity_noise: start_velocity,
            replay_gaps,
            noise_by_score: flag(by_score, "noise_by_score")?,
            noise_score_scale: score_scale,
            noise_score_floor: score_floor,
            freeze_lost_size: flag(freeze, "freeze_lost_size")?,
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

/// Whole number of steps, as a count. The plan checks the range.
fn steps(value: f64, name: &str) -> PyResult<u32> {
    if !value.is_finite() || value.fract() != 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a whole number, got {value}"
        )));
    }
    Ok(value.clamp(0.0, 1e6) as u32)
}

/// The preferences of one stage, sorted by kind. At most one of each.
fn preferences(stage: usize, list: Vec<(i64, f64, f64, f64)>) -> PyResult<StagePreferences> {
    let (mut direction, mut confidence, mut shape, mut mahalanobis, mut floor, mut bonus) =
        (Vec::new(), None, None, None, None, None);
    for (kind, a, b, c) in list {
        let duplicate = |name: &str| {
            PyValueError::new_err(format!(
                "stages[{stage}].prefer may hold at most one {name}"
            ))
        };
        match kind {
            0 => direction.push(Direction {
                per_radian: a as f32,
                steps: steps(b, "Direction.steps")?,
                min_shift: c as f32,
            }),
            1 if floor.is_none() => {
                floor = Some(AppearanceFloor {
                    max_distance: a as f32,
                    min_iou: b as f32,
                });
            }
            2 if bonus.is_none() => {
                bonus = Some(AppearanceBonus {
                    weight: a as f32,
                    boost: b as f32,
                });
            }
            3 if confidence.is_none() => {
                confidence = Some(Confidence { weight: a as f32 });
            }
            4 if shape.is_none() => {
                shape = Some(Shape { weight: a as f32 });
            }
            5 if mahalanobis.is_none() => {
                mahalanobis = Some(Mahalanobis { weight: a as f32 });
            }
            1 => return Err(duplicate("AppearanceFloor")),
            2 => return Err(duplicate("AppearanceBonus")),
            3 => return Err(duplicate("Confidence")),
            4 => return Err(duplicate("Shape")),
            5 => return Err(duplicate("Mahalanobis")),
            _ => {
                return Err(PyValueError::new_err(format!("unknown preference {kind}")));
            }
        }
    }
    Ok((direction, confidence, shape, mahalanobis, floor, bonus))
}

fn stage(
    stage_index: usize,
    (dets, tracks, terms, min_similarity, min_similarity_per_tenfold, prefer): StageTuple,
) -> PyResult<Stage> {
    let similarity = terms
        .into_iter()
        .map(|(kind, parameter)| match kind {
            0 => Ok(Term::Iou { buffer: parameter }),
            1 => Ok(Term::Score),
            2 => Ok(Term::IouLastSeen { buffer: parameter }),
            3 => Ok(Term::Bbsi),
            4 => Ok(Term::Appearance),
            5 => Ok(Term::HeightOverlap),
            6 => {
                if !parameter.is_finite()
                    || parameter < 0.0
                    || parameter.fract() != 0.0
                    || parameter > 16_777_216.0
                {
                    return Err(PyValueError::new_err(format!(
                        "Custom similarity index must be a non-negative whole number, got \
                         {parameter}"
                    )));
                }
                Ok(Term::Custom {
                    index: parameter as usize,
                })
            }
            _ => Err(PyValueError::new_err(format!(
                "unknown similarity term {kind}"
            ))),
        })
        .collect::<PyResult<_>>()?;
    let (prefer, confidence, shape, mahalanobis, floor, bonus) = preferences(stage_index, prefer)?;
    Ok(Stage {
        dets: integer(dets, "stage dets")?,
        tracks: integer(tracks, "stage tracks")?,
        similarity,
        min_similarity,
        min_similarity_per_tenfold,
        prefer,
        confidence,
        floor,
        bonus,
        shape,
        mahalanobis,
    })
}

/// The tracks view passed to a Python custom similarity callback.
#[pyclass(frozen, name = "_CustomTracks", module = "tracky._core")]
struct PyCustomTracks {
    #[pyo3(get)]
    ids: Py<PyArray1<i64>>,
    #[pyo3(get)]
    boxes: Py<PyArray2<f32>>,
    #[pyo3(get)]
    scores: Py<PyArray1<f32>>,
    #[pyo3(get)]
    class_ids: Py<PyArray1<i32>>,
    #[pyo3(get)]
    states: Py<PyArray1<u8>>,
}

/// The detections view passed to a Python custom similarity callback.
#[pyclass(frozen, name = "_CustomDetections", module = "tracky._core")]
struct PyCustomDetections {
    #[pyo3(get)]
    boxes: Py<PyArray2<f32>>,
    #[pyo3(get)]
    scores: Py<PyArray1<f32>>,
    #[pyo3(get)]
    class_ids: Py<PyArray1<i32>>,
}

/// Boxes as a contiguous `[N, 4]` float32 array.
fn box_array<'py>(py: Python<'py>, boxes: BoxesRef<'_>) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let count = boxes.len();
    let array = PyArray2::<f32>::zeros(py, [count, 4], false);
    let mut writable = array.readwrite();
    let slice = writable.as_slice_mut()?;
    for i in 0..count {
        let row = &mut slice[i * 4..i * 4 + 4];
        row[0] = boxes.x1[i];
        row[1] = boxes.y1[i];
        row[2] = boxes.x2[i];
        row[3] = boxes.y2[i];
    }
    drop(writable);
    Ok(array)
}

/// Oriented boxes as a contiguous `[N, 5]` float32 array.
fn oriented_box_array<'py>(
    py: Python<'py>,
    boxes: OrientedBoxesRef<'_>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let count = boxes.len();
    let array = PyArray2::<f32>::zeros(py, [count, 5], false);
    let mut writable = array.readwrite();
    let slice = writable.as_slice_mut()?;
    for i in 0..count {
        let row = &mut slice[i * 5..i * 5 + 5];
        row[0] = boxes.cx[i];
        row[1] = boxes.cy[i];
        row[2] = boxes.w[i];
        row[3] = boxes.h[i];
        row[4] = boxes.angle[i];
    }
    drop(writable);
    Ok(array)
}

#[allow(clippy::large_types_passed_by_value)]
fn tracks_view(py: Python<'_>, tracks: CustomTracks<'_>) -> PyResult<Py<PyAny>> {
    let boxes = match tracks.oriented_boxes {
        Some(oriented) => oriented_box_array(py, oriented)?,
        None => box_array(py, tracks.boxes)?,
    };
    let value = PyCustomTracks {
        ids: PyArray1::from_slice(py, tracks.ids).unbind(),
        boxes: boxes.unbind(),
        scores: PyArray1::from_slice(py, tracks.scores).unbind(),
        class_ids: PyArray1::from_slice(py, tracks.class_ids).unbind(),
        states: PyArray1::from_slice(py, tracks.states).unbind(),
    };
    Ok(Py::new(py, value)?.into_any())
}

#[allow(clippy::large_types_passed_by_value)]
fn detections_view(py: Python<'_>, dets: CustomDetections<'_>) -> PyResult<Py<PyAny>> {
    let boxes = match dets.oriented_boxes {
        Some(oriented) => oriented_box_array(py, oriented)?,
        None => box_array(py, dets.boxes)?,
    };
    let value = PyCustomDetections {
        boxes: boxes.unbind(),
        scores: PyArray1::from_slice(py, dets.scores).unbind(),
        class_ids: PyArray1::from_slice(py, dets.class_ids).unbind(),
    };
    Ok(Py::new(py, value)?.into_any())
}

fn pairs_array<'py>(
    py: Python<'py>,
    pairs: CustomPairs<'_>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let mut flat = Vec::with_capacity(pairs.len() * 2);
    for (&row, &col) in pairs.tracks.iter().zip(pairs.dets) {
        let row = i32::try_from(row)
            .map_err(|_| PyValueError::new_err("custom pair track row is out of range"))?;
        let col = i32::try_from(col)
            .map_err(|_| PyValueError::new_err("custom pair detection column is out of range"))?;
        flat.push(row);
        flat.push(col);
    }
    PyArray1::from_vec(py, flat).reshape([pairs.len(), 2])
}

/// Adapter that calls a Python custom similarity callback.
struct PyCustomFactor<'py, 'a> {
    py: Python<'py>,
    callables: &'a [Py<PyAny>],
    error: Option<PyErr>,
}

impl PyCustomFactor<'_, '_> {
    #[allow(clippy::large_types_passed_by_value)]
    fn run(
        &self,
        stage: usize,
        factor_index: usize,
        tracks: CustomTracks<'_>,
        dets: CustomDetections<'_>,
        pairs: CustomPairs<'_>,
        out: &mut [f32],
    ) -> PyResult<()> {
        let Some(callable) = self.callables.get(factor_index) else {
            return Err(PyValueError::new_err(format!(
                "stages[{stage}] custom factor {factor_index} has no Python callable"
            )));
        };
        let tracks = tracks_view(self.py, tracks)?;
        let dets = detections_view(self.py, dets)?;
        let pairs = pairs_array(self.py, pairs)?;
        let result =
            callable
                .bind(self.py)
                .call1((tracks.bind(self.py), dets.bind(self.py), pairs))?;
        let numpy = self.py.import("numpy")?;
        let kwargs = PyDict::new(self.py);
        kwargs.set_item("dtype", numpy.getattr("float32")?)?;
        let array = numpy.getattr("asarray")?.call((result,), Some(&kwargs))?;
        let array = array.cast::<PyArrayDyn<f32>>().map_err(|_| {
            PyValueError::new_err(format!(
                "stages[{stage}] custom callback result must hold numbers"
            ))
        })?;
        let array = array.readonly();
        let shape = array.shape();
        if shape.len() != 1 || shape[0] != out.len() {
            return Err(PyValueError::new_err(format!(
                "stages[{stage}] custom callback must return a 1D array of length {}, got shape \
                 {shape:?}",
                out.len()
            )));
        }
        if let Ok(slice) = array.as_slice() {
            out.copy_from_slice(slice);
        } else {
            for (slot, value) in out.iter_mut().zip(array.as_array().iter()) {
                *slot = *value;
            }
        }
        Ok(())
    }
}

impl CustomFactor for PyCustomFactor<'_, '_> {
    #[allow(clippy::large_types_passed_by_value)]
    fn evaluate(
        &mut self,
        stage: usize,
        factor_index: usize,
        tracks: CustomTracks<'_>,
        dets: CustomDetections<'_>,
        pairs: CustomPairs<'_>,
        out: &mut [f32],
    ) -> Result<(), String> {
        if let Err(error) = self.run(stage, factor_index, tracks, dets, pairs, out) {
            let message = error.to_string();
            self.error = Some(error);
            return Err(message);
        }
        Ok(())
    }
}

/// Adapter that calls a Python embedder for the boxes a selective `ReID` needs.
struct PyEmbedder<'py, 'a> {
    py: Python<'py>,
    image: &'a Py<PyAny>,
    callable: &'a Py<PyAny>,
    error: Option<PyErr>,
}

impl PyEmbedder<'_, '_> {
    /// Call the Python embedder with `image` and `boxes` as a C-contiguous float32
    /// `[K, 4]` array, and copy its flat float32 output into `out`.
    fn run(&self, boxes: &[[f32; 4]], out: &mut Vec<f32>) -> PyResult<usize> {
        let array = PyArray2::<f32>::zeros(self.py, [boxes.len(), 4], false);
        {
            let mut writable = array.readwrite();
            let slice = writable.as_slice_mut()?;
            for (i, b) in boxes.iter().enumerate() {
                slice[i * 4..i * 4 + 4].copy_from_slice(b);
            }
        }
        let result = self
            .callable
            .bind(self.py)
            .call1((self.image.bind(self.py), array))?;
        let numpy = self.py.import("numpy")?;
        let kwargs = PyDict::new(self.py);
        kwargs.set_item("dtype", numpy.getattr("float32")?)?;
        let array = numpy.getattr("asarray")?.call((result,), Some(&kwargs))?;
        let array = array
            .cast::<PyArrayDyn<f32>>()
            .map_err(|_| PyValueError::new_err("embedder must return a 2D array of numbers"))?;
        let array = array.readonly();
        let shape = array.shape();
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "embedder must return [K, D], got shape {shape:?}"
            )));
        }
        out.clear();
        if let Ok(slice) = array.as_slice() {
            out.extend_from_slice(slice);
        } else {
            for row in array.as_array().rows() {
                for &value in row {
                    out.push(value);
                }
            }
        }
        Ok(shape[1])
    }
}

impl Embedder for PyEmbedder<'_, '_> {
    fn embed(&mut self, boxes: &[[f32; 4]], out: &mut Vec<f32>) -> Result<usize, String> {
        match self.run(boxes, out) {
            Ok(width) => Ok(width),
            Err(error) => {
                let message = error.to_string();
                self.error = Some(error);
                Err(message)
            }
        }
    }
}

/// The appearance memory from its Python tuple: `(keep, by_score)` or
/// `(keep, by_score, refresh_s)`. The short form keeps the default `refresh_s` of 1.0.
fn parse_appearance(py: Python<'_>, value: Option<Py<PyAny>>) -> PyResult<Option<Memory>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let value = value.bind(py);
    if let Ok((keep, by_score, refresh_s)) = value.extract::<(f32, bool, f64)>() {
        return Ok(Some(Memory {
            keep,
            by_score,
            refresh_s,
        }));
    }
    if let Ok((keep, by_score)) = value.extract::<(f32, bool)>() {
        return Ok(Some(Memory {
            keep,
            by_score,
            refresh_s: 1.0,
        }));
    }
    Err(PyValueError::new_err(
        "appearance must be (keep, by_score) or (keep, by_score, refresh_s)",
    ))
}

struct Built {
    spec: Spec,
    options: Options,
    all_pairs: bool,
    has_custom: bool,
}

/// Build the checked plan inputs from the arguments of `_Engine` and `_reconfigure`.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn build(
    strong: f32,
    weak: f32,
    new_track: f32,
    strong_per_tenfold: f32,
    new_track_per_tenfold: f32,
    geometry: i64,
    motion: (i64, Vec<f32>),
    replay_gaps: bool,
    stages: Vec<StageTuple>,
    confirm_hits: i64,
    max_unseen_s: f64,
    new_track_max_iou: f32,
    max_tracks: i64,
    edge_margin: f64,
    edge_unseen_s: f64,
    fade_s: f64,
    fade_to: f32,
    reentry_unseen_s: f64,
    reentry_margin: f64,
    reentry_min_pan: f32,
    reentry_pan_tau_s: f32,
    same_class: bool,
    include: i64,
    drop_invalid: bool,
    skip_bad_time: bool,
    image_size: Option<(f64, f64)>,
    appearance: Option<Memory>,
    per_class: Vec<ClassTuple>,
    class_groups: Vec<Vec<i32>>,
) -> PyResult<Built> {
    // Kind 2 of a preference is the appearance bonus, and term 4 is Appearance.
    let all_pairs = stages.iter().any(|stage| {
        stage.2.iter().any(|&(kind, _)| kind == 4) || stage.5.iter().any(|&(kind, ..)| kind == 2)
    });
    let has_custom = stages
        .iter()
        .any(|stage| stage.2.iter().any(|&(kind, _)| kind == 6));
    let geometry = match geometry {
        0 => Geometry::AxisAligned,
        1 => Geometry::Oriented,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown geometry {other}, expected 0 (axis_aligned) or 1 (oriented)"
            )));
        }
    };
    let spec = Spec {
        scores: ScoreLevels {
            strong,
            weak,
            new_track,
            strong_per_tenfold,
            new_track_per_tenfold,
        },
        geometry,
        motion: self::motion(motion, replay_gaps)?,
        stages: stages
            .into_iter()
            .enumerate()
            .map(|(i, s)| stage(i, s))
            .collect::<PyResult<_>>()?,
        lifecycle: Lifecycle {
            confirm_hits: integer(confirm_hits, "confirm_hits")?,
            max_unseen_s,
            new_track_max_iou,
            max_tracks: integer(max_tracks, "max_tracks")?,
            edge_margin,
            edge_unseen_s,
            fade_s,
            fade_to,
            reentry_unseen_s,
            reentry_margin,
            reentry_min_pan,
            reentry_pan_tau_s,
        },
        same_class,
        image_size,
        memory: appearance,
        per_class: per_class
            .into_iter()
            .map(class_override)
            .collect::<PyResult<_>>()?,
        class_groups,
    };
    let options = Options {
        include: integer(include, "include")?,
        drop_invalid,
        skip_bad_time,
    };
    Ok(Built {
        spec,
        options,
        all_pairs,
        has_custom,
    })
}

/// A track id and its appearance memory, if it has one.
#[cfg(feature = "testing")]
type MemoryRow<'py> = (i64, Option<Bound<'py, PyArray1<f32>>>);

/// Frames, skipped, invalid, ignored, started, evicted, refused, embedder calls,
/// embedded boxes.
type StatsTuple = (u64, u64, u64, u64, u64, u64, u64, u64, u64);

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
    /// The encoded JSON metadata saved with the state.
    meta: Vec<u8>,
    /// Whether a stage compares every pair of tracks and detections: the appearance
    /// bonus and an `Appearance` stage do.
    all_pairs: bool,
    /// Whether any stage has a Python custom similarity factor.
    has_custom: bool,
    /// Python callables for the plan's custom similarity factors.
    custom: Vec<Py<PyAny>>,
    /// The `Debug` form of the plan's `Spec`, for the Python tests.
    #[cfg(feature = "testing")]
    spec: String,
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

#[cfg(feature = "testing")]
impl PyEngine {
    /// An engine for `spec` with default options and no `fps`, without a
    /// conversion from Python values.
    pub(crate) fn from_spec(spec: &Spec) -> PyResult<Self> {
        let plan = Plan::new(spec).map_err(value_error)?;
        let engine = Engine::new(plan, Options::default()).map_err(value_error)?;
        Ok(Self {
            stream: Mutex::new(Stream {
                engine,
                frame: 0,
                meta: Vec::new(),
                all_pairs: false,
                has_custom: false,
                custom: Vec::new(),
                spec: format!("{spec:?}"),
            }),
            fps: None,
        })
    }
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (*, strong, weak, new_track, strong_per_tenfold, new_track_per_tenfold,
        geometry=0, motion, replay_gaps, stages, confirm_hits, max_unseen_s, new_track_max_iou,
        max_tracks, edge_margin, edge_unseen_s, fade_s, fade_to, reentry_unseen_s=0.0,
        reentry_margin=0.0, reentry_min_pan=0.35, reentry_pan_tau_s=3.0, same_class, include,
        drop_invalid, skip_bad_time, image_size=None, fps=None, appearance=None,
        per_class=Vec::new(), class_groups=Vec::new(), meta=None, custom=Vec::new()))]
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn new(
        py: Python<'_>,
        strong: f32,
        weak: f32,
        new_track: f32,
        strong_per_tenfold: f32,
        new_track_per_tenfold: f32,
        geometry: i64,
        motion: (i64, Vec<f32>),
        replay_gaps: bool,
        stages: Vec<StageTuple>,
        confirm_hits: i64,
        max_unseen_s: f64,
        new_track_max_iou: f32,
        max_tracks: i64,
        edge_margin: f64,
        edge_unseen_s: f64,
        fade_s: f64,
        fade_to: f32,
        reentry_unseen_s: f64,
        reentry_margin: f64,
        reentry_min_pan: f32,
        reentry_pan_tau_s: f32,
        same_class: bool,
        include: i64,
        drop_invalid: bool,
        skip_bad_time: bool,
        image_size: Option<(f64, f64)>,
        fps: Option<f64>,
        appearance: Option<Py<PyAny>>,
        per_class: Vec<ClassTuple>,
        class_groups: Vec<Vec<i32>>,
        meta: Option<Vec<u8>>,
        custom: Vec<Py<PyAny>>,
    ) -> PyResult<Self> {
        let appearance = parse_appearance(py, appearance)?;
        let Built {
            spec,
            options,
            all_pairs,
            has_custom,
        } = build(
            strong,
            weak,
            new_track,
            strong_per_tenfold,
            new_track_per_tenfold,
            geometry,
            motion,
            replay_gaps,
            stages,
            confirm_hits,
            max_unseen_s,
            new_track_max_iou,
            max_tracks,
            edge_margin,
            edge_unseen_s,
            fade_s,
            fade_to,
            reentry_unseen_s,
            reentry_margin,
            reentry_min_pan,
            reentry_pan_tau_s,
            same_class,
            include,
            drop_invalid,
            skip_bad_time,
            image_size,
            appearance,
            per_class,
            class_groups,
        )?;
        let plan = Plan::new(&spec).map_err(value_error)?;
        let engine = Engine::new(plan, options).map_err(value_error)?;
        Ok(Self {
            stream: Mutex::new(Stream {
                engine,
                frame: 0,
                meta: meta.unwrap_or_default(),
                all_pairs,
                has_custom,
                custom,
                #[cfg(feature = "testing")]
                spec: format!("{spec:?}"),
            }),
            fps,
        })
    }

    /// Replace the live engine's plan, options and metadata, keeping the tracks.
    #[pyo3(signature = (*, strong, weak, new_track, strong_per_tenfold, new_track_per_tenfold,
        geometry=0, motion, replay_gaps, stages, confirm_hits, max_unseen_s, new_track_max_iou,
        max_tracks, edge_margin, edge_unseen_s, fade_s, fade_to, reentry_unseen_s=0.0,
        reentry_margin=0.0, reentry_min_pan=0.35, reentry_pan_tau_s=3.0, same_class, include,
        drop_invalid, skip_bad_time, image_size=None, appearance=None, per_class=Vec::new(),
        class_groups=Vec::new(), meta, custom=Vec::new()))]
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn _reconfigure(
        &self,
        py: Python<'_>,
        strong: f32,
        weak: f32,
        new_track: f32,
        strong_per_tenfold: f32,
        new_track_per_tenfold: f32,
        geometry: i64,
        motion: (i64, Vec<f32>),
        replay_gaps: bool,
        stages: Vec<StageTuple>,
        confirm_hits: i64,
        max_unseen_s: f64,
        new_track_max_iou: f32,
        max_tracks: i64,
        edge_margin: f64,
        edge_unseen_s: f64,
        fade_s: f64,
        fade_to: f32,
        reentry_unseen_s: f64,
        reentry_margin: f64,
        reentry_min_pan: f32,
        reentry_pan_tau_s: f32,
        same_class: bool,
        include: i64,
        drop_invalid: bool,
        skip_bad_time: bool,
        image_size: Option<(f64, f64)>,
        appearance: Option<Py<PyAny>>,
        per_class: Vec<ClassTuple>,
        class_groups: Vec<Vec<i32>>,
        meta: Vec<u8>,
        custom: Vec<Py<PyAny>>,
    ) -> PyResult<()> {
        let appearance = parse_appearance(py, appearance)?;
        let Built {
            spec,
            options,
            all_pairs,
            has_custom,
        } = build(
            strong,
            weak,
            new_track,
            strong_per_tenfold,
            new_track_per_tenfold,
            geometry,
            motion,
            replay_gaps,
            stages,
            confirm_hits,
            max_unseen_s,
            new_track_max_iou,
            max_tracks,
            edge_margin,
            edge_unseen_s,
            fade_s,
            fade_to,
            reentry_unseen_s,
            reentry_margin,
            reentry_min_pan,
            reentry_pan_tau_s,
            same_class,
            include,
            drop_invalid,
            skip_bad_time,
            image_size,
            appearance,
            per_class,
            class_groups,
        )?;
        let mut stream = self.lock()?;
        stream
            .engine
            .reconfigure(&spec, options)
            .map_err(value_error)?;
        stream.meta = meta;
        stream.all_pairs = all_pairs;
        stream.has_custom = has_custom;
        stream.custom = custom;
        #[cfg(feature = "testing")]
        {
            stream.spec = format!("{spec:?}");
        }
        Ok(())
    }

    /// Track one frame of `[N, 6]` detections at `time` seconds, which must be
    /// given exactly if the engine has no `fps`. `camera` is the `[2, 3]` matrix from
    /// the previous call to this one, or None. `embeddings` is `[N, D]`, or None.
    #[pyo3(signature = (dets, time, camera=None, embeddings=None))]
    #[allow(clippy::too_many_lines)] // The fast path stays inline.
    fn update<'py>(
        &self,
        py: Python<'py>,
        dets: PyReadonlyArrayDyn<'py, f32>,
        time: Option<f64>,
        camera: Option<PyReadonlyArrayDyn<'py, f64>>,
        embeddings: Option<PyReadonlyArrayDyn<'py, f32>>,
    ) -> PyResult<OutputTuple<'py>> {
        let shape = dets.shape();
        if shape.len() != 2 || !matches!(shape[1], 6 | 7) {
            return Err(PyValueError::new_err(format!(
                "dets must have shape [N, 6] or [N, 7], got {shape:?}"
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
            meta: _,
            all_pairs,
            has_custom,
            custom,
            ..
        } = &mut *stream;
        let oriented = engine.geometry() == Geometry::Oriented;
        let expected = if oriented { 7 } else { 6 };
        if dets.shape()[1] != expected {
            return Err(PyValueError::new_err(format!(
                "dets must have shape [N, {expected}], got {:?}",
                dets.shape()
            )));
        }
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
        let dets_count = dets.shape()[0];
        let tracks = engine.tracks().len();
        let size = tracks + dets_count;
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
        // Same as the detections: rows in order, in aligned memory.
        let copied;
        let embeddings = match &embeddings {
            Some(array) if !(array.is_c_contiguous() && array.data().is_aligned()) => {
                copied = array
                    .call_method0("copy")?
                    .cast::<PyArrayDyn<f32>>()?
                    .readonly();
                Some(&copied)
            }
            other => other.as_ref(),
        };
        let embedding_input = match embeddings {
            None => None,
            Some(array) => {
                let shape = array.shape();
                if shape.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "embeddings must be [N, D], got shape {shape:?}"
                    )));
                }
                Some(EmbeddingInput {
                    dim: shape[1],
                    values: array.as_slice()?,
                })
            }
        };
        // The numbers per embedding, for the work of the frame.
        let width = embedding_input.map_or(0, |input| input.dim);
        let frame = engine
            .load(dets.as_slice()?, time, input, embedding_input)
            .map_err(value_error)?;
        // The array is read; other threads may now change it.
        drop(dets);
        let Some(frame) = frame else {
            *count += 1;
            return arrays(py, &Output::default(), oriented);
        };
        if *has_custom {
            // A Python callback needs the interpreter lock held.
            let mut adapter = PyCustomFactor {
                py,
                callables: custom.as_slice(),
                error: None,
            };
            let out = match frame.run_with_custom(Some(&mut adapter)) {
                Ok(out) => out,
                Err(error) => {
                    return Err(adapter.error.take().unwrap_or_else(|| value_error(error)));
                }
            };
            *count += 1;
            return arrays(py, out, oriented);
        }
        // The lock is kept for small frames, where taking it back from another thread would
        // cost more than the frame. Large appearance work releases it too.
        let detach = size >= DETACH_FROM
            || size.saturating_mul(width) >= DETACH_NUMBERS
            || (*all_pairs
                && tracks.saturating_mul(dets_count).saturating_mul(width) >= DETACH_PAIRS);
        let out = if detach {
            py.detach(|| frame.run())
        } else {
            frame.run()
        };
        *count += 1;
        arrays(py, out, oriented)
    }

    /// Track one frame with selective `ReID`: only the detections the engine needs are
    /// passed to `embedder` as boxes `[K, 4]`. `image` is handed back to the embedder
    /// unchanged.
    #[pyo3(signature = (dets, time, camera=None, image=None, embedder=None))]
    #[allow(clippy::too_many_lines)]
    fn update_with_embedder<'py>(
        &self,
        py: Python<'py>,
        dets: PyReadonlyArrayDyn<'py, f32>,
        time: Option<f64>,
        camera: Option<PyReadonlyArrayDyn<'py, f64>>,
        image: Option<Py<PyAny>>,
        embedder: Option<Py<PyAny>>,
    ) -> PyResult<OutputTuple<'py>> {
        let shape = dets.shape();
        if shape.len() != 2 || !matches!(shape[1], 6 | 7) {
            return Err(PyValueError::new_err(format!(
                "dets must have shape [N, 6] or [N, 7], got {shape:?}"
            )));
        }
        let copy;
        let dets = if dets.is_c_contiguous() && dets.data().is_aligned() {
            dets
        } else {
            copy = dets.call_method0("copy")?;
            copy.cast::<PyArrayDyn<f32>>()?.readonly()
        };
        let Some((image, embedder)) = image.zip(embedder) else {
            return Err(PyValueError::new_err(
                "update_with_embedder needs both image and embedder",
            ));
        };

        let mut stream = self.lock()?;
        let Stream {
            engine,
            frame: count,
            ..
        } = &mut *stream;
        let oriented = engine.geometry() == Geometry::Oriented;
        let expected = if oriented { 7 } else { 6 };
        if dets.shape()[1] != expected {
            return Err(PyValueError::new_err(format!(
                "dets must have shape [N, {expected}], got {:?}",
                dets.shape()
            )));
        }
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
        let mut adapter = PyEmbedder {
            py,
            image: &image,
            callable: &embedder,
            error: None,
        };
        let out = match engine.update_with_embedder(dets.as_slice()?, time, input, &mut adapter) {
            Ok(out) => out,
            Err(error) => {
                return Err(adapter.error.take().unwrap_or_else(|| value_error(error)));
            }
        };
        drop(dets);
        *count += 1;
        arrays(py, out, oriented)
    }

    /// The `Spec` the engine was built from, for the Python tests only.
    #[cfg(feature = "testing")]
    fn _testing_spec(&self) -> PyResult<String> {
        Ok(self.lock()?.spec.clone())
    }

    /// Remove all tracks and forget the time. Ids and stats continue.
    fn reset(&self) -> PyResult<()> {
        let mut stream = self.lock()?;
        stream.engine.reset();
        stream.frame = 0;
        Ok(())
    }

    /// The appearance memory of each track in row order, for the Python tests only:
    /// `(id, vector)`, with `None` for a track that has none.
    #[cfg(feature = "testing")]
    fn _memory<'py>(&self, py: Python<'py>) -> PyResult<Vec<MemoryRow<'py>>> {
        let stream = self.lock()?;
        let tracks = stream.engine.tracks();
        let memory = tracks.appearance();
        Ok((0..tracks.len())
            .map(|row| {
                let vector = memory.row(row).map(|v| PyArray1::from_slice(py, v));
                (tracks.id()[row], vector)
            })
            .collect())
    }

    /// The last embedded time of each track in row order, for the Python tests only.
    #[cfg(feature = "testing")]
    fn _last_embedded(&self) -> PyResult<Vec<f64>> {
        let stream = self.lock()?;
        Ok(stream.engine.tracks().last_embedded().to_vec())
    }

    /// The away flag of each track in row order, for the Python tests only.
    #[cfg(feature = "testing")]
    fn _away(&self) -> PyResult<Vec<u8>> {
        let stream = self.lock()?;
        Ok(stream.engine.tracks().away().to_vec())
    }

    /// The smoothed camera pan speed, for the Python tests only.
    #[cfg(feature = "testing")]
    fn _pan(&self) -> PyResult<f32> {
        let stream = self.lock()?;
        Ok(stream.engine.pan())
    }

    /// `(frames, skipped_frames, invalid_boxes, ignored_boxes, tracks_started,
    /// tracks_evicted, tracks_refused, embedder_calls, embedded_boxes)`.
    fn stats(&self) -> PyResult<StatsTuple> {
        let s = self.lock()?.engine.stats();
        Ok((
            s.frames,
            s.skipped_frames,
            s.invalid_boxes,
            s.ignored_boxes,
            s.tracks_started,
            s.tracks_evicted,
            s.tracks_refused,
            s.embedder_calls,
            s.embedded_boxes,
        ))
    }

    /// The encoded metadata and native state bytes, read under one lock.
    ///
    /// Returns `(meta, state)`, where `state` also holds the stream's frame count.
    fn _save_state<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let stream = self.lock()?;
        let mut writer = Writer::new();
        stream.engine.encode_state(&mut writer);
        writer.u64(stream.frame);
        let state = writer.into_bytes();
        let meta = stream.meta.clone();
        Ok((PyBytes::new(py, &meta), PyBytes::new(py, &state)))
    }

    /// Restore the native state bytes into this engine.
    fn _restore_state(&self, state: Vec<u8>) -> PyResult<()> {
        let mut stream = self.lock()?;
        let mut reader = Reader::new(&state);
        stream
            .engine
            .restore_state(&mut reader)
            .map_err(state_error)?;
        let frame = reader.u64().map_err(state_error)?;
        reader.finish().map_err(state_error)?;
        stream.frame = frame;
        Ok(())
    }
}

/// New `NumPy` arrays that own a copy of the output.
fn arrays<'py>(py: Python<'py>, out: &Output, oriented: bool) -> PyResult<OutputTuple<'py>> {
    let boxes = if oriented {
        let array = PyArray2::<f32>::zeros(py, [out.oriented_boxes.len(), 5], false);
        array
            .readwrite()
            .as_slice_mut()?
            .copy_from_slice(out.oriented_boxes.as_flattened());
        array
    } else {
        let array = PyArray2::<f32>::zeros(py, [out.boxes.len(), 4], false);
        array
            .readwrite()
            .as_slice_mut()?
            .copy_from_slice(out.boxes.as_flattened());
        array
    };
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
