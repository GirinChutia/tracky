//! Direct access to core routines for the Python tests. Built only with the
//! `testing` feature, never into a released wheel.

use numpy::ndarray::{Array1, Array2, Array4};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tracky_camera::corners::Corners;
use tracky_camera::fit::least_squares;
use tracky_camera::pyramid::{Image, Plane, downsample, gradients, shrink};
use tracky_core::assignment::Assigner;
use tracky_core::boxes::Boxes;
use tracky_core::candidates::Candidates;
use tracky_core::filter::Noise;
use tracky_core::overlap::{Gating, OverlapScratch, iou_candidates};
use tracky_core::tracks::Tracks;
use tracky_engine::{Spec, presets};

use crate::array::safe_array;
use crate::engine::PyEngine;

fn require(ok: bool, message: &str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(message.to_owned()))
    }
}

fn boxes(array: PyReadonlyArray2<'_, f32>) -> PyResult<Boxes> {
    require(array.shape()[1] == 4, "boxes must have shape [N, 4]")?;
    let array = safe_array(array)?;
    let mut out = Boxes::default();
    for row in array.as_array().rows() {
        let b = [row[0], row[1], row[2], row[3]];
        require(
            b.iter().all(|v| v.is_finite()) && b[2] > b[0] && b[3] > b[1],
            "boxes must be finite with positive size",
        )?;
        out.push(b);
    }
    Ok(out)
}

/// An engine on the Rust `presets::tracky()`, with `image_size` set on it.
#[pyfunction]
#[pyo3(signature = (image_size=None))]
pub fn _testing_tracky(image_size: Option<(f64, f64)>) -> PyResult<PyEngine> {
    PyEngine::from_spec(&Spec {
        image_size,
        ..presets::tracky()
    })
}

type CandidateArrays<'py> = (
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<f32>>,
);

/// `iou_candidates` on boxes `[N, 4]` and `[M, 4]`. Returns
/// `(row_start, col, gain)`. `gating` is `auto`, `all_pairs` or `sorted`.
#[pyfunction]
pub fn _testing_overlap<'py>(
    py: Python<'py>,
    tracks: PyReadonlyArray2<'py, f32>,
    dets: PyReadonlyArray2<'py, f32>,
    min_iou: f32,
    buffer: f32,
    gating: &str,
) -> PyResult<CandidateArrays<'py>> {
    require((0.0..1.0).contains(&min_iou), "min_iou must be in [0, 1)")?;
    require(buffer >= 0.0 && buffer.is_finite(), "buffer must be >= 0")?;
    let gating = match gating {
        "auto" => Gating::Auto,
        "all_pairs" => Gating::AllPairs,
        "sorted" => Gating::Sorted,
        _ => return Err(PyValueError::new_err("unknown gating")),
    };
    let (tracks, dets) = (boxes(tracks)?, boxes(dets)?);
    let mut out = Candidates::default();
    iou_candidates(
        tracks.as_ref(),
        dets.as_ref(),
        min_iou,
        buffer,
        gating,
        &mut OverlapScratch::default(),
        &mut out,
    );
    Ok((
        PyArray1::from_vec(py, out.row_start),
        PyArray1::from_vec(py, out.col),
        PyArray1::from_vec(py, out.gain),
    ))
}

/// `Assigner::solve` on candidate arrays. Returns pairs `[K, 2]`.
#[pyfunction]
pub fn _testing_assign<'py>(
    py: Python<'py>,
    row_start: PyReadonlyArray1<'py, u32>,
    col: PyReadonlyArray1<'py, u32>,
    gain: PyReadonlyArray1<'py, f32>,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let row_start = safe_array(row_start)?;
    let col = safe_array(col)?;
    let gain = safe_array(gain)?;
    let c = Candidates {
        row_start: row_start.as_array().to_vec(),
        col: col.as_array().to_vec(),
        gain: gain.as_array().to_vec(),
        cols,
    };
    require(c.col.len() == c.gain.len(), "col and gain differ in length")?;
    require(
        c.row_start.first() == Some(&0)
            && c.row_start.last().map(|&n| n as usize) == Some(c.col.len())
            && c.row_start.windows(2).all(|w| w[0] <= w[1]),
        "row_start must ascend from 0 to len(col)",
    )?;
    require(
        c.row_start.windows(2).all(|w| {
            let row = &c.col[w[0] as usize..w[1] as usize];
            row.windows(2).all(|p| p[0] < p[1]) && row.iter().all(|&j| (j as usize) < cols)
        }),
        "columns must be below cols and ascend within a row",
    )?;
    require(c.gain.iter().all(|g| g.is_finite()), "gains must be finite")?;

    let mut pairs = Vec::new();
    Assigner::default().solve(&c, &mut pairs);
    let flat = pairs.iter().flat_map(|&(r, j)| [r, j]).collect();
    let out = Array2::from_shape_vec((pairs.len(), 2), flat).expect("two values per pair");
    Ok(out.into_pyarray(py))
}

/// Run [`Tracks`] over a given sequence of steps.
///
/// `initial [N, 4]` holds the first box of each track. `noise` is
/// `[q_pos, q_vel, r, var_pos, var_vel]`. Step `s` predicts by `dt[s]`, then
/// corrects the tracks with `matched[s, i] != 0` using box `measured[s, i]` and
/// `r_scale[s, i]`. Returns `[S + 1, N, 4, 5]`: the state before the first step
/// and after each one, for `cx, cy, w, h`, as `pos, vel, p_pp, p_pv, p_vv`.
#[pyfunction]
pub fn _testing_filter<'py>(
    py: Python<'py>,
    initial: PyReadonlyArray2<'py, f32>,
    noise: PyReadonlyArray1<'py, f32>,
    dt: PyReadonlyArray1<'py, f32>,
    measured: PyReadonlyArray3<'py, f32>,
    matched: PyReadonlyArray2<'py, u8>,
    r_scale: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let initial = boxes(initial)?;
    let n = initial.x1.len();
    let steps = dt.len();
    require(n > 0, "at least one track is needed")?;
    require(noise.len() == 5, "noise must have 5 values")?;
    require(
        measured.shape() == [steps, n, 4]
            && matched.shape() == [steps, n]
            && r_scale.shape() == [steps, n],
        "measured must be [S, N, 4], matched and r_scale [S, N]",
    )?;
    let noise_array = safe_array(noise)?;
    let noise = noise_array.as_array();
    let noise = Noise {
        q_pos: noise[0],
        q_vel: noise[1],
        r: noise[2],
        var_pos: noise[3],
        var_vel: noise[4],
    };
    let measured_array = safe_array(measured)?;
    let matched_array = safe_array(matched)?;
    let dt_array = safe_array(dt)?;
    let r_scale_array = safe_array(r_scale)?;
    let (measured, matched) = (measured_array.as_array(), matched_array.as_array());
    let (dt, r_scale) = (dt_array.as_array(), r_scale_array.as_array());
    require(
        dt.iter().all(|&d| d >= 0.0 && d.is_finite()),
        "dt must be >= 0",
    )?;
    require(r_scale.iter().all(|&r| r > 0.0), "r_scale must be positive")?;

    let mut tracks = Tracks::new(n);
    for i in 0..n {
        let b = [initial.x1[i], initial.y1[i], initial.x2[i], initial.y2[i]];
        tracks
            .add(b, 1.0, 0, -1, 0.0, noise)
            .expect("capacity is n");
    }
    let mut out = Array4::zeros((steps + 1, n, 4, 5));
    let record = |tracks: &Tracks, s: usize, out: &mut Array4<f32>| {
        for (k, c) in [tracks.cx(), tracks.cy(), tracks.w(), tracks.h()]
            .into_iter()
            .enumerate()
        {
            for (f, values) in [&c.pos, &c.vel, &c.p_pp, &c.p_pv, &c.p_vv]
                .into_iter()
                .enumerate()
            {
                for (i, &v) in values.iter().enumerate() {
                    out[[s, i, k, f]] = v;
                }
            }
        }
    };
    record(&tracks, 0, &mut out);
    for s in 0..steps {
        tracks.predict(dt[s], noise);
        let (mut rows, mut dets, mut scales) = (Vec::new(), Boxes::default(), Vec::new());
        for i in 0..n {
            if matched[[s, i]] != 0 {
                let b = [0, 1, 2, 3].map(|k| measured[[s, i, k]]);
                require(
                    b.iter().all(|v| v.is_finite()) && b[2] > b[0] && b[3] > b[1],
                    "measured boxes must be finite with positive size",
                )?;
                rows.push(i as u32);
                dets.push(b);
                scales.push(r_scale[[s, i]]);
            }
        }
        let cols: Vec<u32> = (0..rows.len() as u32).collect();
        tracks.correct(&rows, dets.as_ref(), &cols, &scales, noise);
        record(&tracks, s + 1, &mut out);
    }
    Ok(out.into_pyarray(py))
}

/// `shrink` of an image `[H, W]` or `[H, W, 3]` of `uint8` by a whole `factor`,
/// as float32 grey levels `[h, w]`.
#[pyfunction]
pub fn _testing_shrink<'py>(
    py: Python<'py>,
    image: PyReadonlyArrayDyn<'py, u8>,
    factor: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    require(factor >= 1, "factor must be at least 1")?;
    let (height, width, channels) = match *image.shape() {
        [h, w] => (h, w, 1),
        [h, w, c] => (h, w, c),
        _ => return Err(PyValueError::new_err("image must be [H, W] or [H, W, 3]")),
    };
    let image = safe_array(image)?;
    let data: Vec<u8> = image.as_array().iter().copied().collect();
    let mut out = Plane::default();
    let mut column = Vec::new();
    let view = Image {
        data: &data,
        height,
        width,
        channels,
    };
    shrink(view, factor, &mut out, &mut column);
    Ok(plane_array(py, &out))
}

/// One `downsample` of a float32 plane `[h, w]`, giving `[h // 2, w // 2]`.
#[pyfunction]
pub fn _testing_downsample<'py>(
    py: Python<'py>,
    plane: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let src = plane_from(plane)?;
    let mut out = Plane::default();
    let mut row = Vec::new();
    downsample(&src, &mut out, &mut row);
    Ok(plane_array(py, &out))
}

/// The corner score of every pixel at least `border` from the edge of a float32
/// plane `[h, w]`, zero elsewhere.
#[pyfunction]
pub fn _testing_corner_scores<'py>(
    py: Python<'py>,
    plane: PyReadonlyArray2<'py, f32>,
    border: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let mut src = plane_from(plane)?;
    gradients(&mut src);
    let (h, w) = (src.height(), src.width());
    let scores = Corners::default().scores(&src, border).to_vec();
    Ok(Array2::from_shape_vec((h, w), scores)
        .expect("one score per pixel")
        .into_pyarray(py))
}

/// `least_squares` of pairs `[N, 4]` (start x, start y, end x, end y): `[a, b, tx,
/// ty]`. Raises `ValueError` where the fit is degenerate.
#[pyfunction]
pub fn _testing_least_squares<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    require(pairs.shape()[1] == 4, "pairs must have shape [N, 4]")?;
    let pairs = safe_array(pairs)?;
    let rows: Vec<[f64; 4]> = pairs
        .as_array()
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2], r[3]])
        .collect();
    let model = least_squares(&rows).ok_or_else(|| PyValueError::new_err("degenerate pairs"))?;
    Ok(Array1::from(vec![model.a, model.b, model.tx, model.ty]).into_pyarray(py))
}

fn plane_from(array: PyReadonlyArray2<'_, f32>) -> PyResult<Plane> {
    let (h, w) = (array.shape()[0], array.shape()[1]);
    let array = safe_array(array)?;
    let values: Vec<f32> = array.as_array().iter().copied().collect();
    require(h >= 1 && w >= 1, "plane must not be empty")?;
    Ok(Plane::from_values(w, h, values))
}

fn plane_array<'py>(py: Python<'py>, plane: &Plane) -> Bound<'py, PyArray2<f32>> {
    Array2::from_shape_vec((plane.height(), plane.width()), plane.values().to_vec())
        .expect("one value per pixel")
        .into_pyarray(py)
}
