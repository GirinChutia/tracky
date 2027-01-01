//! Camera motion: the matrix of a frame moves the tracks before they are predicted.
//! Expected numbers are worked out by hand.

// Exact numbers, checked by hand.
#![allow(clippy::float_cmp)]

mod common;

use common::*;
use tracky_engine::{Error, Options, states};

/// Options that skip a frame whose time does not move forward.
fn skipping() -> Options {
    Options {
        skip_bad_time: true,
        ..Options::default()
    }
}

/// Options that skip, and also report lost tracks.
fn verbose_skipping() -> Options {
    Options {
        include: states::TENTATIVE | states::LOST,
        ..skipping()
    }
}

/// Filter state and stats of an engine, without the stats that count skips.
fn tracks_of(engine: &tracky_engine::Engine) -> Vec<u64> {
    // The first nine numbers of a snapshot are the stats.
    snapshot(engine)[9..].to_vec()
}

#[test]
fn a_pan_moves_the_track_before_it_is_predicted() {
    let mut e = verbose(&spec());
    ids(&mut e, 0.0, &[at(0.0)]);
    let out = e
        .update(&[], 0.1, Some(Matrix::new(PAN).input()), None)
        .unwrap();
    // The centre (5, 5) moves to (-15, 10); the size of 10 by 10 stays.
    assert_eq!(out.boxes, [[-20.0, 5.0, -10.0, 15.0]]);
}

#[test]
fn a_zoom_scales_the_centre_and_the_size() {
    let mut e = verbose(&spec());
    ids(&mut e, 0.0, &[at(0.0)]);
    let zoom = Matrix::new([2.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
    let out = e.update(&[], 0.1, Some(zoom.input()), None).unwrap();
    // The centre (5, 5) moves to (10, 10); the 10 by 10 size becomes 20 by 20.
    assert_eq!(out.boxes, [[0.0, 0.0, 20.0, 20.0]]);
}

#[test]
fn a_quarter_turn_moves_the_centre_and_keeps_the_sizes() {
    let mut e = verbose(&spec());
    ids(&mut e, 0.0, &[det(100.0, 50.0, 140.0, 130.0, 0.9)]);
    // x' = -y and y' = x: the centre (120, 90) goes to (-90, 120). The stretches are
    // 1, so the 40 by 80 size stays.
    let turn = Matrix::new([0.0, -1.0, 0.0, 1.0, 0.0, 0.0]);
    let out = e.update(&[], 0.1, Some(turn.input()), None).unwrap();
    assert_eq!(out.boxes, [[-110.0, 80.0, -70.0, 160.0]]);
}

#[test]
fn the_identity_changes_nothing() {
    let mut plain = verbose(&spec());
    let mut same = verbose(&spec());
    let identity = Matrix::new([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    for f in 0..30 {
        let rows = flat(&[at(f as f32 * 3.0)]);
        let time = f64::from(f) / 10.0;
        plain.update(&rows, time, None, None).unwrap();
        same.update(&rows, time, Some(identity.input()), None)
            .unwrap();
        assert_eq!(snapshot(&plain), snapshot(&same), "frame {f}");
    }
}

#[test]
fn every_camera_error_names_the_camera_and_changes_nothing() {
    type Check = fn(&Error) -> bool;
    let cases: [(Matrix, Check); 10] = [
        (Matrix::shaped(&[3, 3], &[0.0; 9]), |e| {
            matches!(
                e,
                Error::CameraShape {
                    ndim: 2,
                    dims: [3, 3]
                }
            )
        }),
        (Matrix::shaped(&[6], &PAN), |e| {
            matches!(e, Error::CameraShape { ndim: 1, .. })
        }),
        (Matrix::new([f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0]), |e| {
            matches!(e, Error::CameraValue { .. })
        }),
        (Matrix::new([1.0, 0.0, 0.0, 0.0, -1.0, 0.0]), |e| {
            matches!(e, Error::CameraDeterminant { .. })
        }),
        (Matrix::new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), |e| {
            matches!(e, Error::CameraDeterminant { .. })
        }),
        (Matrix::new([0.001, 0.0, 0.0, 0.0, 1.0, 0.0]), |e| {
            matches!(e, Error::CameraStretch { axis: "x", .. })
        }),
        (Matrix::new([1.0, 0.0, 0.0, 0.0, 150.0, 0.0]), |e| {
            matches!(e, Error::CameraStretch { axis: "y", .. })
        }),
        (Matrix::new([1.0, 0.0, 2e6, 0.0, 1.0, 0.0]), |e| {
            matches!(e, Error::CameraShift { name: "tx", .. })
        }),
        (Matrix::new([1.0, 0.0, 0.0, 0.0, 1.0, -1e6 - 1.0]), |e| {
            matches!(e, Error::CameraShift { name: "ty", .. })
        }),
        (Matrix::new([1.0, 0.0, 0.0, 0.0, 1.0, f64::INFINITY]), |e| {
            matches!(e, Error::CameraValue { .. })
        }),
    ];
    let mut e = verbose(&spec());
    ids(&mut e, 0.0, &[at(0.0)]);
    let before = snapshot(&e);
    for (camera, expected) in &cases {
        let err = e
            .update(&flat(&[at(1.0)]), 0.1, Some(camera.input()), None)
            .unwrap_err();
        assert!(expected(&err), "{err:?}");
        assert!(err.to_string().starts_with("camera"), "{err}");
        assert_eq!(snapshot(&e), before, "{err:?} changed the engine");
    }
}

#[test]
fn camera_values_must_hold_six_numbers() {
    let mut e = verbose(&spec());
    ids(&mut e, 0.0, &[at(0.0)]);
    let before = snapshot(&e);
    let short = [1.0, 0.0, 0.0, 0.0, 1.0];
    let long = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    for values in [&short[..], &long[..], &[][..]] {
        let camera = Matrix::shaped(&[2, 3], values);
        let err = e
            .update(&flat(&[at(1.0)]), 0.1, Some(camera.input()), None)
            .unwrap_err();
        assert!(
            err.to_string().contains("camera must hold 6 numbers"),
            "{err:?}"
        );
        assert_eq!(snapshot(&e), before);
    }
}

#[test]
fn time_is_checked_before_the_camera_and_the_camera_before_the_boxes() {
    let mut e = verbose(&spec());
    ids(&mut e, 0.0, &[at(0.0)]);
    let bad_camera = Matrix::new([f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let bad_box = flat(&[det(5.0, 0.0, -1.0, 9.0, 0.9)]);
    let err = e
        .update(&bad_box, f64::NAN, Some(bad_camera.input()), None)
        .unwrap_err();
    assert!(matches!(err, Error::TimeNotFinite { .. }), "{err:?}");
    let err = e
        .update(&bad_box, 0.0, Some(bad_camera.input()), None)
        .unwrap_err();
    assert!(matches!(err, Error::TimeNotAfter { .. }), "{err:?}");
    let err = e
        .update(&bad_box, 0.1, Some(bad_camera.input()), None)
        .unwrap_err();
    assert!(matches!(err, Error::CameraValue { .. }), "{err:?}");
    let err = e.update(&bad_box, 0.1, None, None).unwrap_err();
    assert!(matches!(err, Error::InvalidBox { .. }), "{err:?}");
}

#[test]
fn a_skipped_frame_keeps_its_matrix_for_the_next_tracked_frame() {
    let mut kept = with_options(&spec(), skipping());
    let mut once = with_options(&spec(), skipping());
    for e in [&mut kept, &mut once] {
        ids(e, 0.0, &[at(0.0)]);
    }
    // Skipped with the pan, then tracked with the zoom: x' = 2 (x - 20), y' = 2 (y + 5).
    kept.update(&[], 0.0, Some(Matrix::new(PAN).input()), None)
        .unwrap();
    let zoom = Matrix::new([2.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
    kept.update(&[], 0.1, Some(zoom.input()), None).unwrap();
    let both = Matrix::new([2.0, 0.0, -40.0, 0.0, 2.0, 10.0]);
    once.update(&[], 0.1, Some(both.input()), None).unwrap();
    assert_eq!(tracks_of(&kept), tracks_of(&once));
    assert_eq!(kept.stats().skipped_frames, 1);
}

#[test]
fn without_a_matrix_the_kept_motion_still_applies_and_reset_forgets_it() {
    let mut e = with_options(&spec(), verbose_skipping());
    ids(&mut e, 0.0, &[at(0.0)]);
    e.update(&[], 0.0, Some(Matrix::new(PAN).input()), None)
        .unwrap();
    let out = e.update(&[], 0.1, None, None).unwrap();
    assert_eq!(out.boxes, [[-20.0, 5.0, -10.0, 15.0]]);

    let mut f = with_options(&spec(), verbose_skipping());
    ids(&mut f, 0.0, &[at(0.0)]);
    f.update(&[], 0.0, Some(Matrix::new(PAN).input()), None)
        .unwrap();
    f.reset();
    ids(&mut f, 0.0, &[at(0.0)]);
    let out = f.update(&[], 0.1, None, None).unwrap();
    assert_eq!(out.boxes, [[0.0, 0.0, 10.0, 10.0]], "the pan was forgotten");
}

#[test]
fn skipped_matrices_that_multiply_out_of_range_are_refused_and_change_nothing() {
    let mut e = with_options(&spec(), skipping());
    ids(&mut e, 0.0, &[at(0.0)]);
    let big = Matrix::new([60.0, 0.0, 0.0, 0.0, 60.0, 0.0]);
    e.update(&[], 0.0, Some(big.input()), None).unwrap();
    let before = snapshot(&e);
    // 60 times 60 is 3600, beyond the stretch limit.
    let err = e.update(&[], 0.1, Some(big.input()), None).unwrap_err();
    assert!(matches!(err, Error::CameraCombined), "{err:?}");
    assert_eq!(snapshot(&e), before);
    // Sending no matrix tracks with the 60 kept, which is in range.
    e.update(&[], 0.1, None, None).unwrap();
    assert_eq!(e.tracks().cx().pos[0], 300.0);
}

#[test]
fn the_first_frame_checks_its_matrix_and_moves_nothing() {
    let mut e = verbose(&spec());
    let out = e
        .update(&flat(&[at(0.0)]), 0.0, Some(Matrix::new(PAN).input()), None)
        .unwrap();
    assert_eq!(out.boxes, [[0.0, 0.0, 10.0, 10.0]]);
    let err = e
        .update(&[], 1.0, Some(Matrix::new([0.0; 6]).input()), None)
        .unwrap_err();
    assert!(matches!(err, Error::CameraDeterminant { .. }), "{err:?}");
}

#[test]
fn a_track_survives_a_sudden_pan_only_with_the_matrix() {
    // The camera jumps 300 pixels right, so the object that was at x = 0 is at x = 300.
    let jump = Matrix::new([1.0, 0.0, 300.0, 0.0, 1.0, 0.0]);
    let moved = flat(&[at(300.0)]);

    let mut with = engine(&spec());
    ids(&mut with, 0.0, &[at(0.0)]);
    let out = with.update(&moved, 0.1, Some(jump.input()), None).unwrap();
    assert_eq!(out.ids, [1], "matched, keeps its id");

    let mut without = engine(&spec());
    ids(&mut without, 0.0, &[at(0.0)]);
    assert_eq!(ids(&mut without, 0.1, &[at(300.0)]), [2], "a new track");
}
