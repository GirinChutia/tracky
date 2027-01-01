//! Score-scaled noise, frozen lost sizes and camera-gated border re-entry.

mod common;

use common::*;
use tracky_engine::{
    ConstantVelocity, Geometry, Lifecycle, Motion, Options, Plan, ScoreLevels, Spec, Term, dets,
    states,
};

fn one_level() -> ScoreLevels {
    ScoreLevels {
        strong: 0.1,
        weak: 0.1,
        new_track: 0.1,
        strong_per_tenfold: 0.0,
        new_track_per_tenfold: 0.0,
    }
}

fn oriented(rows: &[[f32; 7]]) -> Vec<f32> {
    rows.concat()
}

/// A detection row in the given geometry, from centre and size.
fn boxed(geometry: Geometry, cx: f32, cy: f32, w: f32, h: f32, score: f32) -> [f32; 7] {
    match geometry {
        Geometry::AxisAligned => [
            cx - w / 2.0,
            cy - h / 2.0,
            cx + w / 2.0,
            cy + h / 2.0,
            score,
            0.0,
            0.0,
        ],
        Geometry::Oriented => [cx, cy, w, h, 0.0, score, 0.0],
    }
}

fn row_of(geometry: Geometry, row: [f32; 7]) -> Vec<f32> {
    match geometry {
        Geometry::AxisAligned => row[..6].to_vec(),
        Geometry::Oriented => row.to_vec(),
    }
}

#[test]
fn score_scaled_noise_lowers_the_gain_of_less_sure_detections() {
    for geometry in [Geometry::AxisAligned, Geometry::Oriented] {
        let run = |noise_by_score: bool, score: f32| {
            let mut s = spec();
            s.scores = one_level();
            s.geometry = geometry;
            s.lifecycle.confirm_hits = 1;
            s.stages = vec![stage(dets::STRONG, ALL, 0.05)];
            s.motion = Motion::ConstantVelocity(ConstantVelocity {
                noise_by_score,
                noise_score_scale: 2.5,
                noise_score_floor: 0.25,
                ..KALMAN
            });
            let mut e = engine(&s);
            let first = row_of(geometry, boxed(geometry, 50.0, 50.0, 100.0, 100.0, 0.9));
            let second = row_of(geometry, boxed(geometry, 90.0, 50.0, 100.0, 100.0, score));
            e.update(&first, 0.0, None, None).unwrap();
            let out = e.update(&second, 0.5, None, None).unwrap();
            match geometry {
                Geometry::AxisAligned => out.boxes[0][0],
                Geometry::Oriented => out.oriented_boxes[0][0],
            }
        };
        // Without the option score changes nothing.
        assert_eq!(run(false, 0.2), run(false, 1.0));
        // With it, a low score corrects less towards the shifted detection.
        let sure = run(true, 1.0);
        let unsure = run(true, 0.2);
        assert!(sure > unsure, "{geometry:?}: {sure} <= {unsure}");
        assert!(unsure > 0.0, "the track still moves a little");
    }
}

#[test]
fn freeze_lost_size_stops_a_lost_box_resizing() {
    for geometry in [Geometry::AxisAligned, Geometry::Oriented] {
        let run = |freeze: bool| {
            let mut s = spec();
            s.scores = one_level();
            s.geometry = geometry;
            s.lifecycle.confirm_hits = 1;
            s.lifecycle.max_unseen_s = 10.0;
            s.stages = vec![stage(dets::STRONG, ALL, 0.05)];
            s.motion = Motion::ConstantVelocity(ConstantVelocity {
                noise_by_score: false,
                freeze_lost_size: freeze,
                ..KALMAN
            });
            let opts = Options {
                include: states::LOST,
                ..Options::default()
            };
            let mut e = with_options(&s, opts);
            for frame in 0..5 {
                let row = boxed(
                    geometry,
                    100.0,
                    100.0,
                    100.0 + 10.0 * frame as f32,
                    100.0,
                    0.9,
                );
                let input = row_of(geometry, row);
                e.update(&input, f64::from(frame) * 0.1, None, None)
                    .unwrap();
            }
            let empty: Vec<f32> = Vec::new();
            let mut widths = Vec::new();
            for frame in 5..10 {
                let out = e
                    .update(&empty, f64::from(frame) * 0.1, None, None)
                    .unwrap();
                let width = match geometry {
                    Geometry::AxisAligned => out.boxes[0][2] - out.boxes[0][0],
                    Geometry::Oriented => out.oriented_boxes[0][2],
                };
                widths.push(width);
            }
            widths
        };
        let frozen = run(true);
        let growing = run(false);
        assert!(
            (frozen[1] - frozen[0]).abs() < 1e-5,
            "{geometry:?}: frozen width changed: {frozen:?}"
        );
        assert!(
            growing[4] > growing[0],
            "{geometry:?}: unfrozen width did not grow: {growing:?}"
        );
    }
}

fn reentry_spec(image_size: Option<(f64, f64)>) -> Spec {
    let mut s = spec();
    s.scores = ScoreLevels {
        strong: 0.5,
        weak: 0.5,
        new_track: 0.5,
        strong_per_tenfold: 0.0,
        new_track_per_tenfold: 0.0,
    };
    s.stages = vec![
        stage(
            dets::STRONG,
            states::TENTATIVE | states::CONFIRMED | states::LOST,
            0.2,
        ),
        {
            let mut stage = stage(dets::STRONG, states::REENTRY, 0.05);
            stage.similarity = vec![Term::IouLastSeen { buffer: 0.3 }, Term::HeightOverlap];
            stage
        },
    ];
    s.motion = Motion::ConstantVelocity(ConstantVelocity {
        noise_by_score: true,
        noise_score_scale: 2.5,
        noise_score_floor: 0.25,
        freeze_lost_size: true,
        ..KALMAN
    });
    s.lifecycle = Lifecycle {
        confirm_hits: 1,
        max_unseen_s: 1.0,
        new_track_max_iou: 1.0,
        max_tracks: 1000,
        edge_margin: 0.0,
        edge_unseen_s: 1.0,
        fade_s: 0.0,
        fade_to: 0.5,
        reentry_unseen_s: 8.0,
        reentry_margin: 0.0,
        reentry_min_pan: 0.35,
        reentry_pan_tau_s: 3.0,
    };
    s.image_size = image_size;
    s
}

/// The scene's x offset: the camera pans one way for 60 frames and then back.
fn scene_x(frame: usize) -> f64 {
    let turned = frame.saturating_sub(60);
    10.0 * turned as f64 - 10.0 * (frame - turned) as f64
}

/// The camera matrix of the pan in [`scene_x`].
fn pan(frame: usize) -> Matrix {
    let shift = scene_x(frame) - scene_x(frame.saturating_sub(1));
    Matrix::new([1.0, 0.0, shift, 0.0, 1.0, 0.0])
}

fn reentry_rows(frame: usize) -> Vec<[f32; 6]> {
    let mut rows: Vec<[f32; 6]> = (0..3)
        .map(|k| {
            let x = 1400.0 + 150.0 * k as f32 + scene_x(frame) as f32;
            det(
                x,
                300.0 + 100.0 * k as f32,
                x + 40.0,
                400.0 + 100.0 * k as f32,
                0.9,
            )
        })
        .collect();
    // A box at the left border while the scene pans, then gone; it comes back at frame 100.
    if frame < 20 || (100..105).contains(&frame) {
        rows.push(det(-5.0, 100.0, 35.0, 200.0, 0.9));
    }
    rows
}

#[test]
fn reentry_keeps_a_border_lost_track_and_matches_it_after_max_unseen() {
    let spec = reentry_spec(Some((2000.0, 2000.0)));
    let opts = Options {
        include: states::LOST,
        ..Options::default()
    };
    let mut engine = with_options(&spec, opts);
    for frame in 0..=60 {
        let rows = reentry_rows(frame);
        let out = engine
            .update(
                &flat(&rows),
                frame as f64 * 0.1,
                Some(pan(frame).input()),
                None,
            )
            .unwrap();
        let id4 = out.ids.iter().position(|&id| id == 4);
        assert!(id4.is_some(), "frame {frame}: the away track was removed");
        if frame >= 20 {
            let at = id4.expect("checked");
            assert_eq!(
                out.states[at], 2,
                "frame {frame}: still lost until re-entry"
            );
            assert_eq!(out.det_index[at], -1);
        }
    }
    for frame in 61..100 {
        let rows = reentry_rows(frame);
        engine
            .update(
                &flat(&rows),
                frame as f64 * 0.1,
                Some(pan(frame).input()),
                None,
            )
            .unwrap();
    }
    let rows = reentry_rows(100);
    let out = engine
        .update(&flat(&rows), 10.0, Some(pan(100).input()), None)
        .unwrap();
    let id4 = out
        .ids
        .iter()
        .position(|&id| id == 4)
        .expect("the away track is kept for re-entry");
    assert_eq!(out.det_index[id4], 3);
    assert_eq!(out.states[id4], 1, "matched by the re-entry stage");
    assert!(!out.ids.contains(&5), "no new track took the re-entry");
}

#[test]
fn reentry_is_off_without_an_image_size() {
    let spec = reentry_spec(None);
    let opts = Options {
        include: states::LOST,
        ..Options::default()
    };
    let mut engine = with_options(&spec, opts);
    for frame in 0..60 {
        let rows = reentry_rows(frame);
        let out = engine
            .update(
                &flat(&rows),
                frame as f64 * 0.1,
                Some(pan(frame).input()),
                None,
            )
            .unwrap();
        if frame >= 40 {
            assert!(
                !out.ids.contains(&4),
                "frame {frame}: no re-entry without image_size"
            );
        }
    }
    // The plan still builds: only the re-entry behavior is inactive.
    assert!(Plan::new(&spec).is_ok());
}

#[test]
fn reentry_is_off_without_a_camera_matrix() {
    // The same boxes as the pan, but nothing says that the camera moved: three people
    // walking the same way past a fixed camera look exactly like this.
    let spec = reentry_spec(Some((2000.0, 2000.0)));
    let mut engine = with_options(
        &spec,
        Options {
            include: states::LOST,
            ..Options::default()
        },
    );
    for frame in 0..60 {
        let rows = reentry_rows(frame);
        let out = engine
            .update(&flat(&rows), frame as f64 * 0.1, None, None)
            .unwrap();
        assert!(frame < 40 || !out.ids.contains(&4), "frame {frame}");
    }
}

#[test]
fn reentry_stage_only_takes_away_lost_tracks() {
    let mut s = spec();
    s.scores = one_level();
    s.lifecycle.confirm_hits = 1;
    s.lifecycle.max_unseen_s = 10.0;
    s.lifecycle.reentry_unseen_s = 8.0;
    s.image_size = Some((1000.0, 1000.0));
    s.stages = vec![
        stage(dets::STRONG, states::TENTATIVE | states::CONFIRMED, 0.2),
        stage(dets::STRONG, states::REENTRY, 0.05),
    ];
    let mut e = with_options(
        &s,
        Options {
            include: states::LOST,
            ..Options::default()
        },
    );
    let first = det(100.0, 100.0, 200.0, 200.0, 0.9);
    e.update(&flat(&[first]), 0.0, None, None).unwrap();
    let out = e.update(&flat(&[first]), 0.1, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    // Lost with no pan and no border crossing: not reentry, so the reentry stage skips it.
    let out = e.update(&[], 0.2, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.states, [2]);
}

#[test]
fn reentry_works_for_oriented_boxes() {
    let mut spec = reentry_spec(Some((2000.0, 2000.0)));
    spec.geometry = Geometry::Oriented;
    let opts = Options {
        include: states::LOST,
        ..Options::default()
    };
    let mut engine = with_options(&spec, opts);
    let rows = |frame: usize| -> Vec<[f32; 7]> {
        let mut rows: Vec<[f32; 7]> = (0..3)
            .map(|k| {
                let cx = 1400.0 + 150.0 * k as f32 + scene_x(frame) as f32;
                [cx, 350.0 + 100.0 * k as f32, 40.0, 100.0, 0.3, 0.9, 0.0]
            })
            .collect();
        if frame < 20 || (100..105).contains(&frame) {
            rows.push([15.0, 150.0, 40.0, 100.0, 0.3, 0.9, 0.0]);
        }
        rows
    };
    for frame in 0..=60 {
        let input = oriented(&rows(frame));
        let out = engine
            .update(&input, frame as f64 * 0.1, Some(pan(frame).input()), None)
            .unwrap();
        if frame >= 20 {
            assert!(
                out.ids.contains(&4),
                "frame {frame}: oriented away track removed"
            );
        }
    }
    for frame in 61..100 {
        let input = oriented(&rows(frame));
        engine
            .update(&input, frame as f64 * 0.1, Some(pan(frame).input()), None)
            .unwrap();
    }
    let input = oriented(&rows(100));
    let out = engine
        .update(&input, 10.0, Some(pan(100).input()), None)
        .unwrap();
    let id4 = out
        .ids
        .iter()
        .position(|&id| id == 4)
        .expect("oriented away track kept");
    assert_eq!(out.det_index[id4], 3);
}
