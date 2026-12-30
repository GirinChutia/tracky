//! Oriented-box engine integration: input, output, stages, state, camera and pool.

mod common;

use std::f32::consts::{FRAC_PI_2, PI};

use common::*;
use tracky_core::oriented::normalize_angle;
use tracky_engine::{
    ConstantVelocity, CustomDetections, CustomFactor, CustomPairs, CustomTracks, Direction, Error,
    Geometry, Mahalanobis, Memory, Motion, Options, Output, Plan, Reader, Shape, Spec, Stage,
    StateError, StreamPool, Term, Writer, dets,
};

fn oriented_spec() -> Spec {
    let mut s = spec();
    s.geometry = Geometry::Oriented;
    s
}

fn od(cx: f32, cy: f32, w: f32, h: f32, angle: f32, score: f32) -> [f32; 7] {
    [cx, cy, w, h, angle, score, 0.0]
}

fn flat7(rows: &[[f32; 7]]) -> Vec<f32> {
    rows.concat()
}

fn output_bits(out: &Output) -> Vec<u64> {
    let mut bits = Vec::new();
    bits.push(out.boxes.len() as u64);
    for row in &out.boxes {
        for &value in row {
            bits.push(u64::from(value.to_bits()));
        }
    }
    bits.push(out.oriented_boxes.len() as u64);
    for row in &out.oriented_boxes {
        for &value in row {
            bits.push(u64::from(value.to_bits()));
        }
    }
    bits.push(out.ids.len() as u64);
    bits.extend(out.ids.iter().map(|&v| v as u64));
    bits.push(out.scores.len() as u64);
    bits.extend(out.scores.iter().map(|&v| u64::from(v.to_bits())));
    bits.push(out.class_ids.len() as u64);
    bits.extend(out.class_ids.iter().map(|&v| v as u64));
    bits.push(out.det_index.len() as u64);
    bits.extend(out.det_index.iter().map(|&v| v as u64));
    bits.push(out.states.len() as u64);
    bits.extend(out.states.iter().map(|&v| u64::from(v)));
    bits
}

#[test]
fn oriented_input_normalizes_angles_and_outputs_five_values() {
    let s = oriented_spec();
    let mut e = engine(&s);
    let out = e
        .update(
            &flat7(&[od(50.0, 60.0, 20.0, 10.0, 2.0, 0.9)]),
            0.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.boxes.len(), 0);
    assert_eq!(out.oriented_boxes.len(), 1);
    let [cx, cy, w, h, angle] = out.oriented_boxes[0];
    assert_eq!((cx, cy, w, h), (50.0, 60.0, 20.0, 10.0));
    assert!((angle - normalize_angle(2.0)).abs() < 1e-6);
    assert!((-FRAC_PI_2..FRAC_PI_2).contains(&angle));
}

#[test]
fn invalid_oriented_rows_are_rejected_or_dropped() {
    let mut s = oriented_spec();
    let mut strict = engine(&s);
    for (row, matches) in [
        (
            od(0.0, 0.0, 0.0, 10.0, 0.0, 0.9),
            matches!(
                strict.update(
                    &flat7(&[od(0.0, 0.0, 0.0, 10.0, 0.0, 0.9)]),
                    0.0,
                    None,
                    None
                ),
                Err(Error::InvalidOrientedBox { .. })
            ),
        ),
        (
            od(0.0, 0.0, 10.0, 10.0, f32::NAN, 0.9),
            matches!(
                strict.update(
                    &flat7(&[od(0.0, 0.0, 10.0, 10.0, f32::NAN, 0.9)]),
                    0.0,
                    None,
                    None
                ),
                Err(Error::InvalidOrientedBox { .. })
            ),
        ),
        (
            od(0.0, 0.0, 10.0, 10.0, 0.0, 1.5),
            matches!(
                strict.update(
                    &flat7(&[od(0.0, 0.0, 10.0, 10.0, 0.0, 1.5)]),
                    0.0,
                    None,
                    None
                ),
                Err(Error::InvalidScore { .. })
            ),
        ),
    ] {
        let _ = row;
        assert!(matches, "invalid row handling");
    }
    assert!(
        strict
            .update(
                &flat7(&[od(0.0, 0.0, 10.0, 10.0, 0.0, 0.9)]),
                0.0,
                None,
                None
            )
            .is_ok()
    );
    // A huge coordinate whose AABB leaves the allowed range is refused too.
    let far = od(999_995.0, 0.0, 20.0, 10.0, 0.0, 0.9);
    assert!(matches!(
        strict.update(&flat7(&[far]), 1.0, None, None),
        Err(Error::InvalidOrientedBox { .. })
    ));
    // Wrong shape is an oriented shape error.
    assert!(matches!(
        strict.update(&[0.0; 6], 0.0, None, None),
        Err(Error::ShapeOriented { .. })
    ));

    s.stages.truncate(1);
    let options = Options {
        drop_invalid: true,
        ..Options::default()
    };
    let mut loose = with_options(&s, options);
    let rows = flat7(&[
        od(10.0, 10.0, 20.0, 10.0, 0.2, 0.9),
        od(0.0, 0.0, 0.0, 10.0, 0.0, 0.9),
        od(100.0, 100.0, 20.0, 10.0, 0.3, 0.8),
    ]);
    let out = loose.update(&rows, 0.0, None, None).unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(out.det_index, [0, 2]);
    assert_eq!(loose.stats().invalid_boxes, 1);
}

#[test]
fn smooth_rotation_wraps_and_ninety_degree_flips_keep_ids() {
    let s = oriented_spec();
    let mut e = engine(&s);
    let center = (200.0_f32, 150.0_f32);
    let mut angle = 1.35_f32;
    let out = e
        .update(
            &flat7(&[od(center.0, center.1, 40.0, 20.0, angle, 0.9)]),
            0.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.ids, [1]);
    for frame in 1..80 {
        let time = f64::from(frame) * 0.04;
        // Rotate smoothly through +pi/2; normalize the observed angle on input.
        angle += 0.04;
        let row = od(center.0, center.1, 40.0, 20.0, angle, 0.9);
        let out = e.update(&flat7(&[row]), time, None, None).unwrap();
        assert_eq!(out.ids, [1], "frame {frame}");
        assert!((-FRAC_PI_2..FRAC_PI_2).contains(&out.oriented_boxes[0][4]));
    }
    // A detector that reports the same box at angle + pi/2 with swapped w and h
    // must keep the same track.
    let next = e
        .update(
            &flat7(&[od(
                center.0,
                center.1,
                20.0,
                40.0,
                normalize_angle(angle + FRAC_PI_2),
                0.9,
            )]),
            3.2,
            None,
            None,
        )
        .unwrap();
    assert_eq!(next.ids, [1]);
    let [_, _, w, h, _] = next.oriented_boxes[0];
    assert!((w - 40.0).abs() < 2.0 && (h - 20.0).abs() < 2.0);
}

#[test]
fn camera_rotates_oriented_boxes() {
    let s = oriented_spec();
    let options = Options {
        include: tracky_engine::states::LOST,
        ..Options::default()
    };
    let mut e = with_options(&s, options);
    let out = e
        .update(
            &flat7(&[od(100.0, 80.0, 30.0, 10.0, 0.3, 0.9)]),
            0.0,
            None,
            None,
        )
        .unwrap();
    let before = out.oriented_boxes[0];
    let turn = Matrix::new([0.0, -1.0, 0.0, 1.0, 0.0, 0.0]);
    let out = e.update(&[], 0.1, Some(turn.input()), None).unwrap();
    let after = out.oriented_boxes[0];
    // Centre (100, 80) moves to (-80, 100); the visual rotation is -pi/2.
    assert!((after[0] + 80.0).abs() < 1.0, "{after:?}");
    assert!((after[1] - 100.0).abs() < 1.0, "{after:?}");
    let expected = normalize_angle(before[4] - FRAC_PI_2);
    assert!(
        ((after[4] - expected + PI).rem_euclid(2.0 * PI) - PI).abs() < 0.2,
        "{after:?} {before:?}"
    );
}

#[test]
fn oriented_state_round_trips_bit_identically_and_geometry_cannot_change_live() {
    let mut s = oriented_spec();
    s.motion = Motion::ConstantVelocity(ConstantVelocity {
        replay_gaps: true,
        ..KALMAN
    });
    s.stages[0].prefer = vec![Direction {
        per_radian: 0.2,
        steps: 3,
        min_shift: 0.2,
    }];
    s.stages[1].similarity = vec![Term::IouLastSeen { buffer: 0.0 }];
    let opts = Options {
        include: tracky_engine::states::TENTATIVE | tracky_engine::states::LOST,
        ..Options::default()
    };
    let mut original = with_options(&s, opts);
    let center = 300.0_f32;
    for i in 0..30_u32 {
        let angle = 1.3 + i as f32 * 0.03;
        let row = od(
            center + i as f32,
            200.0,
            40.0,
            20.0,
            angle,
            if i % 7 == 3 { 0.3 } else { 0.9 },
        );
        original
            .update(&flat7(&[row]), f64::from(i) * 0.04, None, None)
            .unwrap();
    }
    let mut writer = Writer::new();
    original.encode_state(&mut writer);
    let bytes = writer.into_bytes();

    let mut restored = with_options(&s, opts);
    let mut reader = Reader::new(&bytes);
    restored.restore_state(&mut reader).unwrap();
    reader.finish().unwrap();
    let mut again = Writer::new();
    restored.encode_state(&mut again);
    assert_eq!(again.into_bytes(), bytes);

    for i in 30..60_u32 {
        let angle = 1.3 + i as f32 * 0.03;
        let row = od(
            center + i as f32,
            200.0,
            40.0,
            20.0,
            angle,
            if i % 7 == 3 { 0.3 } else { 0.9 },
        );
        let time = f64::from(i) * 0.04;
        let a = output_bits(original.update(&flat7(&[row]), time, None, None).unwrap());
        let b = output_bits(restored.update(&flat7(&[row]), time, None, None).unwrap());
        assert_eq!(a, b, "frame {i}");
        let mut wa = Writer::new();
        let mut wb = Writer::new();
        original.encode_state(&mut wa);
        restored.encode_state(&mut wb);
        assert_eq!(wa.into_bytes(), wb.into_bytes(), "state frame {i}");
    }

    // Changing geometry is refused atomically, keeping state and tracks intact.
    let mut axis = s.clone();
    axis.geometry = Geometry::AxisAligned;
    let before = {
        let mut w = Writer::new();
        original.encode_state(&mut w);
        w.into_bytes()
    };
    let error = original.reconfigure(&axis, opts).unwrap_err();
    assert_eq!(
        error,
        Error::NeedsNewTracker {
            field: "Config.geometry",
            reason: "the box geometry cannot change while tracking",
        }
    );
    let after = {
        let mut w = Writer::new();
        original.encode_state(&mut w);
        w.into_bytes()
    };
    assert_eq!(before, after);

    // An axis-aligned state cannot be restored into an oriented engine.
    let mut axis_spec = spec();
    axis_spec.geometry = Geometry::AxisAligned;
    let mut axis_engine = engine(&axis_spec);
    let mut writer = Writer::new();
    axis_engine
        .update(&flat(&[at(0.0)]), 0.0, None, None)
        .unwrap();
    axis_engine.encode_state(&mut writer);
    let axis_bytes = writer.into_bytes();
    let mut r2 = Reader::new(&axis_bytes);
    let mut clone = engine(&s);
    let result: Result<(), StateError> = clone.restore_state(&mut r2);
    assert!(result.is_err(), "axis state into oriented engine must fail");
}

#[test]
fn oriented_track_aware_initialization_uses_oriented_iou() {
    let mut s = oriented_spec();
    s.motion = Motion::Stationary;
    s.stages.truncate(1);
    s.stages[0].dets = dets::STRONG;
    s.stages[0].min_similarity = 0.5;
    s.scores.strong = 0.6;
    s.scores.weak = 0.0;
    s.scores.new_track = 0.6;
    s.lifecycle.new_track_max_iou = 0.5;
    let mut e = verbose(&s);
    // Track a 20x4 box at angle 0.
    let out = e
        .update(
            &flat7(&[od(100.0, 100.0, 20.0, 4.0, 0.0, 0.9)]),
            0.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.ids, [1]);
    // The same centre rotated 90 degrees overlaps with oriented IoU ~0.11, below the
    // 0.5 TAI threshold, so a new track starts. An axis-aligned AABB check would see
    // IoU 1 and suppress it.
    let out = e
        .update(
            &flat7(&[od(100.0, 100.0, 20.0, 4.0, FRAC_PI_2, 0.9)]),
            0.1,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.ids, [1, 2]);
}

struct OrientedProbe {
    calls: usize,
    saw_oriented_tracks: bool,
    saw_oriented_dets: bool,
    track_boxes_match: bool,
}

impl CustomFactor for OrientedProbe {
    fn evaluate(
        &mut self,
        _stage: usize,
        _factor_index: usize,
        tracks: CustomTracks<'_>,
        dets: CustomDetections<'_>,
        pairs: CustomPairs<'_>,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.calls += 1;
        let (Some(tb), Some(db)) = (tracks.oriented_boxes, dets.oriented_boxes) else {
            return Err("expected oriented boxes".to_owned());
        };
        self.saw_oriented_tracks = tb.len() == tracks.len();
        self.saw_oriented_dets = db.len() == dets.len();
        self.track_boxes_match =
            tracks.boxes.len() == tracks.len() && dets.boxes.len() == dets.len();
        assert_eq!(out.len(), pairs.len());
        out.fill(1.0);
        Ok(())
    }
}

#[test]
fn oriented_custom_factor_sees_oriented_and_aabb_views() {
    let mut s = oriented_spec();
    s.stages.truncate(1);
    s.stages[0].similarity = vec![Term::Iou { buffer: 0.1 }, Term::Custom { index: 0 }];
    let mut e = engine(&s);
    let mut probe = OrientedProbe {
        calls: 0,
        saw_oriented_tracks: false,
        saw_oriented_dets: false,
        track_boxes_match: false,
    };
    let frame = flat7(&[od(50.0, 50.0, 20.0, 10.0, 0.4, 0.9)]);
    e.update_with_custom(&frame, 0.0, None, None, Some(&mut probe))
        .unwrap();
    assert_eq!(probe.calls, 0);
    let moved = flat7(&[od(52.0, 51.0, 20.0, 10.0, 0.45, 0.9)]);
    let out = e
        .update_with_custom(&moved, 0.1, None, None, Some(&mut probe))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(probe.calls, 1);
    assert!(probe.saw_oriented_tracks);
    assert!(probe.saw_oriented_dets);
    assert!(probe.track_boxes_match);
}

#[test]
fn every_oriented_stage_term_runs() {
    let mut s = oriented_spec();
    s.stages = vec![
        Stage {
            dets: dets::STRONG,
            tracks: ALL,
            similarity: vec![Term::Iou { buffer: 0.15 }, Term::HeightOverlap, Term::Score],
            min_similarity: 0.1,
            min_similarity_per_tenfold: 0.0,
            prefer: vec![Direction {
                per_radian: 0.2,
                steps: 2,
                min_shift: 0.1,
            }],
            confidence: Some(tracky_engine::Confidence { weight: 0.2 }),
            floor: None,
            bonus: None,
            shape: Some(Shape { weight: 0.25 }),
            mahalanobis: Some(Mahalanobis { weight: 0.25 }),
        },
        Stage {
            dets: dets::STRONG | dets::WEAK,
            tracks: tracky_engine::states::LOST,
            similarity: vec![Term::Bbsi],
            min_similarity: 1.0 / 3.0,
            min_similarity_per_tenfold: 0.0,
            prefer: Vec::new(),
            confidence: None,
            floor: None,
            bonus: None,
            shape: Some(Shape { weight: 0.25 }),
            mahalanobis: Some(Mahalanobis { weight: 0.25 }),
        },
        Stage {
            dets: dets::STRONG,
            tracks: ALL,
            similarity: vec![Term::IouLastSeen { buffer: 0.2 }],
            min_similarity: 0.1,
            min_similarity_per_tenfold: 0.0,
            prefer: Vec::new(),
            confidence: None,
            floor: None,
            bonus: None,
            shape: None,
            mahalanobis: None,
        },
        Stage {
            dets: dets::STRONG,
            tracks: tracky_engine::states::LOST,
            similarity: vec![Term::Appearance],
            min_similarity: 0.5,
            min_similarity_per_tenfold: 0.0,
            prefer: Vec::new(),
            confidence: None,
            floor: None,
            bonus: None,
            shape: None,
            mahalanobis: None,
        },
    ];
    s.motion = Motion::ConstantVelocity(ConstantVelocity {
        replay_gaps: true,
        ..KALMAN
    });
    s.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s: 1.0,
    });
    s.lifecycle.max_unseen_s = 2.0;
    let mut e = engine(&s);
    let vec = [1.0_f32, 0.0, 0.0, 0.0];
    let emb = tracky_engine::EmbeddingInput {
        dim: 4,
        values: &vec,
    };
    for frame in 0..12_u32 {
        let cx = 50.0 + frame as f32 * 2.0;
        let angle = 0.3 + frame as f32 * 0.02;
        let row = od(cx, 80.0, 30.0, 12.0, angle, 0.9);
        let _ = e
            .update_with_custom(
                &flat7(&[row]),
                f64::from(frame) * 0.1,
                None,
                Some(emb),
                None,
            )
            .expect("plain update fails only when custom is needed");
    }
}

#[test]
fn oriented_stream_pool_accepts_seven_column_rows() {
    let pool = StreamPool::new(2).expect("workers");
    pool.add_stream("cam", engine(&oriented_spec()))
        .expect("stream");
    let rows = flat7(&[od(50.0, 50.0, 20.0, 10.0, 0.4, 0.9)]);
    let first = pool
        .submit("cam", rows.clone(), 0.0, None, None, 0)
        .expect("queued")
        .wait()
        .expect("first");
    assert_eq!(first.ids, [1]);
    assert_eq!(first.oriented_boxes.len(), 1);
    let bad = pool
        .submit("cam", vec![0.0; 6], 0.1, None, None, 0)
        .expect("queued")
        .wait();
    assert!(matches!(bad, Err(Error::ShapeOriented { .. })));
    let second = pool
        .submit("cam", rows, 0.1, None, None, 0)
        .expect("queued")
        .wait()
        .expect("second");
    assert_eq!(second.ids, [1]);
    let removed = pool.remove_stream("cam").expect("remove");
    assert_eq!(removed.stats().frames, 2);
}

#[test]
fn engine_geometry_getter_matches_plan() {
    let axis = engine(&spec());
    assert_eq!(axis.geometry(), Geometry::AxisAligned);
    let oriented = engine(&oriented_spec());
    assert_eq!(oriented.geometry(), Geometry::Oriented);
    let _ = Plan::new(&oriented_spec()).unwrap();
}
