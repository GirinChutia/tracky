//! Oriented geometry, filtering, pairs and saved state.

use std::f64::consts::FRAC_PI_2;

use tracky_core::boxes::{Boxes, OrientedBoxes};
use tracky_core::candidates::Candidates;
use tracky_core::filter::Noise;
use tracky_core::oriented::{
    OrientedOverlapScratch, align_oriented, normalize_angle, oriented_iou, oriented_iou_candidates,
};
use tracky_core::overlap::Gating;
use tracky_core::pairs::{
    CueScratch, Direction, DirectionScratch, add_direction, add_direction_oriented,
    add_mahalanobis_oriented, add_shape, add_shape_oriented, bbsi_oriented,
};
use tracky_core::state::{Reader, Writer};
use tracky_core::tracks::{Affine, Motion, Tracks};

const NOISE: Noise = Noise {
    q_pos: 0.0025,
    q_vel: 0.05,
    r: 0.0025,
    var_pos: 0.01,
    var_vel: 1.0,
};

fn one_oriented(box5: [f32; 5]) -> OrientedBoxes {
    let mut boxes = OrientedBoxes::default();
    boxes.push(box5);
    boxes
}

#[test]
fn angle_zero_oriented_iou_matches_axis_aligned_on_random_boxes() {
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 40) as f32 / (1_u32 << 24) as f32
    };
    for _ in 0..500 {
        let cx = -100.0 + 200.0 * next();
        let cy = -100.0 + 200.0 * next();
        let w = 1.0 + 80.0 * next();
        let h = 1.0 + 80.0 * next();
        let dx = -50.0 + 100.0 * next();
        let dy = -50.0 + 100.0 * next();
        let w2 = 1.0 + 80.0 * next();
        let h2 = 1.0 + 80.0 * next();
        let axis_a = [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0];
        let axis_b = [
            cx + dx - w2 / 2.0,
            cy + dy - h2 / 2.0,
            cx + dx + w2 / 2.0,
            cy + dy + h2 / 2.0,
        ];
        let inter_w = (axis_a[2].min(axis_b[2]) - axis_a[0].max(axis_b[0])).max(0.0);
        let inter_h = (axis_a[3].min(axis_b[3]) - axis_a[1].max(axis_b[1])).max(0.0);
        let inter = inter_w * inter_h;
        let union = w * h + w2 * h2 - inter;
        let expected = if union > 0.0 { inter / union } else { 0.0 };
        let got = oriented_iou([cx, cy, w, h, 0.0], [cx + dx, cy + dy, w2, h2, 0.0]);
        assert!((got - expected).abs() < 1e-5, "{got} {expected}");
    }
}

#[test]
fn rotations_and_swaps_are_invariant_for_iou() {
    let a = [10.0, 20.0, 30.0, 12.0, 0.4];
    let turned = [10.0, 20.0, 30.0, 12.0, 0.4 + std::f32::consts::PI];
    assert!((oriented_iou(a, turned) - 1.0).abs() < 1e-5);
    let swapped = [10.0, 20.0, 12.0, 30.0, 0.4 + std::f32::consts::FRAC_PI_2];
    assert!((oriented_iou(a, swapped) - 1.0).abs() < 1e-5);
    assert_eq!(
        oriented_iou([0.0, 0.0, 2.0, 2.0, 0.0], [2.0, 0.0, 2.0, 2.0, 0.0]),
        0.0
    );
    assert_eq!(
        oriented_iou([0.0, 0.0, 2.0, 2.0, 0.0], [9.0, 9.0, 2.0, 2.0, 0.0]),
        0.0
    );
}

#[test]
fn wraparound_normalization_and_alignment() {
    for a in [-10.0_f32, -2.5, -0.9, 0.0, 0.9, 2.5, 10.0] {
        let n = normalize_angle(a);
        assert!((-std::f32::consts::FRAC_PI_2..std::f32::consts::FRAC_PI_2).contains(&n));
    }
    let at_half = normalize_angle(std::f32::consts::FRAC_PI_2);
    assert!(at_half >= -std::f32::consts::FRAC_PI_2);
    assert!(at_half < std::f32::consts::FRAC_PI_2);
    let (w, h, aligned) = align_oriented(1.5, 10.0, 20.0, -0.2);
    assert_eq!((w, h), (20.0, 10.0));
    assert!((aligned - 1.5).abs() <= std::f32::consts::FRAC_PI_4 + 1e-6);
}

#[test]
fn oriented_iou_is_translation_invariant_and_clamped() {
    let base_a = [0.0_f32, 0.0, 4.0, 0.1, 0.1];
    let base_b = [0.0_f32, 0.0, 4.0, 0.1, 0.11];
    let expected = oriented_iou(base_a, base_b);
    assert!(expected > 0.0 && expected < 1.0);
    let shifted_a = [100.0_f32, 50.0, 4.0, 0.1, 0.1];
    let shifted_b = [102.0_f32, 50.0, 4.0, 0.1, 0.11];
    let shifted = oriented_iou(shifted_a, shifted_b);
    for c in [0.0_f32, 100.0, 100_000.0, 900_000.0] {
        for a in [[c, c, 4.0, 0.1, 0.1], [c + 100.0, c + 50.0, 4.0, 0.1, 0.1]] {
            let identical = oriented_iou(a, a);
            assert!(
                (0.0..=1.0).contains(&identical),
                "{c}: identical IoU {identical} is out of range"
            );
            assert!(
                (identical - 1.0).abs() < 1e-5,
                "{c}: identical IoU {identical} is not 1"
            );
        }
        let a = [c, c, 4.0, 0.1, 0.1];
        let b = [c, c, 4.0, 0.1, 0.11];
        let got = oriented_iou(a, b);
        assert!(
            (got - expected).abs() < 1e-6,
            "{c}: {got} does not match {expected}"
        );
        let a = [c + 100.0, c + 50.0, 4.0, 0.1, 0.1];
        let b = [c + 102.0, c + 50.0, 4.0, 0.1, 0.11];
        let got = oriented_iou(a, b);
        assert!(
            (got - shifted).abs() < 1e-6,
            "{c}: {got} does not match {shifted}"
        );
    }
}

#[test]
fn cached_bounds_never_collapse_for_thin_boxes() {
    for c in [0.0_f32, 100_000.0, 900_000.0] {
        for angle in [0.0_f32, 0.3] {
            let mut boxes = OrientedBoxes::default();
            boxes.push([c, c, 0.01, 0.01, angle]);
            assert!(
                boxes.x1[0] < boxes.cx[0] && boxes.cx[0] < boxes.x2[0],
                "{c} {angle}: x bounds [{}, {}] around {}",
                boxes.x1[0],
                boxes.x2[0],
                boxes.cx[0]
            );
            assert!(
                boxes.y1[0] < boxes.cy[0] && boxes.cy[0] < boxes.y2[0],
                "{c} {angle}: y bounds [{}, {}] around {}",
                boxes.y1[0],
                boxes.y2[0],
                boxes.cy[0]
            );
        }
    }
}

#[test]
fn small_boxes_at_large_coordinates_do_not_panic_in_sorted_gating() {
    let mut tracks = OrientedBoxes::default();
    let mut dets = OrientedBoxes::default();
    for i in 0..64 {
        let cx = 900_000.0 + i as f32 * 20.0;
        tracks.push([cx, 100.0, 0.01, 0.01, 0.0]);
        dets.push([cx, 100.0, 0.01, 0.01, 0.0]);
    }
    let mut candidates = Candidates::default();
    oriented_iou_candidates(
        tracks.as_ref(),
        dets.as_ref(),
        0.0,
        0.0,
        Gating::Sorted,
        &mut OrientedOverlapScratch::default(),
        &mut candidates,
    );
    assert_eq!(candidates.cols, 64);
    assert_eq!(candidates.gain.len(), 64);
    for i in 0..64 {
        assert_eq!(candidates.col[i], i as u32);
        assert!(candidates.gain[i] > 0.99, "{i}: {}", candidates.gain[i]);
    }
}

#[test]
fn buffered_candidates_and_all_gatings_are_identical() {
    let mut tracks = OrientedBoxes::default();
    let mut dets = OrientedBoxes::default();
    for i in 0..4 {
        tracks.push([10.0 * i as f32, 0.0, 8.0, 4.0, 0.3 * i as f32]);
        dets.push([10.0 * i as f32 + 2.0, 1.0, 8.0, 4.0, 0.3 * i as f32]);
    }
    let mut scratch = OrientedOverlapScratch::default();
    let mut results = Vec::new();
    for gating in [Gating::AllPairs, Gating::Sorted, Gating::Auto] {
        let mut c = Candidates::default();
        oriented_iou_candidates(
            tracks.as_ref(),
            dets.as_ref(),
            0.0,
            0.2,
            gating,
            &mut scratch,
            &mut c,
        );
        results.push((c.row_start, c.col, c.gain));
    }
    assert_eq!(results[0], results[1]);
    assert_eq!(results[1], results[2]);
}

#[test]
fn filter_tracks_smooth_rotation_across_half_pi() {
    let mut tracks = Tracks::with_history_oriented(1, 4, true, true);
    let start = 1.45_f32;
    tracks
        .add_oriented([100.0, 100.0, 40.0, 20.0, start], 0.9, 0, 0, 0.0, NOISE)
        .unwrap();
    let mut boxes = OrientedBoxes::default();
    let mut dets = OrientedBoxes::default();
    let dt = 0.05_f32;
    let rate = 0.4_f32;
    let mut max_angle_step = 0.0_f32;
    let mut previous = start;
    for frame in 1..80 {
        let time = f64::from(frame) * f64::from(dt);
        tracks.predict_oriented(time, NOISE, Motion::ConstantVelocity, &mut boxes);
        let true_angle = start + rate * frame as f32 * dt;
        let observed = normalize_angle(true_angle);
        dets.clear();
        dets.push([
            100.0 + 20.0 * (frame as f32 * dt * 0.5),
            100.0,
            40.0,
            20.0,
            observed,
        ]);
        tracks.correct_oriented(&[0], dets.as_ref(), &[0], &[1.0], NOISE);
        tracks.observe_oriented(&[0], dets.as_ref(), &[0], time);
        tracks.set_match(0, 0.9, 0, 0, time);
        tracks.det_index_mut()[0] = 0;
        tracks.remember();
        let angle = tracks.angle().unwrap();
        assert!((angle.pos[0] - true_angle).abs() < 0.3, "frame {frame}");
        assert!(
            angle.vel[0].abs() < 5.0,
            "angle spike at frame {frame}: {}",
            angle.vel[0]
        );
        max_angle_step = max_angle_step.max((angle.pos[0] - previous).abs());
        previous = angle.pos[0];
        tracks.last_boxes_oriented(&mut boxes);
        let canonical = normalize_angle(true_angle);
        assert!((boxes.angle[0] - canonical).abs() < 0.05, "frame {frame}");
    }
    assert!(max_angle_step < 0.5, "angle jumped {max_angle_step}");
}

#[test]
fn detector_ninety_degree_flip_causes_no_velocity_spike() {
    let mut tracks = Tracks::with_history_oriented(1, 4, true, true);
    tracks
        .add_oriented([200.0, 150.0, 40.0, 20.0, 0.2], 0.9, 0, 0, 0.0, NOISE)
        .unwrap();
    let mut dets = OrientedBoxes::default();
    let dt = 0.04_f32;
    for frame in 1..40 {
        tracks.predict(dt, NOISE);
        dets.clear();
        if frame % 2 == 0 {
            dets.push([
                200.0,
                150.0,
                20.0,
                40.0,
                normalize_angle(0.2 + FRAC_PI_2 as f32),
            ]);
        } else {
            dets.push([200.0, 150.0, 40.0, 20.0, 0.2]);
        }
        tracks.correct_oriented(&[0], dets.as_ref(), &[0], &[1.0], NOISE);
        if frame > 5 {
            assert!((tracks.w().pos[0] - 40.0).abs() < 1.0, "frame {frame}");
            assert!((tracks.h().pos[0] - 20.0).abs() < 1.0, "frame {frame}");
            assert!(
                tracks.w().vel[0].abs() < 20.0,
                "frame {frame}: {}",
                tracks.w().vel[0]
            );
            assert!(
                tracks.h().vel[0].abs() < 20.0,
                "frame {frame}: {}",
                tracks.h().vel[0]
            );
            let angle = tracks.angle().unwrap();
            assert!(
                angle.vel[0].abs() < 1.0,
                "angle spike at frame {frame}: {}",
                angle.vel[0]
            );
        }
    }
}

#[test]
fn oriented_pairs_and_camera_rotation() {
    let mut tracks = Tracks::with_history_oriented(2, 5, false, true);
    tracks
        .add_oriented([50.0, 60.0, 30.0, 10.0, 0.3], 0.9, 0, 0, 0.0, NOISE)
        .unwrap();
    tracks
        .add_oriented([150.0, 60.0, 30.0, 10.0, 0.3], 0.9, 0, 0, 0.0, NOISE)
        .unwrap();
    let mut boxes = OrientedBoxes::default();
    tracks.last_boxes_oriented(&mut boxes);
    let mut dets = OrientedBoxes::default();
    dets.push([50.0, 60.0, 30.0, 10.0, 0.3]);
    dets.push([
        150.0,
        60.0,
        10.0,
        30.0,
        normalize_angle(0.3 + FRAC_PI_2 as f32),
    ]);
    let mut scratch = OrientedOverlapScratch::default();
    let mut c = Candidates::default();
    oriented_iou_candidates(
        boxes.as_ref(),
        dets.as_ref(),
        0.0,
        0.0,
        Gating::AllPairs,
        &mut scratch,
        &mut c,
    );
    assert_eq!(c.col, [0, 1]);
    let base = c.gain.clone();
    bbsi_oriented(boxes.as_ref(), dets.as_ref(), &mut c);
    assert!(c.gain[0] > 0.0 && c.gain[1] > 0.0);

    // Shape is aligned: the 90-degree flipped detection matches the same shape.
    let mut flipped = Candidates::default();
    flipped.reset(2);
    flipped.col.extend([0, 1]);
    flipped.gain.extend([0.2, 0.2]);
    flipped.finish_row();
    add_shape_oriented(
        boxes.as_ref(),
        dets.as_ref(),
        0.25,
        &mut CueScratch::default(),
        &mut flipped,
    );
    assert!((flipped.gain[0] - flipped.gain[1]).abs() < 1e-5);
    assert!((flipped.gain[0] - 0.2).abs() < 1e-4);

    // Mahalanobis sees the flipped detection as aligned too.
    let mut m_dets = OrientedBoxes::default();
    m_dets.push([50.0, 60.0, 30.0, 10.0, 0.3]);
    m_dets.push([
        50.0,
        60.0,
        10.0,
        30.0,
        normalize_angle(0.3 + FRAC_PI_2 as f32),
    ]);
    let mut mahal = Candidates::default();
    mahal.reset(2);
    mahal.col.extend([0, 1]);
    mahal.gain.extend([0.1, 0.1]);
    mahal.finish_row();
    add_mahalanobis_oriented(
        &tracks,
        boxes.as_ref(),
        None,
        m_dets.as_ref(),
        NOISE.r,
        0.25,
        &mut CueScratch::default(),
        &mut mahal,
    );
    assert!((mahal.gain[0] - 0.1).abs() < 1e-4);
    assert!((mahal.gain[0] - mahal.gain[1]).abs() < 1e-4);

    // Camera rotation adds the visual rotation to the continuous angle and
    // observation angles, and the box report normalizes it.
    let before = boxes.angle[0];
    let turn = Affine {
        a: 0.0,
        b: -1.0,
        tx: 0.0,
        c: 1.0,
        d: 0.0,
        ty: 0.0,
    };
    tracks.move_by_oriented(&turn);
    let expected = before - std::f32::consts::FRAC_PI_2;
    let angle = tracks.angle().unwrap();
    assert!((angle.pos[0] - expected).abs() < 1e-4);
    tracks.last_boxes_oriented(&mut boxes);
    assert!((boxes.angle[0] - normalize_angle(expected)).abs() < 1e-4);
    let _ = base;
}

#[test]
fn direction_oriented_matches_axis_at_zero_and_penalizes_turning() {
    let mut tracks = Tracks::with_history_oriented(1, 4, false, true);
    tracks
        .add_oriented([0.0, 0.0, 20.0, 10.0, 0.0], 0.9, 0, 0, 0.0, NOISE)
        .unwrap();
    let mut obs = OrientedBoxes::default();
    obs.push([20.0, 0.0, 20.0, 10.0, 0.0]);
    tracks.observe_oriented(&[0], obs.as_ref(), &[0], 1.0);
    let mut dets = OrientedBoxes::default();
    dets.push([40.0, 20.0, 20.0, 10.0, 0.0]);
    let mut c = Candidates::default();
    c.reset(1);
    c.col.push(0);
    c.gain.push(1.0);
    c.finish_row();
    add_direction_oriented(
        &tracks,
        None,
        dets.as_ref(),
        Direction {
            per_radian: 0.5,
            steps: 1,
            min_shift: 0.0,
        },
        &mut DirectionScratch::default(),
        &mut c,
    );
    assert!(c.gain[0] < 1.0 && c.gain[0] > 0.0);

    // Axis-aligned tracks and boxes give the same penalty.
    let mut axis_tracks = Tracks::with_history(1, 4, false);
    axis_tracks
        .add([-10.0, -5.0, 10.0, 5.0], 0.9, 0, 0, 0.0, NOISE)
        .unwrap();
    let mut axis_obs = Boxes::default();
    axis_obs.push([10.0, -5.0, 30.0, 5.0]);
    axis_tracks.observe(&[0], axis_obs.as_ref(), &[0], 1.0);
    let mut axis_dets = Boxes::default();
    axis_dets.push([30.0, 15.0, 50.0, 25.0]);
    let mut ca = Candidates::default();
    ca.reset(1);
    ca.col.push(0);
    ca.gain.push(1.0);
    ca.finish_row();
    add_direction(
        &axis_tracks,
        None,
        axis_dets.as_ref(),
        Direction {
            per_radian: 0.5,
            steps: 1,
            min_shift: 0.0,
        },
        &mut DirectionScratch::default(),
        &mut ca,
    );
    assert!((c.gain[0] - ca.gain[0]).abs() < 1e-6);
    let _ = add_shape;
}

#[test]
fn oriented_state_round_trips_bit_for_bit() {
    let mut tracks = Tracks::with_history_oriented(3, 3, true, true);
    tracks
        .add_oriented([100.0, 100.0, 40.0, 20.0, 1.4], 0.9, 1, 0, 0.0, NOISE)
        .unwrap();
    tracks
        .add_oriented([300.0, 200.0, 10.0, 50.0, -0.7], 0.8, 2, 1, 0.0, NOISE)
        .unwrap();
    let mut dets = OrientedBoxes::default();
    dets.push([102.0, 101.0, 40.0, 20.0, normalize_angle(1.41)]);
    dets.push([298.0, 201.0, 50.0, 10.0, normalize_angle(-0.71)]);
    for frame in 1..6 {
        let time = f64::from(frame) * 0.05;
        tracks.predict(0.05, NOISE);
        tracks.correct_oriented(&[0, 1], dets.as_ref(), &[0, 1], &[1.0, 1.0], NOISE);
        tracks.observe_oriented(&[0, 1], dets.as_ref(), &[0, 1], time);
        for row in 0..2 {
            tracks.set_match(row, 0.9, 1, row as i32, time);
            tracks.det_index_mut()[row] = row as i32;
        }
        tracks.remember();
        dets.x1.clear();
        dets.y1.clear();
        dets.x2.clear();
        dets.y2.clear();
        dets.cx.clear();
        dets.cy.clear();
        dets.w.clear();
        dets.h.clear();
        dets.angle.clear();
        // Rebuild from the tracked state for a clean next frame.
        tracks.last_boxes_oriented(&mut dets);
    }
    let mut writer = Writer::new();
    tracks.encode_state(&mut writer);
    let bytes = writer.into_bytes();
    let mut reader = Reader::new(&bytes);
    let decoded = Tracks::decode_state(&mut reader, 3, 3, true, false).unwrap();
    reader.finish().unwrap();
    assert!(decoded.is_oriented());
    let mut writer2 = Writer::new();
    decoded.encode_state(&mut writer2);
    assert_eq!(writer2.into_bytes(), bytes);

    let mut reader3 = Reader::new(&bytes);
    let explicit = Tracks::decode_state_oriented(&mut reader3, 3, 3, true, false, true).unwrap();
    reader3.finish().unwrap();
    let mut writer3 = Writer::new();
    explicit.encode_state(&mut writer3);
    assert_eq!(writer3.into_bytes(), bytes);

    // Axis-aligned storage still encodes without the oriented extension.
    let mut axis = Tracks::with_history_oriented(2, 2, true, false);
    axis.add([0.0, 0.0, 10.0, 10.0], 0.9, 0, 0, 0.0, NOISE)
        .unwrap();
    let mut aw = Writer::new();
    axis.encode_state(&mut aw);
    let mut ar = Reader::new(aw.as_slice());
    let axis_decoded = Tracks::decode_state(&mut ar, 2, 2, true, false).unwrap();
    ar.finish().unwrap();
    assert!(!axis_decoded.is_oriented());
    assert!(axis_decoded.angle().is_none());
}

#[test]
fn oriented_history_reconfigure_and_removal_keep_angles() {
    let mut tracks = Tracks::with_history_oriented(4, 2, true, true);
    for i in 0..4 {
        tracks
            .add_oriented(
                [10.0 * i as f32, 0.0, 10.0, 20.0, 0.1 * i as f32],
                0.9,
                0,
                0,
                0.0,
                NOISE,
            )
            .unwrap();
    }
    let mut obs = OrientedBoxes::default();
    for i in 0..4 {
        obs.push([
            10.0 * i as f32 + 1.0,
            0.0,
            10.0,
            20.0,
            0.1 * i as f32 + 0.01,
        ]);
    }
    tracks.observe_oriented(&[0, 1, 2, 3], obs.as_ref(), &[0, 1, 2, 3], 1.0);
    tracks.remove(1);
    assert_eq!(tracks.len(), 3);
    assert_eq!(tracks.id(), [1, 3, 4]);
    assert!((tracks.observation_angle(0, 0) - 0.01).abs() < 1e-5);
    assert!((tracks.observation_angle(1, 0) - 0.21).abs() < 1e-5);
    tracks.reconfigure(5, 3, true);
    assert_eq!(tracks.capacity(), 5);
    let mut writer = Writer::new();
    tracks.encode_state(&mut writer);
    let mut reader = Reader::new(writer.as_slice());
    let decoded = Tracks::decode_state(&mut reader, 5, 3, true, false).unwrap();
    reader.finish().unwrap();
    let mut writer2 = Writer::new();
    decoded.encode_state(&mut writer2);
    assert_eq!(writer2.as_slice(), writer.as_slice());
    let _ = align_oriented;
    let _ = one_oriented;
}

#[test]
fn oriented_replay_equals_tracking_the_straight_path() {
    let missed = 6_u32;
    let angle0 = 1.5_f32;
    let angle_step = 0.04_f32;
    let mut tracked = Tracks::with_history_oriented(1, 1, true, true);
    let mut plain = Tracks::with_history_oriented(1, 0, false, true);
    for tracks in [&mut tracked, &mut plain] {
        tracks
            .add_oriented([100.0, 100.0, 40.0, 20.0, angle0], 0.9, 0, 0, 0.0, NOISE)
            .unwrap();
        let mut dets = OrientedBoxes::default();
        dets.push([
            103.0,
            100.0,
            40.0,
            20.0,
            normalize_angle(angle0 + angle_step),
        ]);
        tracks.predict(0.25, NOISE);
        tracks.correct_oriented(&[0], dets.as_ref(), &[0], &[1.0], NOISE);
    }
    let first = OrientedBoxes {
        cx: vec![103.0],
        cy: vec![100.0],
        w: vec![40.0],
        h: vec![20.0],
        angle: vec![normalize_angle(angle0 + angle_step)],
        x1: vec![0.0],
        y1: vec![0.0],
        x2: vec![0.0],
        y2: vec![0.0],
    };
    tracked.observe_oriented(&[0], first.as_ref(), &[0], 0.25);
    tracked.det_index_mut()[0] = 0;
    tracked.remember();
    for _ in 0..missed {
        tracked.predict(0.01, NOISE);
        tracked.det_index_mut()[0] = -1;
        tracked.remember();
    }
    let steps = missed + 1;
    let time = 0.25 + f64::from(steps) * 0.125;
    let final_angle = normalize_angle(angle0 + angle_step * (1.0 + steps as f32));
    let mut end = OrientedBoxes::default();
    end.push([103.0 + steps as f32, 100.0, 40.0, 20.0, final_angle]);
    tracked.rewind(&[0], end.as_ref(), &[0], time, NOISE);
    tracked.correct_oriented(&[0], end.as_ref(), &[0], &[1.0], NOISE);
    for i in 1..=steps {
        plain.predict(0.125, NOISE);
        let mut dets = OrientedBoxes::default();
        dets.push([
            103.0 + i as f32,
            100.0,
            40.0,
            20.0,
            normalize_angle(angle0 + angle_step * (1.0 + i as f32)),
        ]);
        plain.correct_oriented(&[0], dets.as_ref(), &[0], &[1.0], NOISE);
    }
    let a = tracked.angle().unwrap().pos[0];
    let b = plain.angle().unwrap().pos[0];
    assert!((a - b).abs() < 1e-3, "angles {a} {b}");
    assert!((tracked.cx().pos[0] - plain.cx().pos[0]).abs() < 1e-3);
    assert!((tracked.cy().pos[0] - plain.cy().pos[0]).abs() < 1e-3);
    assert!((tracked.w().pos[0] - plain.w().pos[0]).abs() < 1e-3);
    assert!((tracked.h().pos[0] - plain.h().pos[0]).abs() < 1e-3);
}
