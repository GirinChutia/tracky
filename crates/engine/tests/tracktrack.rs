//! Track-Aware Initialization: `Lifecycle.new_track_max_iou`, with hand-checked numbers.

mod common;

use common::*;
use tracky_engine::{Error, Motion, Plan, Spec, dets};

fn track_aware(max_iou: f32) -> Spec {
    let mut s = Spec {
        motion: Motion::Stationary,
        stages: vec![stage(dets::STRONG, ALL, 0.2)],
        ..spec()
    };
    s.lifecycle.new_track_max_iou = max_iou;
    s
}

#[test]
fn suppresses_a_new_detection_overlapping_an_active_track() {
    for (max_iou, expected) in [(1.0, vec![1, 2]), (0.5, vec![1])] {
        let s = track_aware(max_iou);
        let mut e = engine(&s);
        assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
        let rows = [at(0.0), det(0.5, 0.0, 10.5, 10.0, 0.8)];
        assert_eq!(ids(&mut e, 0.1, &rows), expected, "max_iou {max_iou}");
        assert_eq!(e.tracks().len(), expected.len());
    }
}

#[test]
fn considers_new_detections_from_highest_score_down() {
    let s = track_aware(0.5);
    // The higher-score detection comes second in the input; it starts the track.
    let mut e = engine(&s);
    let rows = [
        det(0.5, 0.0, 10.5, 10.0, 0.8),
        det(0.0, 0.0, 10.0, 10.0, 0.95),
    ];
    let out = e.update(&flat(&rows), 0.0, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [1]);

    // Equal scores break ties by ascending detection index.
    let mut e = engine(&s);
    let rows = [
        det(0.0, 0.0, 10.0, 10.0, 0.9),
        det(0.5, 0.0, 10.5, 10.0, 0.9),
    ];
    let out = e.update(&flat(&rows), 0.0, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [0]);
}

#[test]
fn same_class_limits_which_tracks_suppress_a_new_detection() {
    for (same_class, expected) in [(true, vec![1, 2]), (false, vec![1])] {
        let mut s = track_aware(0.5);
        s.same_class = same_class;
        let mut e = engine(&s);
        assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
        let matched = det(0.0, 0.0, 10.0, 10.0, 0.95);
        let other = [0.5, 0.0, 10.5, 10.0, 0.8, 1.0];
        let out = e.update(&flat(&[matched, other]), 0.1, None, None).unwrap();
        assert_eq!(out.ids, expected, "same_class {same_class}");
    }
}

#[test]
fn checks_the_post_update_track_box() {
    for (max_iou, expected) in [(1.0, vec![1, 2]), (0.5, vec![1])] {
        let s = track_aware(max_iou);
        let mut e = engine(&s);
        assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
        // The predicted box is [0, 10] and matches [5, 15] with IoU 1/3. The corrected
        // box is [5, 15]; [8, 18] overlaps the predicted one by 0.111 but the corrected
        // one by 0.538, above 0.5.
        let rows = [
            det(5.0, 0.0, 15.0, 10.0, 0.9),
            det(8.0, 0.0, 18.0, 10.0, 0.8),
        ];
        assert_eq!(ids(&mut e, 0.1, &rows), expected, "max_iou {max_iou}");
    }
}

#[test]
fn lost_tracks_do_not_suppress_new_tracks() {
    let mut s = track_aware(0.2);
    // IoU 1/3 is below the stage minimum, so the track becomes lost and the detection
    // stays a new-track candidate.
    s.stages = vec![stage(dets::STRONG, ALL, 0.9)];
    let mut e = verbose(&s);
    assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
    let out = e
        .update(&flat(&[det(5.0, 0.0, 15.0, 10.0, 0.9)]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(out.states, [2, 1], "track 1 lost, track 2 confirmed");
    assert_eq!(e.tracks().len(), 2);
}

#[test]
fn rejects_new_track_max_iou_outside_its_range() {
    for value in [0.0, -0.1, 1.1] {
        let s = track_aware(value);
        assert_eq!(
            Plan::new(&s).err(),
            Some(Error::NewTrackMaxIou { value }),
            "{value}"
        );
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let s = track_aware(value);
        assert!(matches!(
            Plan::new(&s).err(),
            Some(Error::NewTrackMaxIou { .. })
        ));
    }
    for value in [f32::MIN_POSITIVE, 0.5, 1.0] {
        let s = track_aware(value);
        assert!(Plan::new(&s).is_ok(), "{value}");
    }
}
