//! Fading of lost tracks, as `docs/decisions/0006-tracky-preset.md` says. The numbers
//! are worked out by hand in each test.

mod common;

use common::*;
use tracky_engine::{Error, Motion, Plan, Spec, dets};

/// Changes one value of a spec, for the refusal tests.
type Breaker = fn(&mut Spec);

/// Stationary tracks, one strong stage on `IoU` with a minimum of 0.2. Lost tracks are kept
/// for 20 seconds and fade over one second down to `fade_to`, or not at all for 0.
fn fading(fade_s: f64, fade_to: f32) -> Spec {
    let mut s = spec();
    s.motion = Motion::Stationary;
    s.stages = vec![stage(dets::STRONG, ALL, 0.2)];
    s.lifecycle.confirm_hits = 1;
    s.lifecycle.max_unseen_s = 20.0;
    s.lifecycle.fade_s = fade_s;
    s.lifecycle.fade_to = fade_to;
    s
}

#[test]
fn a_faded_lost_track_loses_a_detection_it_wins_without_fading() {
    // Track 1 is lost from t = 0.5 on. Track 2 is still matched.
    // At t = 1 the one detection D overlaps track 1 with IoU 0.818 (90 by 100 over 110 by 100)
    // and track 2 with IoU 0.538 (70 by 100 over 130 by 100).
    // Track 1 has been unseen for 1 s, so with fade_s 1 its value is 0.818 * e^-1 = 0.301:
    // above the minimum of 0.2, below 0.538. Without fading it wins.
    let left = det(0.0, 0.0, 100.0, 100.0, 0.9);
    let right = det(40.0, 0.0, 140.0, 100.0, 0.9);
    let overlap = det(10.0, 0.0, 110.0, 100.0, 0.9);

    let mut plain = engine(&fading(0.0, 0.0));
    let mut fade = engine(&fading(1.0, 0.0));
    for e in [&mut plain, &mut fade] {
        assert_eq!(
            e.update(&flat(&[left, right]), 0.0, None, None)
                .unwrap()
                .ids,
            [1, 2]
        );
        assert_eq!(e.update(&flat(&[right]), 0.5, None, None).unwrap().ids, [2]);
    }

    let out = plain.update(&flat(&[overlap]), 1.0, None, None).unwrap();
    assert_eq!(out.ids, [1], "without fading the lost track takes it");
    let out = fade.update(&flat(&[overlap]), 1.0, None, None).unwrap();
    assert_eq!(out.ids, [2], "with fading the confirmed track takes it");
    assert_eq!(out.det_index, [0]);
}

#[test]
fn a_long_lost_track_is_revived_only_above_iou_0_4() {
    // Factor 0.5 after 20 s: IoU 0.418 (59 over 141) gives 0.209, above 0.2; IoU 0.389
    // (56 over 144) gives 0.194, below. The second starts a new track instead.
    for (x, revived) in [(41.0, true), (44.0, false)] {
        let mut e = engine(&fading(1.0, 0.5));
        assert_eq!(
            e.update(&flat(&[det(0.0, 0.0, 100.0, 100.0, 0.9)]), 0.0, None, None)
                .unwrap()
                .ids,
            [1]
        );
        // A frame without detections makes the track lost, so that it fades from here on.
        e.update(&flat(&[]), 1.0, None, None).unwrap();
        let again = det(x, 0.0, x + 100.0, 100.0, 0.9);
        let out = e.update(&flat(&[again]), 20.0, None, None).unwrap();
        assert_eq!(out.ids, [if revived { 1 } else { 2 }], "shift {x}");
    }
}

#[test]
fn a_zero_fade_time_changes_nothing() {
    // With fade_s 0 the same scene as above gives the plain result: the lost track wins.
    let mut e = engine(&fading(0.0, 0.5));
    assert_eq!(
        e.update(&flat(&[det(0.0, 0.0, 100.0, 100.0, 0.9)]), 0.0, None, None)
            .unwrap()
            .ids,
        [1]
    );
    e.update(&flat(&[]), 1.0, None, None).unwrap();
    let out = e
        .update(
            &flat(&[det(41.0, 0.0, 141.0, 100.0, 0.9)]),
            20.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.ids, [1]);
}

#[test]
fn bad_fading_values_are_refused() {
    let cases: [(Breaker, &str); 6] = [
        (|s| s.lifecycle.fade_s = -1.0, "Lifecycle.fade_s"),
        (|s| s.lifecycle.fade_s = f64::NAN, "Lifecycle.fade_s"),
        (|s| s.lifecycle.fade_s = f64::INFINITY, "Lifecycle.fade_s"),
        (|s| s.lifecycle.fade_to = -0.1, "Lifecycle.fade_to"),
        (|s| s.lifecycle.fade_to = 1.5, "Lifecycle.fade_to"),
        (|s| s.lifecycle.fade_to = f32::NAN, "Lifecycle.fade_to"),
    ];
    for (break_it, message) in cases {
        let mut s = fading(1.0, 0.5);
        break_it(&mut s);
        let error: Error = Plan::new(&s).expect_err(message);
        assert!(error.to_string().contains(message), "{error}");
    }
    // The edges are allowed.
    assert!(Plan::new(&fading(1e-9, 0.0)).is_ok());
    assert!(Plan::new(&fading(0.0, 1.0)).is_ok());
}
