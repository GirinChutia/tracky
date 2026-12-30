//! Fading of lost tracks, as `docs/decisions/0006-tracky-preset.md` says. The numbers
//! are worked out by hand in each test.

mod common;

use common::*;
use tracky_engine::{
    AppearanceFloor, EmbeddingInput, Error, Memory, Motion, Plan, Spec, Term, dets, states,
};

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

/// A lost track whose pre-fade `IoU` meets the floor still uses the floor after fading lowered
/// its similarity below the floor's `min_iou`.
#[test]
fn a_faded_lost_track_uses_the_appearance_floor_before_fading() {
    // Track 1 is lost from t = 0.35 on. Track 2 stays confirmed. At t = 0.7 the single
    // detection D overlaps track 1 with IoU 0.538 (70 by 100 over 130 by 100) and track 2
    // with IoU 0.320 (48.5 by 100 over 151.5 by 100). Fading cuts track 1 to 0.538 * 0.5 =
    // 0.269, below track 2 and below the floor's min_iou of 0.5. Its look, however, still
    // matches D: the floor reads the pre-fade 0.538 > 0.5 and raises track 1 to 1.0.
    let look_a = [1.0_f32, 0.0, 0.0, 0.0];
    let look_b = [0.0_f32, 1.0, 0.0, 0.0];
    let first = [&look_a[..], &look_b[..]].concat();
    let second = look_b;
    let third = look_a;

    let cases = [
        // (fade seconds, appearance floor, winner)
        (1.0, true, 1_i64),
        (0.0, true, 1),  // no fading: the floor still raises track 1
        (1.0, false, 2), // no appearance: fading lets track 2 win
        (0.0, false, 1),
    ];
    for (fade_s, appearance, winner) in cases {
        let mut s = fading(fade_s, 0.5);
        s.motion = Motion::Stationary;
        if appearance {
            s.stages[0].floor = Some(AppearanceFloor {
                max_distance: 0.25,
                min_iou: 0.5,
            });
            s.memory = Some(Memory {
                keep: 0.9,
                by_score: false,
                refresh_s: 1.0,
            });
        }
        let mut e = engine(&s);
        let left = det(0.0, 0.0, 100.0, 100.0, 0.9);
        let right = det(81.5, 0.0, 181.5, 100.0, 0.9);
        let overlap = det(30.0, 0.0, 130.0, 100.0, 0.9);

        let out = e
            .update(
                &flat(&[left, right]),
                0.0,
                None,
                appearance.then_some(EmbeddingInput {
                    dim: 4,
                    values: &first,
                }),
            )
            .unwrap();
        assert_eq!(out.ids, [1, 2]);
        assert_eq!(
            e.update(
                &flat(&[right]),
                0.35,
                None,
                appearance.then_some(EmbeddingInput {
                    dim: 4,
                    values: &second,
                }),
            )
            .unwrap()
            .ids,
            [2]
        );
        let out = e
            .update(
                &flat(&[overlap]),
                0.7,
                None,
                appearance.then_some(EmbeddingInput {
                    dim: 4,
                    values: &third,
                }),
            )
            .unwrap();
        assert_eq!(
            out.ids,
            [winner],
            "fade_s {fade_s}, appearance {appearance}"
        );
        assert_eq!(out.det_index, [0]);
    }
}

#[test]
fn an_appearance_stage_does_not_fade_lost_tracks() {
    // Track 1 is lost at t = 0.1 and unseen for 20 s, far past the point where the factor
    // exp(-20) would drop its appearance similarity below any minimum. The appearance stage
    // ignores fading, so the look alone revives the track at a place its box never reaches.
    let mut s = fading(1.0, 0.5);
    s.stages.push(stage(dets::STRONG, states::LOST, 0.75));
    s.stages[1].similarity = vec![Term::Appearance];
    s.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s: 1.0,
    });
    let mut e = engine(&s);
    let look = [1.0_f32, 0.0];
    let out = e
        .update(
            &flat(&[det(0.0, 0.0, 100.0, 100.0, 0.9)]),
            0.0,
            None,
            Some(EmbeddingInput {
                dim: 2,
                values: &look,
            }),
        )
        .unwrap();
    assert_eq!(out.ids, [1]);
    e.update(&flat(&[]), 0.1, None, None).unwrap();
    let out = e
        .update(
            &flat(&[det(1000.0, 0.0, 1100.0, 100.0, 0.9)]),
            20.0,
            None,
            Some(EmbeddingInput {
                dim: 2,
                values: &look,
            }),
        )
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [0]);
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
