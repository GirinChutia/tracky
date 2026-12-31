//! One test per rule of the engine.

// An empty result says all there is to say about it.
#![allow(clippy::assert_is_empty)]

mod common;

use common::*;
use tracky_engine::{ConstantVelocity, Error, Motion, Options, Plan, Spec, Term, dets, states};

/// The filter settings of a spec that has one.
fn kalman(spec: &mut Spec) -> &mut ConstantVelocity {
    match &mut spec.motion {
        Motion::ConstantVelocity(c) => c,
        other => panic!("no filter in {other:?}"),
    }
}

/// A config with one strong stage.
fn single(min_similarity: f32) -> Spec {
    Spec {
        stages: vec![stage(dets::STRONG, ALL, min_similarity)],
        ..spec()
    }
}

fn scored(mut spec: Spec, score: f32) -> (Spec, [f32; 6]) {
    spec.scores.weak = 0.0;
    spec.scores.strong = 0.0;
    spec.scores.new_track = 0.0;
    (spec, det(0.0, 0.0, 10.0, 10.0, score))
}

// Scores.

#[test]
fn every_score_limit_means_above() {
    let s = spec();
    let mut e = engine(&s);
    // Exactly at the strong level: weak, so it starts nothing.
    let rows = [
        det(0.0, 0.0, 10.0, 10.0, 0.6),
        det(20.0, 0.0, 30.0, 10.0, 0.1),
        det(40.0, 0.0, 50.0, 10.0, 0.0),
        det(60.0, 0.0, 70.0, 10.0, 0.61),
    ];
    let out = e.update(&flat(&rows), 0.0, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [3]);
    assert_eq!(e.stats().ignored_boxes, 2, "0.1 and 0.0");
}

#[test]
fn weak_detections_match_but_start_nothing() {
    let mut e = engine(&spec());
    assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
    let weak = det(0.0, 0.0, 10.0, 10.0, 0.3);
    let out = e
        .update(
            &flat(&[weak, det(50.0, 0.0, 60.0, 10.0, 0.3)]),
            0.1,
            None,
            None,
        )
        .unwrap();
    assert_eq!((&out.ids[..], &out.scores[..]), (&[1][..], &[0.3][..]));
    assert_eq!(e.stats().tracks_started, 1);
}

#[test]
fn a_new_track_needs_a_score_above_new_track() {
    let mut s = spec();
    s.scores.new_track = 0.8;
    let mut e = engine(&s);
    assert!(ids(&mut e, 0.0, &[det(0.0, 0.0, 10.0, 10.0, 0.8)]).is_empty());
    assert_eq!(ids(&mut e, 0.1, &[det(0.0, 0.0, 10.0, 10.0, 0.81)]), [1]);
    // Below new_track it still matches, being strong.
    assert_eq!(ids(&mut e, 0.2, &[det(0.0, 0.0, 10.0, 10.0, 0.7)]), [1]);

    // Even with a step below 0, a weak detection starts no track.
    s.scores.new_track = 0.2;
    s.scores.new_track_per_tenfold = -0.5;
    let mut e = engine(&s);
    assert!(ids(&mut e, 0.0, &[det(0.0, 0.0, 10.0, 10.0, 0.5)]).is_empty());
}

// Similarity.

#[test]
fn a_pair_must_be_above_the_minimum() {
    // IoU of the two boxes is exactly 0.5.
    let half = det(0.0, 0.0, 10.0, 5.0, 0.9);
    for (min, expected) in [(0.5, 2), (0.499, 1)] {
        let mut e = engine(&single(min));
        assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
        assert_eq!(ids(&mut e, 0.1, &[half]), [expected], "minimum {min}");
    }
}

#[test]
fn score_multiplies_the_similarity_once_per_term() {
    // Same box, so the similarity is the score to the number of Score terms.
    for (terms, min, matched) in [
        (1, 0.8, false),
        (1, 0.79, true),
        (2, 0.65, false),
        (2, 0.63, true),
        (0, 0.99, true),
    ] {
        let mut s = single(min);
        s.stages[0].similarity.extend(vec![Term::Score; terms]);
        let (s, row) = scored(s, 0.8);
        let mut e = engine(&s);
        assert_eq!(ids(&mut e, 0.0, &[row]), [1]);
        let expected = if matched { 1 } else { 2 };
        assert_eq!(ids(&mut e, 0.1, &[row]), [expected], "{terms} at {min}");
    }
}

#[test]
fn score_is_taken_from_the_right_detection() {
    // The stage takes a subset, so positions in it differ from input rows.
    let mut s = single(0.5);
    s.stages[0].similarity.push(Term::Score);
    s.scores.strong = 0.3;
    s.scores.new_track = 0.3;
    let mut e = engine(&s);
    assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
    let ignored = det(500.0, 0.0, 510.0, 10.0, 0.05);
    assert_eq!(ids(&mut e, 0.1, &[ignored, at(0.0)]), [1]);
}

#[test]
fn a_buffer_lets_boxes_apart_match() {
    for (buffer, expected) in [(0.0, 2), (0.5, 1)] {
        let mut s = single(0.1);
        s.stages[0].similarity = vec![Term::Iou { buffer }];
        let mut e = engine(&s);
        ids(&mut e, 0.0, &[at(0.0)]);
        assert_eq!(ids(&mut e, 0.1, &[at(12.0)]), [expected], "buffer {buffer}");
    }
}

#[test]
fn the_total_similarity_is_the_largest_possible() {
    let mut e = engine(&single(0.1));
    ids(&mut e, 0.0, &[at(0.0), at(5.0)]);
    // Detection 0 overlaps both, detection 1 only track 1. Taking the best
    // pair first would leave track 2 alone.
    let out = e
        .update(&flat(&[at(2.0), at(-4.0)]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(out.det_index, [1, 0]);
}

// Stages.

#[test]
fn a_stage_sees_only_what_earlier_stages_left() {
    let mut s = spec();
    s.stages = vec![
        stage(dets::STRONG, ALL, 0.1),
        stage(dets::STRONG | dets::WEAK, ALL, 0.1),
    ];
    let mut e = engine(&s);
    ids(&mut e, 0.0, &[at(0.0), at(100.0)]);
    // Stage 1 takes track 1 and detection 0. Stage 2 must not give either of
    // them a second partner, though the weak box overlaps track 1 better.
    let weak = det(0.0, 0.0, 10.0, 10.0, 0.5);
    let near = det(101.0, 0.0, 111.0, 10.0, 0.5);
    let out = e
        .update(&flat(&[at(1.0), weak, near]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(out.det_index, [0, 2]);
}

#[test]
fn stage_states_are_those_at_the_start_of_the_frame() {
    let mut s = spec();
    s.stages = vec![
        stage(dets::STRONG, ALL, 0.9),
        stage(dets::STRONG, states::CONFIRMED, 0.1),
    ];
    let mut e = engine(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    // Confirmed at the start: unmatched by stage 1, it is still confirmed for
    // stage 2.
    assert_eq!(ids(&mut e, 0.1, &[at(3.0)]), [1]);
    ids(&mut e, 0.2, &[]);
    // Lost at the start: stage 2 does not take it. Its prediction is between 3 and
    // 7, so the overlap is above stage 2's minimum and below stage 1's.
    assert_eq!(ids(&mut e, 0.3, &[at(9.0)]), [2]);
}

#[test]
fn a_stage_takes_only_its_states_and_detection_kinds() {
    let mut s = spec();
    s.lifecycle.confirm_hits = 2;
    s.stages = vec![stage(dets::WEAK, states::TENTATIVE, 0.1)];
    let mut e = verbose(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    let weak = det(0.0, 0.0, 10.0, 10.0, 0.5);
    let out = e.update(&flat(&[at(0.0), weak]), 0.1, None, None).unwrap();
    // The weak detection confirms track 1; the strong one is left to start 2.
    assert_eq!(
        (&out.ids[..], &out.det_index[..]),
        (&[1, 2][..], &[1, 0][..])
    );
    assert_eq!(out.states, [1, 0]);
    // Track 1 is confirmed now, so the stage no longer takes it.
    let out = e.update(&flat(&[weak]), 0.2, None, None).unwrap();
    assert_eq!(out.det_index, [-1, 0]);
}

// Classes.

#[test]
fn classes_must_agree_only_under_same_class() {
    let other = [0.0, 0.0, 10.0, 10.0, 0.9, 7.0];
    for (same_class, expected) in [(true, 2), (false, 1)] {
        let mut s = spec();
        s.same_class = same_class;
        let mut e = engine(&s);
        ids(&mut e, 0.0, &[at(0.0)]);
        let out = e.update(&flat(&[other]), 0.1, None, None).unwrap();
        assert_eq!(
            (&out.ids[..], &out.class_ids[..]),
            (&[expected][..], &[7][..])
        );
    }
}

#[test]
fn a_track_compares_the_class_of_its_latest_match() {
    let mut s = spec();
    s.same_class = false;
    let mut e = engine(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    let out = e
        .update(&[0.0, 0.0, 10.0, 10.0, 0.9, 3.0], 0.1, None, None)
        .unwrap();
    assert_eq!(out.class_ids, [3]);
}

/// With classes that never mix, one engine does what one engine per class does.
#[test]
fn classes_are_tracked_independently() {
    let mut s = spec();
    s.stages[1].similarity.push(Term::Score);
    for seed in 0..5 {
        let mut all = verbose(&s);
        let mut each = [
            Box::new(verbose(&s)),
            Box::new(verbose(&s)),
            Box::new(verbose(&s)),
        ];
        for (f, rows) in scene(seed, 100, 60, 3).iter().enumerate() {
            let time = f as f64 / 30.0;
            let out = all.update(rows, time, None, None).unwrap();
            let mut got: Vec<_> = (0..out.ids.len())
                .map(|i| {
                    (
                        out.class_ids[i],
                        out.states[i],
                        out.boxes[i].map(f32::to_bits),
                    )
                })
                .collect();
            let mut expected = Vec::new();
            for (class, e) in each.iter_mut().enumerate() {
                let rows: Vec<f32> = rows
                    .chunks(6)
                    .filter(|r| r[5] as usize == class)
                    .flatten()
                    .copied()
                    .collect();
                let out = e.update(&rows, time, None, None).unwrap();
                expected.extend((0..out.ids.len()).map(|i| {
                    (
                        out.class_ids[i],
                        out.states[i],
                        out.boxes[i].map(f32::to_bits),
                    )
                }));
            }
            got.sort_unstable();
            expected.sort_unstable();
            assert_eq!(got, expected, "seed {seed}, frame {f}");
        }
        assert!(all.stats().tracks_started > 80);
    }
}

// Life cycle.

#[test]
fn a_track_is_confirmed_after_enough_hits_counting_the_first() {
    let mut s = spec();
    s.lifecycle.confirm_hits = 3;
    let mut e = engine(&s);
    assert!(ids(&mut e, 0.0, &[at(0.0)]).is_empty());
    assert!(ids(&mut e, 0.1, &[at(0.0)]).is_empty());
    assert_eq!(ids(&mut e, 0.2, &[at(0.0)]), [1]);
    assert_eq!(e.tracks().hits(), [3]);
}

#[test]
fn a_tentative_track_is_removed_at_its_first_miss() {
    let mut s = spec();
    s.lifecycle.confirm_hits = 2;
    let mut e = verbose(&s);
    let out = e.update(&flat(&[at(0.0)]), 0.0, None, None).unwrap();
    assert_eq!((&out.ids[..], &out.states[..]), (&[1][..], &[0][..]));
    assert!(ids(&mut e, 0.1, &[]).is_empty());
    assert!(e.tracks().is_empty());
}

#[test]
fn a_lost_track_lasts_until_it_is_unseen_for_more_than_the_limit() {
    let mut s = spec();
    s.lifecycle.max_unseen_s = 0.3;
    let mut e = verbose(&s);
    // A large start time: 0.3 does not come out exact in f64.
    let start = 1.7e9;
    ids(&mut e, start, &[at(0.0)]);
    let out = e.update(&[], start + 0.3, None, None).unwrap();
    assert_eq!((&out.ids[..], &out.states[..]), (&[1][..], &[2][..]));
    assert_eq!(out.det_index, [-1]);
    assert!(ids(&mut e, start + 0.301, &[]).is_empty());
    assert!(e.tracks().is_empty());
}

#[test]
fn the_margin_is_a_microsecond() {
    for (late, kept) in [(5e-7, 1), (2e-6, 0)] {
        let mut e = verbose(&spec());
        ids(&mut e, 0.0, &[at(0.0)]);
        assert_eq!(ids(&mut e, 1.0 + late, &[]).len(), kept, "{late}");
    }
}

#[test]
fn zero_max_unseen_removes_at_the_first_miss() {
    let mut s = spec();
    s.lifecycle.max_unseen_s = 0.0;
    let mut e = verbose(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    // Sooner than the rounding margin.
    assert!(ids(&mut e, 1e-9, &[]).is_empty());
}

#[test]
fn a_lost_track_that_is_matched_is_confirmed_again() {
    let mut s = spec();
    s.lifecycle.confirm_hits = 2;
    let mut e = verbose(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    ids(&mut e, 0.1, &[at(0.0)]);
    ids(&mut e, 0.2, &[]);
    let out = e.update(&[], 0.3, None, None).unwrap();
    assert_eq!(out.states, [2], "lost stays lost");
    assert_eq!((out.age_s[0], out.unseen_s[0]), (0.3, 0.2));
    let out = e.update(&flat(&[at(0.0)]), 0.4, None, None).unwrap();
    assert_eq!((&out.states[..], &out.det_index[..]), (&[1][..], &[0][..]));
    assert_eq!((out.age_s[0], out.unseen_s[0]), (0.4, 0.0));
}

#[test]
fn only_confirmed_tracks_are_reported_unless_asked() {
    let mut s = spec();
    s.lifecycle.confirm_hits = 2;
    for (include, expected) in [
        (0, vec![1]),
        (states::TENTATIVE, vec![1, 3]),
        (states::LOST, vec![1, 2]),
    ] {
        let mut e = with_options(
            &s,
            Options {
                include,
                ..Options::default()
            },
        );
        ids(&mut e, 0.0, &[at(0.0), at(100.0)]);
        ids(&mut e, 0.1, &[at(0.0), at(100.0)]);
        assert_eq!(ids(&mut e, 0.2, &[at(0.0), at(200.0)]), expected);
    }
}

#[test]
fn new_tracks_start_in_input_order() {
    let mut e = engine(&spec());
    let out = e
        .update(&flat(&[at(100.0), at(0.0), at(50.0)]), 0.0, None, None)
        .unwrap();
    assert_eq!(out.ids, [1, 2, 3]);
    assert_eq!(out.det_index, [0, 1, 2]);
    assert_eq!(out.boxes[0], [100.0, 0.0, 110.0, 10.0]);
}

#[test]
fn removals_free_room_before_new_tracks_start() {
    let mut s = spec();
    s.lifecycle.max_tracks = 1;
    s.lifecycle.max_unseen_s = 0.0;
    let mut e = engine(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    assert_eq!(ids(&mut e, 0.1, &[at(100.0)]), [2]);
    assert_eq!(e.stats().tracks_evicted, 0);
}

#[test]
fn full_storage_evicts_the_longest_unseen_lost_track_then_refuses() {
    let mut s = spec();
    s.lifecycle.max_tracks = 3;
    s.lifecycle.max_unseen_s = 100.0;
    let mut e = verbose(&s);
    ids(&mut e, 0.0, &[at(0.0), at(100.0), at(200.0)]);
    // 2 and 3 were last seen at 0, 1 at 0.1.
    ids(&mut e, 0.1, &[at(0.0)]);
    ids(&mut e, 0.2, &[]);
    // Tie between 2 and 3: the lower id goes.
    assert_eq!(ids(&mut e, 0.3, &[at(300.0)]), [1, 3, 4]);
    assert_eq!(ids(&mut e, 0.4, &[at(300.0), at(400.0)]), [1, 4, 5]);
    // Now 1 is the only lost track; the second new one has no room.
    assert_eq!(
        ids(&mut e, 0.5, &[at(300.0), at(400.0), at(500.0), at(600.0)]),
        [4, 5, 6]
    );
    let stats = e.stats();
    assert_eq!(
        (
            stats.tracks_started,
            stats.tracks_evicted,
            stats.tracks_refused
        ),
        (6, 3, 1)
    );
}

// Motion.

#[test]
fn prediction_uses_the_time_elapsed() {
    for dt in [0.02, 1.0] {
        let mut e = engine(&spec());
        let start = 1.7e9;
        // 100 px/s.
        for f in 0..60 {
            let t = f64::from(f) / 30.0;
            assert_eq!(ids(&mut e, start + t, &[at(100.0 * t as f32)]), [1]);
        }
        // The last frame was at 59/30 s. Far from the last box, close to where
        // the track is heading.
        let t = 59.0 / 30.0 + dt;
        assert_eq!(ids(&mut e, start + t, &[at(100.0 * t as f32)]), [1], "{dt}");
    }
}

#[test]
fn a_prediction_that_leaves_the_usable_range_removes_the_track() {
    let mut s = spec();
    s.lifecycle.max_unseen_s = f64::INFINITY;
    let mut e = verbose(&s);
    for f in 0..10 {
        ids(&mut e, f64::from(f), &[at(5.0 * f as f32)]);
    }
    assert_eq!(ids(&mut e, 1000.0, &[]), [1], "far, but in range");
    assert!(ids(&mut e, 1e6, &[]).is_empty(), "beyond 1e6 px");
    assert!(e.tracks().is_empty());
}

#[test]
fn a_filter_that_overflows_removes_the_track() {
    let mut s = spec();
    s.lifecycle.max_unseen_s = f64::INFINITY;
    // The box of a resting track stays put; only the variances grow.
    for gap in [1e14, 1e300, f64::MAX] {
        let mut e = verbose(&s);
        ids(&mut e, 0.0, &[at(0.0)]);
        assert!(ids(&mut e, gap, &[]).is_empty(), "gap {gap}");
        assert!(e.tracks().is_empty());
    }
}

#[test]
fn only_the_unusable_track_is_removed() {
    let mut s = spec();
    s.lifecycle.max_unseen_s = f64::INFINITY;
    let mut e = verbose(&s);
    // Track 2 moves, track 1 and 3 rest.
    for f in 0..10 {
        let moving = at(500.0 + 5.0 * f as f32);
        ids(&mut e, f64::from(f), &[at(0.0), moving, at(100.0)]);
    }
    let out = e.update(&[], 1e6, None, None).unwrap();
    assert_eq!(out.ids, [1, 3]);
    assert!(out.boxes[1][0] > 99.0 && out.boxes[1][0] < 101.0);
}

// Time.

#[test]
fn time_must_be_finite_and_move_forward() {
    let mut e = engine(&spec());
    ids(&mut e, 5.0, &[at(0.0)]);
    for time in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = e.update(&[], time, None, None).unwrap_err();
        assert!(matches!(error, Error::TimeNotFinite { .. }));
    }
    for time in [5.0, 4.0] {
        assert_eq!(
            e.update(&[], time, None, None).unwrap_err(),
            Error::TimeNotAfter {
                time,
                previous: 5.0
            }
        );
    }
}

#[test]
fn skip_bad_time_skips_and_counts() {
    let options = Options {
        skip_bad_time: true,
        drop_invalid: true,
        ..Options::default()
    };
    let mut e = with_options(&spec(), options);
    ids(&mut e, 5.0, &[at(0.0)]);
    // The time is checked first, so the bad detection is not even counted.
    let bad = det(0.0, 0.0, 0.0, 0.0, 9.0);
    assert!(ids(&mut e, 5.0, &[at(0.0), bad]).is_empty());
    assert!(ids(&mut e, 1.0, &[at(0.0)]).is_empty());
    let stats = e.stats();
    assert_eq!(
        (stats.frames, stats.skipped_frames, stats.invalid_boxes),
        (1, 2, 0)
    );
    assert!(e.update(&[], f64::NAN, None, None).is_err());
}

#[test]
fn reset_forgets_tracks_and_time_but_not_ids_or_stats() {
    let mut e = engine(&spec());
    ids(&mut e, 5.0, &[at(0.0)]);
    e.reset();
    assert!(e.tracks().is_empty());
    assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [2]);
    assert_eq!((e.stats().frames, e.stats().tracks_started), (2, 2));
}

// Input.

#[test]
fn invalid_detections_are_refused_by_the_first_bad_row() {
    let good = at(0.0);
    let n = f32::NAN;
    let cases: [([f32; 6], &str); 12] = [
        (
            det(5.0, 5.0, 1.0, 9.0, 0.9),
            "is not a valid box: [5.0, 5.0, 1.0, 9.0]",
        ),
        (det(5.0, 5.0, 5.0, 9.0, 0.9), "is not a valid box"),
        (det(5.0, 5.0, 9.0, 5.0, 0.9), "is not a valid box"),
        (det(n, 5.0, 9.0, 9.0, 0.9), "is not a valid box: [NaN"),
        (det(5.0, 5.0, f32::INFINITY, 9.0, 0.9), "is not a valid box"),
        (det(-1.1e6, 5.0, 9.0, 9.0, 0.9), "is not a valid box"),
        (det(5.0, 5.0, 9.0, 1.1e6, 0.9), "is not a valid box"),
        (det(5.0, 5.0, 9.0, 9.0, 1.1), "has an invalid score: 1.1"),
        (det(5.0, 5.0, 9.0, 9.0, -0.1), "has an invalid score"),
        (det(5.0, 5.0, 9.0, 9.0, n), "has an invalid score: NaN"),
        (
            [5.0, 5.0, 9.0, 9.0, 0.9, 1.5],
            "has an invalid class_id: 1.5",
        ),
        (
            [5.0, 5.0, 9.0, 9.0, 0.9, 16_777_218.0],
            "has an invalid class_id",
        ),
    ];
    for (bad, message) in cases {
        let mut e = engine(&spec());
        let error = e
            .update(&flat(&[good, bad, bad]), 0.0, None, None)
            .unwrap_err();
        let text = error.to_string();
        assert!(text.starts_with(&format!("dets[1] {message}")), "{text}");
        assert!(text.contains("invalid='drop'"), "{text}");
    }
}

#[test]
fn values_at_the_limits_are_valid() {
    let mut e = engine(&spec());
    let rows = [
        [-1e6, -1e6, 1e6, 1e6, 1.0, 16_777_216.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, -16_777_216.0],
    ];
    let out = e.update(&flat(&rows), 0.0, None, None).unwrap();
    assert_eq!(out.class_ids, [16_777_216]);
}

#[test]
fn dropped_detections_are_counted_and_det_index_still_names_the_input_row() {
    let options = Options {
        drop_invalid: true,
        ..Options::default()
    };
    let mut e = with_options(&spec(), options);
    let bad = det(0.0, 0.0, 0.0, 0.0, 0.9);
    let rows = [bad, at(0.0), bad, at(100.0), bad];
    let out = e.update(&flat(&rows), 0.0, None, None).unwrap();
    assert_eq!(out.det_index, [1, 3]);
    let out = e
        .update(&flat(&[at(100.0), bad, at(0.0)]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.det_index, [2, 0]);
    assert_eq!(e.stats().invalid_boxes, 4);
    // A frame with nothing valid left is an empty frame.
    assert!(ids(&mut e, 0.2, &[bad]).is_empty());
}

#[test]
fn input_must_be_rows_of_six() {
    let mut e = engine(&spec());
    assert_eq!(
        e.update(&[1.0; 7], 0.0, None, None).unwrap_err(),
        Error::Shape { values: 7 }
    );
}

// Config.

#[test]
#[allow(clippy::type_complexity)]
fn a_plan_refuses_values_that_would_break_the_engine() {
    let cases: [(fn(&mut Spec), &str); 28] = [
        (
            |s| s.scores.strong = 1.5,
            "ScoreLevels.strong must be between 0 and 1, got 1.5",
        ),
        (|s| s.scores.weak = -0.1, "ScoreLevels.weak"),
        (|s| s.scores.new_track = f32::NAN, "ScoreLevels.new_track"),
        (
            |s| s.scores.weak = 0.7,
            "ScoreLevels.weak must not be above",
        ),
        (|s| kalman(s).position_noise = -1.0, "position_noise"),
        (
            |s| kalman(s).velocity_noise = f32::INFINITY,
            "velocity_noise",
        ),
        (|s| kalman(s).detection_noise = 0.0, "detection_noise"),
        (
            |s| kalman(s).start_position_noise = 2e6,
            "start_position_noise",
        ),
        (
            |s| kalman(s).start_velocity_noise = f32::NAN,
            "start_velocity_noise",
        ),
        (|s| s.stages.clear(), "at least one Match"),
        (|s| s.stages[1].dets = 0, "stages[1].dets"),
        (|s| s.stages[1].dets = 4, "stages[1].dets"),
        (|s| s.stages[0].tracks = 0, "stages[0].tracks"),
        (|s| s.stages[0].tracks = 16, "stages[0].tracks"),
        (|s| kalman(s).noise_score_scale = 0.0, "noise_score_scale"),
        (
            |s| kalman(s).noise_score_floor = f32::INFINITY,
            "noise_score_floor",
        ),
        (|s| s.lifecycle.reentry_unseen_s = -1.0, "reentry_unseen_s"),
        (|s| s.lifecycle.reentry_margin = 0.5, "reentry_margin"),
        (|s| s.lifecycle.reentry_min_pan = -1.0, "reentry_min_pan"),
        (|s| s.lifecycle.reentry_pan_tau_s = 0.0, "reentry_pan_tau_s"),
        (
            |s| s.stages[0].similarity = vec![Term::Score],
            "exactly one IoU, BBSI or Appearance, got 0",
        ),
        (
            |s| s.stages[0].similarity.push(IOU),
            "exactly one IoU, BBSI or Appearance, got 2",
        ),
        (
            |s| s.stages[0].similarity = vec![Term::Iou { buffer: -0.1 }],
            "buffer",
        ),
        (|s| s.stages[0].min_similarity = 1.0, "min_similarity"),
        (|s| s.stages[0].min_similarity = -0.1, "min_similarity"),
        (|s| s.lifecycle.confirm_hits = 0, "confirm_hits"),
        (|s| s.lifecycle.max_unseen_s = -1.0, "max_unseen_s"),
        (|s| s.lifecycle.max_tracks = 0, "max_tracks"),
    ];
    for (break_it, message) in cases {
        let mut s = spec();
        break_it(&mut s);
        let error = Plan::new(&s).expect_err(message).to_string();
        assert!(error.contains(message), "{error}");
    }
    let mut s = spec();
    s.lifecycle.max_unseen_s = f64::NAN;
    assert!(Plan::new(&s).is_err());
    let options = Options {
        include: states::CONFIRMED,
        ..Options::default()
    };
    let plan = Plan::new(&spec()).unwrap();
    assert!(tracky_engine::Engine::new(plan, options).is_err());
}

#[test]
fn reported_boxes_have_a_positive_size() {
    // Around 500,000 the spacing of `f32` is 0.03125, and around 1e6 it is 0.0625.
    let thin = [
        [500_000.0, 0.0, 500_000.03, 10.0],
        [-500_000.03, 0.0, -500_000.0, 10.0],
        [0.0, 999_999.94, 10.0, 1e6],
        [-10.0, -1e6, 0.0, -999_999.94],
        [0.0, 0.0, 1e-30, 1e-30],
        [-1e-30, -1e-30, 0.0, 0.0],
    ];
    let mut rows = Vec::new();
    for b in thin {
        assert!(b[2] > b[0] && b[3] > b[1]);
        rows.extend_from_slice(&b);
        rows.extend_from_slice(&[0.9, 0.0]);
    }
    let mut engine = verbose(&spec());
    for frame in 0..5 {
        // Seen for two frames, then lost.
        let seen: &[f32] = if frame < 2 { &rows } else { &[] };
        let out = engine
            .update(seen, f64::from(frame) / 30.0, None, None)
            .unwrap();
        assert!(out.boxes.len() >= thin.len());
        for b in &out.boxes {
            assert!(b[2] > b[0] && b[3] > b[1], "{b:?}");
        }
    }
}
