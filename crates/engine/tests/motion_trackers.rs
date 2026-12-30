//! One test per rule of the building blocks of `ocsort`, `cbiou` and `sfsort`.

// An empty result says all there is to say about it, and the expected numbers
// are exact.
#![allow(clippy::assert_is_empty, clippy::float_cmp)]

mod common;

use common::*;
use tracky_engine::{
    ConstantVelocity, Direction, Engine, Motion, Options, Plan, Spec, Term, dets, states,
};

/// A config with one strong stage and `motion`.
fn single(motion: Motion, min_similarity: f32) -> Spec {
    Spec {
        motion,
        stages: vec![stage(dets::STRONG, ALL, min_similarity)],
        ..spec()
    }
}

fn average(steps: u32) -> Motion {
    Motion::AverageVelocity { steps }
}

/// A 10 by 10 box with its top left corner at `(x, y)`.
fn at_xy(x: f32, y: f32) -> [f32; 6] {
    det(x, y, x + 10.0, y + 10.0, 0.9)
}

/// Centre x and its velocity of the first track.
fn x_and_speed(e: &Engine) -> (f32, f32) {
    let cx = e.tracks().cx();
    (cx.pos[0], cx.vel[0])
}

// Motion.

#[test]
fn average_velocity_spans_the_latest_observations() {
    let mut e = verbose(&single(average(2), 0.2));
    ids(&mut e, 0.0, &[at(0.0)]);
    assert_eq!(x_and_speed(&e), (5.0, 0.0), "one observation");
    ids(&mut e, 1.0, &[at(2.0)]);
    assert_eq!(x_and_speed(&e), (7.0, 2.0), "the one step it has");
    ids(&mut e, 2.0, &[at(8.0)]);
    assert_eq!(x_and_speed(&e), (13.0, 4.0), "(8 - 0) / 2");
    // A miss: it moves on, and keeps its speed.
    ids(&mut e, 3.0, &[]);
    assert_eq!(x_and_speed(&e), (17.0, 4.0));
    // Two steps back is x = 2 at time 1: divided by the time, not by 2.
    ids(&mut e, 4.0, &[at(14.0)]);
    assert_eq!(x_and_speed(&e), (19.0, 4.0), "(14 - 2) / 3");
    assert_eq!(e.tracks().id(), [1]);
}

#[test]
fn average_velocity_moves_sizes_down_to_the_smallest() {
    let mut e = verbose(&single(average(1), 0.0));
    ids(&mut e, 0.0, &[det(0.0, 0.0, 10.0, 10.0, 0.9)]);
    ids(&mut e, 1.0, &[det(0.0, 0.0, 4.0, 12.0, 0.9)]);
    assert_eq!(e.tracks().w().vel[0], -6.0);
    assert_eq!(e.tracks().h().vel[0], 2.0);
    ids(&mut e, 2.0, &[]);
    assert_eq!((e.tracks().w().pos[0], e.tracks().w().vel[0]), (0.01, 0.0));
    assert_eq!(e.tracks().h().pos[0], 14.0);
}

#[test]
fn a_stationary_track_stays_where_it_was_seen() {
    let mut e = verbose(&single(Motion::Stationary, 0.2));
    ids(&mut e, 0.0, &[at(0.0)]);
    ids(&mut e, 0.1, &[at(4.0)]);
    for time in [0.2, 0.9] {
        let out = e.update(&[], time, None, None).unwrap();
        assert_eq!(out.boxes, [[4.0, 0.0, 14.0, 10.0]]);
    }
    assert_eq!(x_and_speed(&e), (9.0, 0.0));
}

/// The config of [`spec`] with one stage and a replaying filter.
fn replaying(replay_gaps: bool) -> Spec {
    let mut s = single(
        Motion::ConstantVelocity(ConstantVelocity {
            replay_gaps,
            ..KALMAN
        }),
        0.1,
    );
    // The gaps below last seconds.
    s.lifecycle.max_unseen_s = 10.0;
    s
}

#[test]
fn a_replay_equals_a_track_seen_on_the_straight_path() {
    let options = Options {
        include: states::LOST,
        skip_bad_time: true,
        ..Options::default()
    };
    let mut gap = with_options(&replaying(true), options);
    let mut plain = with_options(&replaying(false), options);
    let mut full = with_options(&replaying(true), options);
    for (time, x) in [(0.0, 0.0), (1.0, 2.0)] {
        for e in [&mut gap, &mut plain, &mut full] {
            ids(e, time, &[at(x)]);
        }
    }
    for time in [2.0, 3.0] {
        ids(&mut gap, time, &[]);
        ids(&mut plain, time, &[]);
        // A skipped frame is not a miss.
        ids(&mut gap, 0.5, &[]);
    }
    for (time, x) in [(2.0, 5.0), (3.0, 8.0), (4.0, 11.0)] {
        ids(&mut full, time, &[at(x)]);
    }
    for e in [&mut gap, &mut plain] {
        assert_eq!(ids(e, 4.0, &[at(11.0)]), [1]);
    }
    let filter = |e: &Engine| {
        let t = e.tracks();
        [t.cx(), t.cy(), t.w(), t.h()].map(|c| [c.pos[0], c.vel[0], c.p_pp[0], c.p_vv[0]])
    };
    assert_eq!(filter(&gap), filter(&full));
    assert_ne!(filter(&gap), filter(&plain));

    // After the replay the next gap starts from there.
    ids(&mut gap, 5.0, &[]);
    ids(&mut full, 5.0, &[at(14.0)]);
    ids(&mut gap, 6.0, &[at(17.0)]);
    ids(&mut full, 6.0, &[at(17.0)]);
    assert_eq!(filter(&gap), filter(&full));
}

// Similarity.

#[test]
fn last_seen_compares_with_the_last_box() {
    for (term, expected) in [
        (Term::Iou { buffer: 0.0 }, 2),
        (Term::IouLastSeen { buffer: 0.0 }, 1),
    ] {
        let mut s = single(average(1), 0.2);
        s.stages[0].similarity = vec![term];
        let mut e = engine(&s);
        ids(&mut e, 0.0, &[at(0.0)]);
        // The first match has to work for both: nothing has moved yet.
        ids(&mut e, 0.1, &[at(5.0)]);
        // Predicted at x = 30 by now, last seen at x = 5.
        ids(&mut e, 0.6, &[]);
        assert_eq!(ids(&mut e, 0.7, &[at(5.0)]), [expected], "{term:?}");
    }
}

#[test]
fn last_seen_takes_a_buffer_and_a_subset_of_tracks() {
    for (buffer, expected) in [(0.0, 3), (0.5, 2)] {
        let mut s = single(Motion::Stationary, 0.1);
        s.stages = vec![stage(dets::STRONG, ALL, 0.9), stage(dets::STRONG, ALL, 0.1)];
        s.stages[1].similarity = vec![Term::IouLastSeen { buffer }];
        let mut e = engine(&s);
        ids(&mut e, 0.0, &[at(0.0), at(100.0)]);
        // Stage 1 takes track 1; only track 2 is left for stage 2.
        assert_eq!(
            ids(&mut e, 0.1, &[at(0.0), at(112.0)]),
            [1, expected],
            "buffer {buffer}"
        );
    }
}

#[test]
fn bbsi_follows_the_equations() {
    // IoU 1/3, both sides agree fully, centres 5 apart in a box of 15 by 10:
    // (1/3 - 0.2 + 2) / 3 = 0.7111.
    for (min, score, expected) in [
        (0.711, None, 1),
        (0.712, None, 2),
        (0.63, Some(Term::Score), 1),
        (0.65, Some(Term::Score), 2),
    ] {
        let mut s = single(Motion::Stationary, min);
        s.stages[0].similarity = vec![Term::Bbsi];
        s.stages[0].similarity.extend(score);
        let mut e = engine(&s);
        ids(&mut e, 0.0, &[at(0.0)]);
        assert_eq!(ids(&mut e, 0.1, &[at(5.0)]), [expected], "minimum {min}");
    }
}

#[test]
fn bbsi_leaves_boxes_apart_alone() {
    let mut s = single(Motion::Stationary, 1.0 / 3.0);
    s.stages[0].similarity = vec![Term::Bbsi];
    let mut e = engine(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    assert_eq!(ids(&mut e, 0.1, &[at(10.0)]), [2]);
}

// Preference.

/// Track 1 moves right by 4 per second. At time 2 it is offered a box straight
/// ahead of it and one a little closer to where it is predicted, to the side.
fn turn(per_radian: Option<f32>, min_similarity: f32) -> (Vec<i64>, Vec<i32>) {
    let mut s = single(average(1), min_similarity);
    s.stages[0].prefer = per_radian
        .map(|per_radian| Direction {
            per_radian,
            steps: 1,
            min_shift: 0.0,
        })
        .into_iter()
        .collect();
    let mut e = engine(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    s.stages[0].min_similarity = 0.2;
    ids(&mut e, 1.0, &[at(4.0)]);
    // IoU 0.538 and 0.527 with the predicted box at x = 8.
    let out = e
        .update(&flat(&[at_xy(8.0, 3.0), at_xy(4.9, 0.0)]), 2.0, None, None)
        .unwrap();
    (out.ids.clone(), out.det_index.clone())
}

#[test]
fn direction_chooses_among_the_allowed_pairs() {
    assert_eq!(turn(None, 0.2), (vec![1, 2], vec![0, 1]));
    assert_eq!(turn(Some(0.0), 0.2), (vec![1, 2], vec![0, 1]));
    assert_eq!(turn(Some(0.2), 0.2), (vec![1, 2], vec![1, 0]));
}

#[test]
fn direction_allows_no_pair_below_the_minimum() {
    // Frame 2 overlaps 6/14 = 0.43, above the minimum of 0.4.
    let (ids, det_index) = turn(Some(10.0), 0.4);
    assert_eq!((ids, det_index), (vec![1, 2], vec![1, 0]));
    let mut s = single(average(1), 0.6);
    s.stages[0].prefer = vec![Direction {
        per_radian: 10.0,
        steps: 1,
        min_shift: 0.0,
    }];
    let mut e = engine(&s);
    common::ids(&mut e, 0.0, &[at(0.0)]);
    assert_eq!(common::ids(&mut e, 1.0, &[at(4.0)]), [2]);
}

#[test]
fn direction_reads_the_tracks_of_a_later_stage() {
    let mut s = single(average(1), 0.2);
    s.stages = vec![stage(dets::STRONG, ALL, 0.9), stage(dets::STRONG, ALL, 0.2)];
    s.stages[1].prefer = vec![Direction {
        per_radian: 1.0,
        steps: 3,
        min_shift: 0.0,
    }];
    let mut e = engine(&s);
    ids(&mut e, 0.0, &[at(100.0), at(0.0)]);
    ids(&mut e, 1.0, &[at(100.0), at(4.0)]);
    // Track 1 is matched by stage 1, so track 2 is the only row of stage 2.
    let out = e
        .update(
            &flat(&[at(100.0), at_xy(8.0, 3.0), at_xy(4.9, 0.0)]),
            2.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.ids, [1, 2, 3]);
    assert_eq!(out.det_index, [0, 2, 1]);
}

#[test]
fn a_short_track_direction_decides_nothing_with_min_shift() {
    // The track moves 0.5 px, which is 0.05 of its 10 px box, so with a minimum
    // shift of 0.3 it has no direction. Box A overlaps the predicted box more
    // (0.270 against 0.250), but off to the side. Box B is straight ahead, and
    // only the track's direction can prefer it.
    fn pick(min_shift: f32) -> Vec<i32> {
        let mut s = single(Motion::Stationary, 0.2);
        s.stages[0].prefer = vec![Direction {
            per_radian: 1.0,
            steps: 1,
            min_shift,
        }];
        let mut e = engine(&s);
        ids(&mut e, 0.0, &[at_xy(0.0, 0.0)]);
        ids(&mut e, 1.0, &[at_xy(0.5, 0.0)]);
        let out = e
            .update(&flat(&[at_xy(2.0, 5.0), at_xy(6.5, 0.0)]), 2.0, None, None)
            .unwrap();
        // The other box is strong and unmatched, so it starts track 2.
        assert_eq!(out.ids, [1, 2]);
        out.det_index.clone()
    }
    assert_eq!(pick(0.0), [1, 0]);
    assert_eq!(pick(0.3), [0, 1]);
}

// Levels that follow the number of objects.

/// `count` detections far from each other and from `at(0.0)`, above the weak
/// level and too low to start anything.
fn others(count: usize) -> Vec<[f32; 6]> {
    (0..count)
        .map(|k| {
            det(
                100.0 * (k + 1) as f32,
                0.0,
                100.0 * (k + 1) as f32 + 10.0,
                10.0,
                0.2,
            )
        })
        .collect()
}

#[test]
fn the_strong_level_follows_the_number_of_objects() {
    for (crowd, expected) in [(0, 0), (8, 0), (9, 1)] {
        let mut s = spec();
        s.scores.strong = 0.5;
        s.scores.new_track = 0.5;
        s.scores.strong_per_tenfold = -0.2;
        s.scores.new_track_per_tenfold = -0.2;
        let mut e = engine(&s);
        // Ignored detections are not objects.
        let ignored = det(5000.0, 0.0, 5010.0, 10.0, 0.05);
        let mut rows = vec![det(0.0, 0.0, 10.0, 10.0, 0.305), ignored];
        rows.extend(others(crowd));
        assert_eq!(ids(&mut e, 0.0, &rows).len(), expected, "{crowd} others");
    }
}

#[test]
fn new_track_follows_it_but_stays_at_least_strong() {
    // With 10 objects: new_track = 0.6 + 0.2, or clamped up to strong = 0.6.
    for (step, score, expected) in [(0.2, 0.79, 0), (0.2, 0.81, 1), (-0.5, 0.61, 1)] {
        let mut s = spec();
        s.scores.new_track_per_tenfold = step;
        let mut e = engine(&s);
        let mut rows = vec![det(0.0, 0.0, 10.0, 10.0, score)];
        rows.extend(others(9));
        assert_eq!(ids(&mut e, 0.0, &rows).len(), expected, "{step} {score}");
    }
    // Below strong to begin with.
    let mut s = spec();
    s.scores.new_track = 0.3;
    s.scores.new_track_per_tenfold = 0.1;
    let mut e = engine(&s);
    assert!(ids(&mut e, 0.0, &[det(0.0, 0.0, 10.0, 10.0, 0.6)]).is_empty());
}

#[test]
fn the_minimum_similarity_follows_the_number_of_objects() {
    // IoU of the two boxes is exactly 0.5, and 0.45 + 0.1 is above it.
    for (crowd, expected) in [(0, 1), (9, 2)] {
        let mut s = single(Motion::Stationary, 0.45);
        s.stages[0].min_similarity_per_tenfold = 0.1;
        let mut e = engine(&s);
        ids(&mut e, 0.0, &[at(0.0)]);
        let mut rows = vec![det(0.0, 0.0, 10.0, 5.0, 0.9)];
        rows.extend(others(crowd));
        assert_eq!(ids(&mut e, 0.1, &rows), [expected], "{crowd} others");
    }
}

#[test]
fn the_minimum_similarity_is_clamped() {
    // Down to 1/3 with BBSI, where boxes apart still do not match, and to just
    // below 1 upwards, where only the same box does.
    for (measure, step, x, expected) in [
        (Term::Bbsi, -1.0, 10.0, 2),
        (Term::Bbsi, -1.0, 9.0, 1),
        (Term::Iou { buffer: 0.0 }, 1.0, 0.0, 1),
        (Term::Iou { buffer: 0.0 }, 1.0, 0.01, 2),
    ] {
        let mut s = single(Motion::Stationary, 0.5);
        s.stages[0].similarity = vec![measure];
        s.stages[0].min_similarity_per_tenfold = step;
        let mut e = engine(&s);
        ids(&mut e, 0.0, &[at(0.0)]);
        let mut rows = vec![at(x)];
        rows.extend(others(9));
        assert_eq!(ids(&mut e, 0.1, &rows), [expected], "{measure:?} {x}");
    }
}

// The edge of the image.

fn edged(edge_unseen_s: f64) -> Spec {
    let mut s = single(Motion::Stationary, 0.2);
    s.lifecycle.edge_margin = 0.125;
    s.lifecycle.edge_unseen_s = edge_unseen_s;
    s.image_size = Some((80.0, 160.0));
    s
}

/// The ids still held at `time` after one frame at time 0.
fn kept(spec: &Spec, rows: &[[f32; 6]], time: f64) -> Vec<i64> {
    let mut e = verbose(spec);
    ids(&mut e, 0.0, rows);
    ids(&mut e, time, &[])
}

#[test]
fn lost_tracks_at_the_edge_have_their_own_time() {
    // The margins are 10 pixels on the left and right, 20 at the top and bottom.
    // Centres: just inside each margin, then exactly on it.
    let rows = [
        at_xy(4.5, 50.0),
        at_xy(65.5, 50.0),
        at_xy(30.0, 14.5),
        at_xy(30.0, 135.5),
        at_xy(5.0, 75.0),
        at_xy(65.0, 90.0),
        at_xy(50.0, 15.0),
        at_xy(15.0, 135.0),
    ];
    assert_eq!(kept(&edged(0.5), &rows, 0.5), [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(kept(&edged(0.5), &rows, 0.6), [5, 6, 7, 8]);
    assert_eq!(kept(&edged(0.5), &rows, 1.1), [0_i64; 0]);
    // 0 removes at the first miss, and the time may also be longer.
    assert_eq!(kept(&edged(0.0), &rows, 0.01), [5, 6, 7, 8]);
    assert_eq!(kept(&edged(2.0), &rows, 1.5), [1, 2, 3, 4]);
}

#[test]
fn the_edge_is_judged_by_the_last_box() {
    // Moving left at 20 pixels a second: predicted near the edge, seen inside.
    let mut s = edged(0.0);
    s.motion = average(1);
    let mut e = verbose(&s);
    ids(&mut e, 0.0, &[at_xy(20.0, 50.0)]);
    ids(&mut e, 0.1, &[at_xy(18.0, 50.0)]);
    assert_eq!(ids(&mut e, 0.9, &[]), [1]);
}

// Config.

#[test]
#[allow(clippy::type_complexity)]
fn a_plan_refuses_bad_values_of_the_new_blocks() {
    fn prefer(s: &mut Spec, per_radian: f32, steps: u32) {
        s.stages[0].prefer = vec![Direction {
            per_radian,
            steps,
            min_shift: 0.0,
        }];
    }
    let cases: [(fn(&mut Spec), &str); 25] = [
        (|s| s.motion = average(0), "AverageVelocity.steps"),
        (|s| s.motion = average(31), "AverageVelocity.steps"),
        (|s| s.scores.strong_per_tenfold = 1.5, "strong_per_tenfold"),
        (
            |s| s.scores.new_track_per_tenfold = f32::NAN,
            "new_track_per_tenfold",
        ),
        (|s| s.scores.new_track = 0.5, "new_track must not be below"),
        (
            |s| s.stages[0].similarity.push(Term::Bbsi),
            "IoU, BBSI or Appearance, got 2",
        ),
        (
            |s| {
                let term = Term::IouLastSeen { buffer: 0.0 };
                s.stages[0].similarity.push(term);
            },
            "IoU, BBSI or Appearance, got 2",
        ),
        (
            |s| s.stages[0].similarity = vec![Term::IouLastSeen { buffer: f32::NAN }],
            "buffer",
        ),
        (
            |s| s.stages[0].similarity = vec![Term::Bbsi],
            "stages[0].min_similarity must be at least 1/3 with BBSI",
        ),
        (
            |s| s.stages[1].min_similarity_per_tenfold = -1.5,
            "stages[1].min_similarity_per_tenfold",
        ),
        (|s| prefer(s, -0.1, 3), "per_radian"),
        (|s| prefer(s, 10.5, 3), "per_radian"),
        (|s| prefer(s, 0.2, 0), "Direction.steps"),
        (|s| prefer(s, 0.2, 31), "Direction.steps"),
        (
            |s| {
                prefer(s, 0.2, 3);
                s.stages[0].prefer[0].min_shift = f32::NAN;
            },
            "Direction.min_shift",
        ),
        (
            |s| {
                prefer(s, 0.2, 3);
                let first = s.stages[0].prefer[0];
                s.stages[0].prefer.push(first);
            },
            "at most one Direction",
        ),
        (|s| s.lifecycle.edge_margin = 0.5, "edge_margin"),
        (|s| s.lifecycle.edge_margin = -0.1, "edge_margin"),
        (|s| s.lifecycle.edge_margin = f64::NAN, "edge_margin"),
        (|s| s.lifecycle.edge_unseen_s = -1.0, "edge_unseen_s"),
        (|s| s.lifecycle.edge_unseen_s = f64::NAN, "edge_unseen_s"),
        (|s| s.image_size = Some((0.0, 10.0)), "image_size"),
        (|s| s.image_size = Some((10.0, f64::INFINITY)), "image_size"),
        (|s| s.image_size = Some((f64::NAN, 10.0)), "image_size"),
        (
            |s| s.lifecycle.edge_margin = 0.1,
            "needs Tracker(..., image_size=",
        ),
    ];
    for (break_it, message) in cases {
        let mut s = spec();
        break_it(&mut s);
        let error = Plan::new(&s).expect_err(message).to_string();
        assert!(error.contains(message), "{error}");
    }

    // The limits themselves are fine.
    let mut s = spec();
    s.motion = average(30);
    s.scores.new_track = 0.5;
    s.scores.strong_per_tenfold = -1.0;
    s.stages[0].similarity = vec![Term::Bbsi];
    s.stages[0].min_similarity = 1.0 / 3.0;
    s.stages[0].min_similarity_per_tenfold = 1.0;
    prefer(&mut s, 10.0, 30);
    assert!(Plan::new(&s).is_ok());
}

#[test]
fn settings_at_their_boundaries_work() {
    // Weak and strong are the same setting, and a crowd pulls them apart.
    let mut s = spec();
    s.scores.weak = 0.6;
    s.scores.strong_per_tenfold = 0.2;
    s.stages = vec![stage(dets::WEAK, ALL, 0.1)];
    let mut e = engine(&s);
    ids(&mut e, 0.0, &[at(0.0)]);
    let mut rows = vec![det(0.0, 0.0, 10.0, 10.0, 0.7)];
    rows.extend((0..9).map(|k| {
        det(
            100.0 * (k + 1) as f32,
            0.0,
            100.0 * (k + 1) as f32 + 10.0,
            10.0,
            0.65,
        )
    }));
    let out = e.update(&flat(&rows), 0.1, None, None).unwrap();
    assert_eq!((&out.ids[..], &out.det_index[..]), (&[1][..], &[0][..]));

    // Images of any size.
    for size in [1e-9, 1e308] {
        let mut s = edged(1.0);
        s.image_size = Some((size, size));
        assert!(Plan::new(&s).is_ok());
    }
    let mut s = edged(1.0);
    s.image_size = Some((1e308, 1e308));
    assert_eq!(
        kept(&s, &[at_xy(30.0, 50.0)], 0.5),
        [1],
        "near the left side"
    );

    // Only tracks near the edge are ever lost.
    let mut s = edged(1.0);
    s.lifecycle.max_unseen_s = 0.0;
    assert_eq!(kept(&s, &[at_xy(0.0, 50.0), at_xy(30.0, 50.0)], 0.5), [1]);
}
