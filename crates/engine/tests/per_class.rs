//! Per-class overrides and class groups.

mod common;

use common::*;
use tracky_engine::{ClassOverride, Error, Lifecycle, Motion, Plan, ScoreLevels, Spec, dets};

fn one_level() -> ScoreLevels {
    ScoreLevels {
        strong: 0.5,
        weak: 0.5,
        new_track: 0.5,
        strong_per_tenfold: 0.0,
        new_track_per_tenfold: 0.0,
    }
}

fn simple() -> Spec {
    Spec {
        scores: one_level(),
        motion: Motion::Stationary,
        stages: vec![stage(dets::STRONG, ALL, 0.2)],
        lifecycle: Lifecycle {
            confirm_hits: 1,
            max_unseen_s: 1.0,
            new_track_max_iou: 1.0,
            max_tracks: 100,
            edge_margin: 0.0,
            edge_unseen_s: 1.0,
            fade_s: 0.0,
            fade_to: 0.5,
            reentry_unseen_s: 0.0,
            reentry_margin: 0.0,
            reentry_min_pan: 0.35,
            reentry_pan_tau_s: 3.0,
        },
        ..spec()
    }
}

fn det_of(x: f32, score: f32, class_id: f32) -> [f32; 6] {
    [x, 0.0, x + 100.0, 100.0, score, class_id]
}

fn out_ids(engine: &mut tracky_engine::Engine, time: f64, rows: &[[f32; 6]]) -> Vec<i64> {
    engine
        .update(&flat(rows), time, None, None)
        .expect("accepted")
        .ids
        .clone()
}

fn out_classes(engine: &mut tracky_engine::Engine, time: f64, rows: &[[f32; 6]]) -> Vec<i32> {
    engine
        .update(&flat(rows), time, None, None)
        .expect("accepted")
        .class_ids
        .clone()
}

#[test]
fn per_class_scores_change_which_detections_are_strong_and_start_tracks() {
    let mut s = simple();
    s.per_class = vec![
        ClassOverride {
            class_id: 1,
            strong: Some(0.8),
            weak: Some(0.8),
            new_track: Some(0.95),
            ..ClassOverride::default()
        },
        ClassOverride {
            class_id: 2,
            new_track: Some(0.9),
            ..ClassOverride::default()
        },
    ];
    let mut e = engine(&s);
    assert_eq!(
        out_ids(
            &mut e,
            0.0,
            &[
                det_of(0.0, 0.7, 0.0),
                det_of(200.0, 0.7, 1.0),
                det_of(400.0, 0.8, 2.0),
            ],
        ),
        [1]
    );
    assert_eq!(e.stats().ignored_boxes, 1);
    let out = e
        .update(
            &flat(&[det_of(600.0, 0.85, 1.0), det_of(800.0, 0.95, 2.0)]),
            0.1,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.ids, [2]);
    assert_eq!(out.class_ids, [2]);
}

#[test]
fn per_class_strong_level_is_used_for_memory_weights() {
    let mut s = simple();
    s.per_class = vec![ClassOverride {
        class_id: 1,
        strong: Some(0.8),
        weak: Some(0.8),
        new_track: Some(0.8),
        ..ClassOverride::default()
    }];
    let mut e = engine(&s);
    let _ = out_ids(&mut e, 0.0, &[det_of(0.0, 0.9, 1.0)]);
    // A weak detection of class 1 is not strong there, so it never starts a track.
    let out = e
        .update(&flat(&[det_of(0.0, 0.7, 1.0)]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.ids, Vec::<i64>::new());
}

#[test]
fn per_class_confirm_hits_are_used_at_start_and_on_match() {
    let mut s = simple();
    s.lifecycle.confirm_hits = 1;
    s.per_class = vec![ClassOverride {
        class_id: 1,
        confirm_hits: Some(2),
        ..ClassOverride::default()
    }];
    let mut e = verbose(&s);
    let out = e
        .update(
            &flat(&[det_of(0.0, 0.9, 0.0), det_of(200.0, 0.9, 1.0)]),
            0.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(out.states, [1, 0]);
    let out = e
        .update(
            &flat(&[det_of(0.0, 0.9, 0.0), det_of(200.0, 0.9, 1.0)]),
            0.1,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out.states, [1, 1]);
}

#[test]
fn per_class_max_unseen_removes_only_its_class() {
    let mut s = simple();
    s.lifecycle.max_unseen_s = 1.0;
    s.per_class = vec![ClassOverride {
        class_id: 1,
        max_unseen_s: Some(0.0),
        ..ClassOverride::default()
    }];
    let mut e = verbose(&s);
    let _ = out_ids(
        &mut e,
        0.0,
        &[det_of(0.0, 0.9, 0.0), det_of(200.0, 0.9, 1.0)],
    );
    let out = e.update(&flat(&[]), 0.1, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.class_ids, [0]);
    assert_eq!(out.states, [2]);
}

#[test]
fn per_class_edge_unseen_is_used_near_the_edge() {
    let mut s = simple();
    s.image_size = Some((300.0, 300.0));
    s.lifecycle.edge_margin = 0.1;
    s.lifecycle.edge_unseen_s = 10.0;
    s.lifecycle.max_unseen_s = 10.0;
    s.per_class = vec![ClassOverride {
        class_id: 1,
        edge_unseen_s: Some(0.0),
        ..ClassOverride::default()
    }];
    let mut e = verbose(&s);
    let _ = out_ids(
        &mut e,
        0.0,
        &[
            [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
            [0.0, 0.0, 10.0, 10.0, 0.9, 1.0],
        ],
    );
    let out = e.update(&flat(&[]), 0.1, None, None).unwrap();
    assert_eq!(out.class_ids, [0]);
}

#[test]
fn per_class_fade_changes_which_track_wins() {
    let mut s = simple();
    s.lifecycle.max_unseen_s = 20.0;
    s.lifecycle.fade_to = 0.5;
    s.per_class = vec![ClassOverride {
        class_id: 1,
        fade_s: Some(1.0),
        fade_to: Some(0.0),
        ..ClassOverride::default()
    }];
    s.class_groups = vec![vec![0, 1]];
    let mut e = engine(&s);
    assert_eq!(
        out_ids(
            &mut e,
            0.0,
            &[det_of(0.0, 0.9, 1.0), det_of(40.0, 0.9, 0.0)]
        ),
        [1, 2]
    );
    assert_eq!(out_ids(&mut e, 0.5, &[det_of(40.0, 0.9, 0.0)]), [2]);
    let out = e
        .update(&flat(&[det_of(10.0, 0.9, 0.0)]), 1.0, None, None)
        .unwrap();
    assert_eq!(out.ids, [2]);
    assert_eq!(out.det_index, [0]);
}

#[test]
fn per_class_new_track_max_iou_suppresses_only_its_class() {
    for (max_iou, expected) in [(Some(0.5), vec![1]), (None, vec![1, 2])] {
        let mut s = simple();
        s.per_class = max_iou
            .map(|value| {
                vec![ClassOverride {
                    class_id: 1,
                    new_track_max_iou: Some(value),
                    ..ClassOverride::default()
                }]
            })
            .unwrap_or_default();
        let mut e = engine(&s);
        assert_eq!(out_ids(&mut e, 0.0, &[det_of(0.0, 0.9, 1.0)]), [1]);
        let rows = [det_of(0.0, 0.95, 1.0), [0.5, 0.0, 100.5, 100.0, 0.8, 1.0]];
        assert_eq!(out_ids(&mut e, 0.1, &rows), expected, "{max_iou:?}");
    }
}

#[test]
fn class_groups_allow_matching_and_suppression_across_classes() {
    let mut s = simple();
    s.lifecycle.max_unseen_s = 10.0;
    s.class_groups = vec![vec![1, 2]];
    let mut e = engine(&s);
    let out = e
        .update(&flat(&[det_of(0.0, 0.9, 1.0)]), 0.0, None, None)
        .unwrap();
    assert_eq!(out.class_ids, [1]);
    let out = e
        .update(&flat(&[det_of(0.0, 0.9, 2.0)]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.class_ids, [2]);

    s.lifecycle.new_track_max_iou = 0.5;
    s.class_groups = vec![vec![0, 1]];
    let mut e = engine(&s);
    assert_eq!(out_ids(&mut e, 0.0, &[det_of(0.0, 0.9, 0.0)]), [1]);
    let rows = [det_of(0.0, 0.95, 0.0), [0.5, 0.0, 100.5, 100.0, 0.8, 1.0]];
    assert_eq!(out_ids(&mut e, 0.1, &rows), [1]);
}

#[test]
fn class_group_match_switches_to_the_new_class_overrides() {
    let mut s = simple();
    s.lifecycle.max_unseen_s = 10.0;
    s.class_groups = vec![vec![1, 2]];
    s.per_class = vec![ClassOverride {
        class_id: 2,
        max_unseen_s: Some(0.0),
        ..ClassOverride::default()
    }];
    let mut e = verbose(&s);
    let _ = out_ids(&mut e, 0.0, &[det_of(0.0, 0.9, 1.0)]);
    assert_eq!(out_classes(&mut e, 0.1, &[det_of(0.0, 0.9, 2.0)]), [2]);
    let out = e.update(&flat(&[]), 0.2, None, None).unwrap();
    assert_eq!(out.ids, Vec::<i64>::new());
}

#[test]
#[allow(clippy::too_many_lines)] // One case per field.
fn plan_checks_per_class_overrides() {
    let base = simple();
    let cases: Vec<(ClassOverride, &str)> = vec![
        (
            ClassOverride {
                class_id: 1 << 25,
                max_unseen_s: Some(1.0),
                ..ClassOverride::default()
            },
            "between -16777216 and 16777216",
        ),
        (ClassOverride::default(), "must not be empty"),
        (
            ClassOverride {
                class_id: 1,
                strong: Some(1.5),
                ..ClassOverride::default()
            },
            "strong must be between 0 and 1",
        ),
        (
            ClassOverride {
                class_id: 1,
                weak: Some(-0.1),
                ..ClassOverride::default()
            },
            "weak must be between 0 and 1",
        ),
        (
            ClassOverride {
                class_id: 1,
                new_track: Some(f32::NAN),
                ..ClassOverride::default()
            },
            "new_track must be between 0 and 1",
        ),
        (
            ClassOverride {
                class_id: 1,
                confirm_hits: Some(0),
                ..ClassOverride::default()
            },
            "confirm_hits must be between 1 and 1000000",
        ),
        (
            ClassOverride {
                class_id: 1,
                max_unseen_s: Some(-1.0),
                ..ClassOverride::default()
            },
            "max_unseen_s must be 0 or more",
        ),
        (
            ClassOverride {
                class_id: 1,
                edge_unseen_s: Some(f64::NAN),
                ..ClassOverride::default()
            },
            "edge_unseen_s must be 0 or more",
        ),
        (
            ClassOverride {
                class_id: 1,
                fade_s: Some(f64::INFINITY),
                ..ClassOverride::default()
            },
            "fade_s must be a finite number",
        ),
        (
            ClassOverride {
                class_id: 1,
                fade_to: Some(1.1),
                ..ClassOverride::default()
            },
            "fade_to must be between 0 and 1",
        ),
        (
            ClassOverride {
                class_id: 1,
                new_track_max_iou: Some(0.0),
                ..ClassOverride::default()
            },
            "new_track_max_iou must be above 0 and at most 1",
        ),
        (
            ClassOverride {
                class_id: 1,
                weak: Some(0.6),
                strong: Some(0.5),
                ..ClassOverride::default()
            },
            "weak_score must not be above",
        ),
        (
            ClassOverride {
                class_id: 1,
                strong: Some(0.8),
                ..ClassOverride::default()
            },
            "new_track_score must not be below",
        ),
    ];
    for (override_, message) in cases {
        let mut s = base.clone();
        s.per_class = vec![override_];
        let error = Plan::new(&s).expect_err(message).to_string();
        assert!(error.contains(message), "{error}");
    }
    // Duplicate class IDs.
    let mut s = base.clone();
    s.per_class = vec![
        ClassOverride {
            class_id: 2,
            max_unseen_s: Some(1.0),
            ..ClassOverride::default()
        },
        ClassOverride {
            class_id: 2,
            confirm_hits: Some(2),
            ..ClassOverride::default()
        },
    ];
    assert!(matches!(
        Plan::new(&s),
        Err(Error::ClassOverrideDuplicate { class_id: 2 })
    ));
    // fade_to is allowed even when fade_s is 0.
    let mut s = base.clone();
    s.per_class = vec![ClassOverride {
        class_id: 1,
        fade_s: Some(0.0),
        fade_to: Some(0.2),
        ..ClassOverride::default()
    }];
    assert!(Plan::new(&s).is_ok());
}

#[test]
fn plan_checks_class_groups() {
    let mut s = simple();
    s.same_class = false;
    s.class_groups = vec![vec![1, 2]];
    let error = Plan::new(&s).expect_err("same_class false").to_string();
    assert_eq!(
        error,
        "Config.class_groups requires same_class=True; with same_class=False every class \
         already matches"
    );

    let cases: Vec<(Vec<Vec<i32>>, &str)> = vec![
        (vec![vec![1]], "at least 2 class IDs"),
        (vec![vec![1, 1]], "holds class 1 more than once"),
        (
            vec![vec![1, 2], vec![2, 3]],
            "class 2 appears in more than one",
        ),
        (vec![vec![1, 1 << 25]], "outside -16777216 to 16777216"),
    ];
    for (groups, message) in cases {
        let mut s = simple();
        s.class_groups = groups;
        let error = Plan::new(&s).expect_err(message).to_string();
        assert!(error.contains(message), "{error}");
    }
    let mut s = simple();
    s.class_groups = vec![vec![5, 2, 7], vec![9, 4]];
    assert!(Plan::new(&s).is_ok());
}
