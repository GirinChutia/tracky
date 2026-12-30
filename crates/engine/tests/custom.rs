//! Custom similarity factors: called once per stage with candidates, multiplying
//! gains, pruning lowered pairs and leaving the engine intact on errors.

mod common;

use common::*;
use tracky_engine::{
    CustomDetections, CustomFactor, CustomPairs, CustomTracks, Engine, Error, Spec, Term, dets,
};

fn custom_spec(index: usize) -> Spec {
    let mut s = spec();
    s.stages.truncate(1);
    s.stages[0].similarity = vec![Term::Iou { buffer: 0.0 }, Term::Custom { index }];
    s
}

/// A factor that accepts pairs of track and detection boxes in the same lane.
#[derive(Default)]
struct LaneFactor {
    calls: usize,
    stages: Vec<usize>,
    indices: Vec<usize>,
    track_counts: Vec<usize>,
    det_counts: Vec<usize>,
    pair_counts: Vec<usize>,
    seen_pairs: Vec<(u32, u32)>,
}

impl CustomFactor for LaneFactor {
    fn evaluate(
        &mut self,
        stage: usize,
        factor_index: usize,
        tracks: CustomTracks<'_>,
        dets: CustomDetections<'_>,
        pairs: CustomPairs<'_>,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.calls += 1;
        self.stages.push(stage);
        self.indices.push(factor_index);
        self.track_counts.push(tracks.len());
        self.det_counts.push(dets.len());
        self.pair_counts.push(pairs.len());
        self.seen_pairs
            .extend(pairs.tracks.iter().copied().zip(pairs.dets.iter().copied()));
        assert_eq!(out.len(), pairs.len());
        for (i, (&row, &col)) in pairs.tracks.iter().zip(pairs.dets).enumerate() {
            let row = row as usize;
            let col = col as usize;
            let track = [
                tracks.boxes.x1[row],
                tracks.boxes.y1[row],
                tracks.boxes.x2[row],
                tracks.boxes.y2[row],
            ];
            let det = [
                dets.boxes.x1[col],
                dets.boxes.y1[col],
                dets.boxes.x2[col],
                dets.boxes.y2[col],
            ];
            out[i] = f32::from(u8::from(
                (f32::midpoint(track[0], track[2]) < 100.0)
                    == (f32::midpoint(det[0], det[2]) < 100.0),
            ));
        }
        Ok(())
    }
}

/// A factor that returns one fixed value for every pair.
struct ConstantFactor {
    value: f32,
    calls: usize,
}

impl CustomFactor for ConstantFactor {
    fn evaluate(
        &mut self,
        _stage: usize,
        _factor_index: usize,
        _tracks: CustomTracks<'_>,
        _dets: CustomDetections<'_>,
        pairs: CustomPairs<'_>,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.calls += 1;
        assert_eq!(out.len(), pairs.len());
        out.fill(self.value);
        Ok(())
    }
}

#[test]
fn custom_factor_sees_views_and_prunes_by_lane() {
    let mut e = engine(&custom_spec(0));
    let mut factor = LaneFactor::default();

    // First frame starts a track; there are no tracks to form candidate pairs with.
    let first = [det(80.0, 0.0, 100.0, 10.0, 0.9)];
    let out = e
        .update_with_custom(&flat(&first), 0.0, None, None, Some(&mut factor))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(factor.calls, 0, "no candidate pairs on the first frame");

    // Second frame: the track at x 80..100 (centre 90, left lane) overlaps a
    // detection at 90..110 (centre 100, right lane). IoU is 1/3, above the minimum
    // of 0.2, so the pair is a candidate; the factor returns 0 and prunes it.
    let second = [det(90.0, 0.0, 110.0, 10.0, 0.9)];
    let out = e
        .update_with_custom(&flat(&second), 0.1, None, None, Some(&mut factor))
        .unwrap();
    assert_eq!(factor.calls, 1, "called once per stage with candidates");
    assert_eq!(factor.stages, [0]);
    assert_eq!(factor.indices, [0]);
    assert_eq!(factor.track_counts, [1]);
    assert_eq!(factor.det_counts, [1]);
    assert_eq!(factor.pair_counts, [1]);
    assert_eq!(factor.seen_pairs, [(0, 0)]);
    // The old track was pruned and a new one started from the detection.
    assert_eq!(out.ids, [2]);
    assert_eq!(out.det_index, [0]);

    // Without the custom factor lowering the pair to 0, the same frame keeps id 1.
    let mut plain = engine(&custom_spec(0));
    let mut all = ConstantFactor {
        value: 1.0,
        calls: 0,
    };
    plain
        .update_with_custom(&flat(&first), 0.0, None, None, Some(&mut all))
        .unwrap();
    let out = plain
        .update_with_custom(&flat(&second), 0.1, None, None, Some(&mut all))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(all.calls, 1);
}

#[test]
fn partial_factor_multiplies_the_gain_and_prunes_below_the_minimum() {
    // IoU of the identical box is 1. A factor of 0.2 gives 0.2, at or below the
    // minimum of 0.25, so the pair is pruned. A factor of 0.3 gives 0.3, above it.
    let mut s = custom_spec(0);
    s.stages[0].similarity = vec![Term::Iou { buffer: 0.0 }, Term::Custom { index: 0 }];
    s.stages[0].min_similarity = 0.25;

    for (value, matched, factor_calls) in [(0.2, false, 1), (0.3, true, 1)] {
        let mut e = engine(&s);
        let mut factor = ConstantFactor { value, calls: 0 };
        let first = [at(0.0)];
        let out = e
            .update_with_custom(&flat(&first), 0.0, None, None, Some(&mut factor))
            .unwrap();
        assert_eq!(out.ids, [1]);
        assert_eq!(factor.calls, 0, "no tracks, so no candidates");

        let second = [at(0.0)];
        let out = e
            .update_with_custom(&flat(&second), 0.1, None, None, Some(&mut factor))
            .unwrap();
        assert_eq!(factor.calls, factor_calls);
        if matched {
            assert_eq!(out.ids, [1], "value {value}");
            assert_eq!(out.det_index, [0]);
        } else {
            assert_eq!(out.ids, [2], "value {value} pruned pair");
            assert_eq!(out.det_index, [0]);
        }
    }
}

#[test]
fn custom_factor_is_not_called_without_candidates() {
    let mut e = engine(&custom_spec(0));
    let mut factor = LaneFactor::default();

    // No tracks yet.
    let first = [at(0.0)];
    e.update_with_custom(&flat(&first), 0.0, None, None, Some(&mut factor))
        .unwrap();
    assert_eq!(factor.calls, 0);

    // A track exists, but the detection does not overlap it.
    let far = [det(500.0, 500.0, 510.0, 510.0, 0.9)];
    e.update_with_custom(&flat(&far), 0.1, None, None, Some(&mut factor))
        .unwrap();
    assert_eq!(factor.calls, 0);

    // No detections at all.
    e.update_with_custom(&[], 0.2, None, None, Some(&mut factor))
        .unwrap();
    assert_eq!(factor.calls, 0);

    // With no hook at all, an empty stage skips the custom factor instead of failing.
    let mut e = engine(&custom_spec(0));
    assert!(e.update(&flat(&first), 0.0, None, None).is_ok());
    assert!(e.update(&flat(&far), 0.1, None, None).is_ok());
}

#[test]
fn missing_hook_is_an_error_only_with_candidates() {
    let mut s = custom_spec(0);
    s.stages[0].similarity = vec![Term::Iou { buffer: 0.0 }, Term::Custom { index: 0 }];
    let mut e = engine(&s);
    let first = [at(0.0)];
    e.update(&flat(&first), 0.0, None, None).unwrap();
    let before = snapshot(&e);
    let second = [at(0.0)];
    let error = e
        .update(&flat(&second), 0.1, None, None)
        .expect_err("custom factor needs a hook");
    assert_eq!(
        error,
        Error::CustomMissing {
            stage: 0,
            factor_index: 0
        }
    );
    assert_eq!(snapshot(&e), before, "a missing hook changes nothing");
    // The timestamp was restored too, so the same frame can be retried with a hook.
    let mut ok = ConstantFactor {
        value: 1.0,
        calls: 0,
    };
    let out = e
        .update_with_custom(&flat(&second), 0.1, None, None, Some(&mut ok))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(ok.calls, 1);
}

#[test]
fn callback_errors_and_bad_values_roll_back_the_frame() {
    struct FailingFactor {
        mode: &'static str,
        calls: usize,
    }
    impl CustomFactor for FailingFactor {
        fn evaluate(
            &mut self,
            _stage: usize,
            _factor_index: usize,
            _tracks: CustomTracks<'_>,
            _dets: CustomDetections<'_>,
            _pairs: CustomPairs<'_>,
            out: &mut [f32],
        ) -> Result<(), String> {
            self.calls += 1;
            match self.mode {
                "error" => Err("boom from custom".to_owned()),
                "nan" => {
                    out.fill(f32::NAN);
                    Ok(())
                }
                "infinite" => {
                    out.fill(f32::INFINITY);
                    Ok(())
                }
                "high" => {
                    out.fill(1.5);
                    Ok(())
                }
                "low" => {
                    out.fill(-0.1);
                    Ok(())
                }
                _ => {
                    out.fill(1.0);
                    Ok(())
                }
            }
        }
    }

    let mut e = engine(&custom_spec(0));
    let first = [at(0.0)];
    e.update(&flat(&first), 0.0, None, None).unwrap();
    let before = snapshot(&e);
    let second = [at(0.0)];

    for mode in ["error", "nan", "infinite", "high", "low"] {
        let mut factor = FailingFactor { mode, calls: 0 };
        let error = e
            .update_with_custom(&flat(&second), 0.1, None, None, Some(&mut factor))
            .expect_err("invalid custom factor must fail the frame");
        assert_eq!(factor.calls, 1);
        match error {
            Error::Custom {
                stage,
                factor_index,
                message,
            } => {
                assert_eq!((stage, factor_index), (0, 0));
                if mode == "error" {
                    assert!(message.contains("boom from custom"), "{message}");
                } else {
                    assert!(message.contains("finite and between 0 and 1"), "{message}");
                }
            }
            other => panic!("unexpected error {other:?}"),
        }
        assert_eq!(snapshot(&e), before, "mode {mode} changed the engine");
    }

    // The time and tracks were restored, so a good frame at the same time works.
    let mut good = ConstantFactor {
        value: 1.0,
        calls: 0,
    };
    let out = e
        .update_with_custom(&flat(&second), 0.1, None, None, Some(&mut good))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [0]);
    assert_eq!(good.calls, 1);
    assert_eq!(e.stats().frames, 2);
}

#[test]
fn custom_index_and_stage_are_passed_through() {
    let mut s = custom_spec(3);
    // Two stages: only the second takes strong detections and has custom index 7.
    let mut first = stage(dets::WEAK, ALL, 0.2);
    first.similarity = vec![Term::Iou { buffer: 0.0 }, Term::Custom { index: 3 }];
    let mut second = stage(dets::STRONG, ALL, 0.2);
    second.similarity = vec![Term::Iou { buffer: 0.0 }, Term::Custom { index: 7 }];
    s.stages = vec![first, second];
    s.scores.strong = 0.6;
    s.scores.weak = 0.1;
    let mut e = engine(&s);
    let mut factor = LaneFactor::default();
    let first = [at(0.0)];
    e.update_with_custom(&flat(&first), 0.0, None, None, Some(&mut factor))
        .unwrap();
    assert_eq!(factor.calls, 0, "the weak stage has no candidates");
    let out = e
        .update_with_custom(&flat(&[at(0.0)]), 0.1, None, None, Some(&mut factor))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(factor.calls, 1);
    assert_eq!(factor.stages, [1]);
    assert_eq!(factor.indices, [7]);
}

#[test]
fn existing_update_path_requires_no_custom_hook() {
    let mut e: Engine = engine(&custom_spec(0));
    let mut factor = ConstantFactor {
        value: 1.0,
        calls: 0,
    };
    // First frame has no candidates: update without a hook still works.
    e.update(&flat(&[at(0.0)]), 0.0, None, None).unwrap();
    // With that track and a detection, update needs a hook.
    assert!(matches!(
        e.update(&flat(&[at(0.0)]), 0.1, None, None),
        Err(Error::CustomMissing { .. })
    ));
    let out = e
        .update_with_custom(&flat(&[at(0.0)]), 0.1, None, None, Some(&mut factor))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(factor.calls, 1);
}
