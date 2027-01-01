//! Live reconfiguration: compatible changes, migrations and atomic refusals.

mod common;

use common::*;
use tracky_engine::{
    AppearanceFloor, ConstantVelocity, Direction, Embedder, EmbeddingInput, Engine, Error, Memory,
    Motion, Options, Output, Reader, ScoreLevels, Spec, Writer, dets, states,
};

fn verbose_options() -> Options {
    Options {
        include: states::TENTATIVE | states::LOST,
        ..Options::default()
    }
}

fn state_bytes(engine: &Engine) -> Vec<u8> {
    let mut writer = Writer::with_capacity(1024);
    engine.encode_state(&mut writer);
    writer.into_bytes()
}

fn embedding(values: &[f32]) -> EmbeddingInput<'_> {
    EmbeddingInput {
        dim: values.len(),
        values,
    }
}

fn embedding_rows(dim: usize, values: &[f32]) -> EmbeddingInput<'_> {
    EmbeddingInput { dim, values }
}

fn appearance_spec() -> Spec {
    let mut s = spec();
    s.stages[0].floor = Some(AppearanceFloor {
        max_distance: 0.25,
        min_iou: 0.5,
    });
    s.memory = Some(Memory {
        keep: 0.85,
        by_score: true,
        refresh_s: 1.0,
    });
    s
}

fn plain_spec() -> Spec {
    spec()
}

fn depth_spec(steps: u32) -> Spec {
    let mut s = spec();
    s.stages[0].prefer = vec![Direction {
        per_radian: 0.1,
        steps,
        min_shift: 0.0,
    }];
    s
}

fn replay_spec(replay: bool) -> Spec {
    let mut s = spec();
    s.motion = Motion::ConstantVelocity(ConstantVelocity {
        replay_gaps: replay,
        ..KALMAN
    });
    s
}

fn same_output(a: &Output, b: &Output) {
    assert_eq!(a.ids, b.ids);
    assert_eq!(a.boxes.len(), b.boxes.len());
    for (x, y) in a.boxes.iter().zip(&b.boxes) {
        assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
    }
    assert_eq!(a.scores, b.scores);
    assert_eq!(a.class_ids, b.class_ids);
    assert_eq!(a.det_index, b.det_index);
    assert_eq!(a.states, b.states);
    assert_eq!(a.age_s, b.age_s);
    assert_eq!(a.unseen_s, b.unseen_s);
}

fn shrunk_appearance_engine() -> (Engine, Spec, Options) {
    let mut base = appearance_spec();
    base.lifecycle.max_tracks = 2;
    base.lifecycle.max_unseen_s = 0.0;
    base.lifecycle.confirm_hits = 1;
    let opts = verbose_options();
    let mut engine = with_options(&base, opts);
    let first = engine
        .update(
            &flat(&[at(0.0), at(100.0)]),
            0.0,
            None,
            Some(embedding_rows(2, &[1.0, 0.0, 0.0, 1.0])),
        )
        .unwrap();
    assert_eq!(first.ids, [1, 2]);
    // Track 2 is lost and removed, leaving its appearance slot free.
    let second = engine
        .update(&flat(&[at(0.0)]), 0.1, None, Some(embedding(&[1.0, 0.0])))
        .unwrap();
    assert_eq!(second.ids, [1]);
    let mut smaller = base.clone();
    smaller.lifecycle.max_tracks = 1;
    engine.reconfigure(&smaller, opts).unwrap();
    (engine, smaller, opts)
}

struct FailingEmbedder;

impl Embedder for FailingEmbedder {
    fn embed(&mut self, _boxes: &[[f32; 4]], _out: &mut Vec<f32>) -> Result<usize, String> {
        Err("bad model".to_owned())
    }
}

fn assert_needs_new_tracker(result: Result<(), Error>, field: &str) {
    let error = result.expect_err("the change must be refused");
    let message = error.to_string();
    assert!(
        message.contains(field),
        "{message:?} does not name {field:?}"
    );
    assert!(
        message.contains("needs a new tracker"),
        "{message:?} does not say it needs a new tracker"
    );
}

#[test]
fn scores_change_live() {
    let mut before = spec();
    before.lifecycle.max_unseen_s = 5.0;
    let opts = verbose_options();
    let mut engine = with_options(&before, opts);
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);
    let matched = engine.update(&flat(&[at(0.0)]), 0.1, None, None).unwrap();
    assert_eq!(matched.det_index, [0]);

    let mut after = before.clone();
    after.scores = ScoreLevels {
        strong: 0.95,
        weak: 0.95,
        new_track: 0.95,
        strong_per_tenfold: 0.0,
        new_track_per_tenfold: 0.0,
    };
    engine.reconfigure(&after, opts).unwrap();
    let out = engine.update(&flat(&[at(0.0)]), 0.2, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [-1], "score 0.9 is now below the weak level");
    assert_eq!(out.states, [2], "the track is lost");
}

#[test]
fn stages_change_live() {
    let mut before = spec();
    before.lifecycle.max_unseen_s = 5.0;
    before.stages[0].min_similarity = 0.1;
    before.stages[1].min_similarity = 0.1;
    let opts = verbose_options();
    let mut engine = with_options(&before, opts);
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);

    let mut after = before.clone();
    after.stages[0].min_similarity = 0.2;
    after.stages[1].min_similarity = 0.2;
    engine.reconfigure(&after, opts).unwrap();
    // Boxes shifted by 8 px overlap into 1/9, below the new minimum of 0.2.
    let out = engine.update(&flat(&[at(8.0)]), 0.1, None, None).unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(out.det_index, [-1, 0]);
    assert_eq!(out.states, [2, 1]);
}

#[test]
fn per_class_changes_live() {
    let mut before = spec();
    before.lifecycle.max_unseen_s = 0.0;
    let opts = verbose_options();
    let mut engine = with_options(&before, opts);
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);

    let mut after = before.clone();
    after.per_class = vec![tracky_engine::ClassOverride {
        class_id: 0,
        max_unseen_s: Some(10.0),
        ..tracky_engine::ClassOverride::default()
    }];
    engine.reconfigure(&after, opts).unwrap();
    let out = engine.update(&[], 0.1, None, None).unwrap();
    assert_eq!(out.ids, [1], "class 0 now keeps a lost track");
    assert_eq!(out.states, [2]);
}

#[test]
fn class_groups_change_live() {
    let before = spec();
    let mut grouped_engine = engine(&before);
    assert_eq!(ids(&mut grouped_engine, 0.0, &[at(0.0)]), [1]);

    let mut grouped = before.clone();
    grouped.class_groups = vec![vec![0, 1]];
    grouped_engine
        .reconfigure(&grouped, Options::default())
        .unwrap();
    let out = grouped_engine
        .update(&flat(&[[0.0, 0.0, 10.0, 10.0, 0.9, 1.0]]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [0]);
    assert_eq!(out.class_ids, [1]);

    drop(grouped_engine);
    let mut engine = with_options(&before, verbose_options());
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);
    let out = engine
        .update(&flat(&[[0.0, 0.0, 10.0, 10.0, 0.9, 1.0]]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(
        out.det_index,
        [-1, 0],
        "without a group class 1 does not match"
    );
    assert_eq!(out.states, [2, 1]);
}

#[test]
fn confirm_hits_change_live() {
    let mut before = spec();
    before.lifecycle.confirm_hits = 3;
    let opts = verbose_options();
    let mut engine = with_options(&before, opts);
    let out = engine.update(&flat(&[at(0.0)]), 0.0, None, None).unwrap();
    assert_eq!(
        (out.ids.as_slice(), out.states.as_slice()),
        (&[1][..], &[0][..])
    );

    let mut after = before.clone();
    after.lifecycle.confirm_hits = 1;
    engine.reconfigure(&after, opts).unwrap();
    let out = engine
        .update(&flat(&[at(0.0), at(100.0)]), 0.1, None, None)
        .unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(out.states, [1, 1]);
}

#[test]
fn max_unseen_and_fade_change_live() {
    let mut before = spec();
    before.lifecycle.max_unseen_s = 5.0;
    let opts = verbose_options();
    let mut engine = with_options(&before, opts);
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);
    let out = engine.update(&[], 0.1, None, None).unwrap();
    assert_eq!(
        (out.ids.as_slice(), out.states.as_slice()),
        (&[1][..], &[2][..])
    );

    let mut faded = before.clone();
    faded.lifecycle.fade_s = 0.1;
    faded.lifecycle.fade_to = 0.5;
    engine.reconfigure(&faded, opts).unwrap();
    // Last seen at 0.0, now 1.1: factor is floored at 0.5, so IoU 1/3 becomes < 0.2.
    let out = engine.update(&flat(&[at(5.0)]), 1.1, None, None).unwrap();
    assert_eq!(out.ids, [1, 2]);
    assert_eq!(
        out.det_index,
        [-1, 0],
        "fading lowers the similarity of track 1 below the minimum"
    );
    assert_eq!(out.states, [2, 1]);

    let mut filtered = before.clone();
    filtered.lifecycle.max_unseen_s = 0.0;
    engine.reconfigure(&filtered, opts).unwrap();
    let out = engine.update(&[], 1.2, None, None).unwrap();
    assert!(out.ids.is_empty(), "max_unseen_s 0 removes the lost track");
}

#[test]
fn track_aware_new_track_max_iou_changes_live() {
    let mut before = spec();
    before.stages[0].min_similarity = 0.8;
    before.stages[0].dets = dets::STRONG;
    before.stages[1].min_similarity = 0.8;
    before.stages[1].dets = dets::STRONG;
    let opts = verbose_options();
    let mut engine = with_options(&before, opts);
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);

    let mut aware = before.clone();
    aware.lifecycle.new_track_max_iou = 0.5;
    engine.reconfigure(&aware, opts).unwrap();
    // The first detection keeps track 1 confirmed; the one 2 px right overlaps it with
    // IoU 2/3, above 0.5, so it is suppressed.
    let out = engine
        .update(&flat(&[at(0.0), at(2.0)]), 0.1, None, None)
        .unwrap();
    assert_eq!(
        out.ids,
        [1],
        "new track suppressed by the overlapping non-lost track"
    );
    assert_eq!(engine.tracks().len(), 1);

    engine.reconfigure(&before, opts).unwrap();
    let out = engine
        .update(&flat(&[at(0.0), at(2.0)]), 0.2, None, None)
        .unwrap();
    assert_eq!(
        out.ids,
        [1, 2],
        "with suppression off the detection starts a track"
    );
}

#[test]
fn max_tracks_resizes_and_preserves_rows() {
    let mut spec = spec();
    spec.lifecycle.max_tracks = 8;
    let opts = verbose_options();
    let mut engine = with_options(&spec, opts);
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0), at(100.0)]), [1, 2]);
    let before = snapshot(&engine);

    let mut smaller = spec.clone();
    smaller.lifecycle.max_tracks = 4;
    engine.reconfigure(&smaller, opts).unwrap();
    assert_eq!(engine.tracks().capacity(), 4);
    assert_eq!(snapshot(&engine), before);

    let mut too_small = spec.clone();
    too_small.lifecycle.max_tracks = 1;
    let state = state_bytes(&engine);
    assert_needs_new_tracker(engine.reconfigure(&too_small, opts), "max_tracks");
    assert_eq!(engine.tracks().capacity(), 4);
    assert_eq!(snapshot(&engine), before);
    assert_eq!(state_bytes(&engine), state);

    let mut larger = spec.clone();
    larger.lifecycle.max_tracks = 10;
    engine.reconfigure(&larger, opts).unwrap();
    assert_eq!(engine.tracks().capacity(), 10);
    assert_eq!(snapshot(&engine), before);
    let out = engine.update(&flat(&[at(200.0)]), 0.1, None, None).unwrap();
    assert_eq!(out.ids, [1, 2, 3], "next_id continues after resizing");
}

#[test]
fn shrinking_max_tracks_compacts_appearance_and_restores_identically() {
    let (mut original, smaller, opts) = shrunk_appearance_engine();
    let saved = state_bytes(&original);
    let mut restored = with_options(&smaller, opts);
    let mut reader = Reader::new(&saved);
    restored.restore_state(&mut reader).unwrap();
    reader.finish().unwrap();
    assert_eq!(state_bytes(&restored), saved);

    for frame in 0..8_u32 {
        let time = 0.2 + f64::from(frame) * 0.05;
        let rows = flat(&[at(frame as f32), at(100.0 + frame as f32)]);
        let values = embedding_rows(2, &[0.8, 0.6, 0.6, 0.8]);
        let a = original.update(&rows, time, None, Some(values)).unwrap();
        let a_bits = (
            a.ids.clone(),
            a.boxes
                .iter()
                .map(|b| b.map(f32::to_bits))
                .collect::<Vec<_>>(),
            a.scores.clone(),
            a.class_ids.clone(),
            a.det_index.clone(),
            a.states.clone(),
        );
        let b = restored.update(&rows, time, None, Some(values)).unwrap();
        let b_bits = (
            b.ids.clone(),
            b.boxes
                .iter()
                .map(|b| b.map(f32::to_bits))
                .collect::<Vec<_>>(),
            b.scores.clone(),
            b.class_ids.clone(),
            b.det_index.clone(),
            b.states.clone(),
        );
        assert_eq!(a_bits, b_bits, "frame {frame}");
        assert_eq!(snapshot(&original), snapshot(&restored), "frame {frame}");
        assert_eq!(
            state_bytes(&original),
            state_bytes(&restored),
            "state frame {frame}"
        );
        let again = original
            .update(&rows, time + 0.01, None, Some(values))
            .unwrap();
        let again_restored = restored
            .update(&rows, time + 0.01, None, Some(values))
            .unwrap();
        same_output(again, again_restored);
    }
}

#[test]
fn shrinking_max_tracks_keeps_embedder_failure_rollback() {
    let (mut engine, _, _) = shrunk_appearance_engine();
    let before = state_bytes(&engine);
    let stats = engine.stats();
    let result = engine.update_with_embedder(&flat(&[at(500.0)]), 0.2, None, &mut FailingEmbedder);
    assert!(
        matches!(&result, Err(Error::Embedder { message }) if message == "bad model"),
        "{result:?}"
    );
    assert_eq!(engine.stats(), stats);
    assert_eq!(state_bytes(&engine), before);
    let out = engine
        .update(&flat(&[at(1.0)]), 0.3, None, Some(embedding(&[1.0, 0.0])))
        .unwrap();
    assert_eq!(out.ids, [1]);
}

#[test]
fn constant_velocity_noise_changes_live() {
    let opts = verbose_options();
    let mut before = spec();
    before.motion = Motion::ConstantVelocity(KALMAN);
    let mut engine = with_options(&before, opts);
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);
    let before_snapshot = snapshot(&engine);

    let mut after = before.clone();
    after.motion = Motion::ConstantVelocity(ConstantVelocity {
        position_noise: 1.5,
        velocity_noise: 2.5,
        detection_noise: 0.2,
        start_position_noise: 0.3,
        start_velocity_noise: 0.4,
        replay_gaps: false,
        noise_by_score: false,
        noise_score_scale: 2.5,
        noise_score_floor: 0.25,
        freeze_lost_size: false,
    });
    engine.reconfigure(&after, opts).unwrap();
    assert_eq!(snapshot(&engine), before_snapshot);
    // The new noise is used by the next prediction/correction step.
    let out = engine.update(&flat(&[at(1.0)]), 1.0, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [0]);
}

#[test]
fn average_velocity_steps_change_live_when_history_allows() {
    let mut before = spec();
    before.motion = Motion::AverageVelocity { steps: 3 };
    before.stages.remove(1);
    let mut engine = engine(&before);
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);
    let out = engine.update(&flat(&[at(1.0)]), 1.0, None, None).unwrap();
    assert_eq!(out.det_index, [0]);

    let mut after = before.clone();
    after.motion = Motion::AverageVelocity { steps: 1 };
    engine.reconfigure(&after, Options::default()).unwrap();
    let out = engine.update(&flat(&[at(2.0)]), 2.0, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [0]);
}

#[test]
fn appearance_can_turn_off_and_on_again_and_enable_late() {
    let appearance = appearance_spec();
    let plain = plain_spec();
    let opts = verbose_options();
    let mut engine = with_options(&appearance, opts);
    engine
        .update(&flat(&[at(0.0)]), 0.0, None, Some(embedding(&[3.0, 4.0])))
        .unwrap();
    let stored = engine.tracks().appearance().row(0).unwrap().to_vec();
    assert_eq!(stored, [0.6_f32, 0.8]);

    // Turn appearance off: the memory stays, and updates do not need embeddings.
    engine.reconfigure(&plain, opts).unwrap();
    assert_eq!(engine.tracks().appearance().row(0), Some(&stored[..]));
    let out = engine.update(&flat(&[at(0.0)]), 0.1, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(engine.tracks().appearance().row(0), Some(&stored[..]));

    // Turn it back on: the same width resumes the old memory.
    engine.reconfigure(&appearance, opts).unwrap();
    engine
        .update(&flat(&[at(0.0)]), 0.2, None, Some(embedding(&[0.0, 1.0])))
        .unwrap();
    let appearance_rows = engine.tracks().appearance();
    let mixed = appearance_rows.row(0).unwrap();
    assert_ne!(mixed, stored.as_slice());
    // mix(keep=0.85, by_score=true, strong=0.6, score=0.9): share = 0.85 + 0.15 * 0.25 = 0.8875.
    let share = 0.8875_f32;
    let raw = [share * 0.6, share * 0.8 + (1.0 - share)];
    let length = (raw[0] * raw[0] + raw[1] * raw[1]).sqrt();
    assert!((mixed[0] - raw[0] / length).abs() < 1e-5);
    assert!((mixed[1] - raw[1] / length).abs() < 1e-5);

    // Late enabling on a tracker that never used appearance gives existing rows no
    // vector until their next strong match, without panicking.
    let mut late = with_options(&plain, opts);
    late.update(&flat(&[at(0.0)]), 0.0, None, None).unwrap();
    late.reconfigure(&appearance, opts).unwrap();
    late.update(&flat(&[at(0.0)]), 0.1, None, Some(embedding(&[3.0, 4.0])))
        .unwrap();
    let late_rows = late.tracks().appearance();
    let row = late_rows.row(0).unwrap();
    assert!((row[0] - 0.6).abs() < 1e-6 && (row[1] - 0.8).abs() < 1e-6);
}

#[test]
fn history_shrinks_and_safely_grows_preserving_observations() {
    let mut shrinking = engine(&depth_spec(2)); // history depth 3
    assert_eq!(ids(&mut shrinking, 0.0, &[at(0.0)]), [1]);
    shrinking
        .update(&flat(&[at(1.0)]), 0.1, None, None)
        .unwrap();
    shrinking
        .update(&flat(&[at(2.0)]), 0.2, None, None)
        .unwrap();
    let first = shrinking.tracks().observation(0, 0);
    let second = shrinking.tracks().observation(0, 1);
    assert_eq!(shrinking.tracks().observations(0), 3);

    shrinking
        .reconfigure(depth_spec(1), Options::default())
        .unwrap(); // history depth 2
    assert_eq!(shrinking.tracks().observations(0), 3);
    assert_eq!(shrinking.tracks().observation(0, 0), first);
    assert_eq!(shrinking.tracks().observation(0, 1), second);
    shrinking
        .update(&flat(&[at(3.0)]), 0.3, None, None)
        .unwrap();
    assert_eq!(shrinking.tracks().observations(0), 4);
    assert_eq!(shrinking.tracks().observation(0, 1), first);

    // A row with only one observation still has every observation in a depth-2 ring.
    let mut safe = engine(&depth_spec(1)); // history depth 2
    assert_eq!(ids(&mut safe, 0.0, &[at(0.0)]), [1]);
    let only = safe.tracks().observation(0, 0);
    safe.reconfigure(depth_spec(3), Options::default()).unwrap(); // history depth 4
    assert_eq!(safe.tracks().observations(0), 1);
    assert_eq!(safe.tracks().observation(0, 0), only);
    safe.update(&flat(&[at(1.0)]), 0.1, None, None).unwrap();
    assert_eq!(safe.tracks().observations(0), 2);
    assert_eq!(safe.tracks().observation(0, 1), only);
}

#[test]
fn history_grows_from_zero_when_empty() {
    let mut engine = engine(&spec());
    assert!(engine.tracks().is_empty());
    engine
        .reconfigure(depth_spec(1), Options::default())
        .unwrap();
    assert_eq!(ids(&mut engine, 0.0, &[at(0.0)]), [1]);
    assert_eq!(engine.tracks().observations(0), 1);
}

#[test]
fn replay_turns_on_when_empty_and_off_while_tracking() {
    let mut empty = engine(&spec());
    empty
        .reconfigure(replay_spec(true), Options::default())
        .unwrap();
    assert_eq!(ids(&mut empty, 0.0, &[at(0.0)]), [1]);
    assert_eq!(
        empty
            .update(&flat(&[at(5.0)]), 0.2, None, None)
            .unwrap()
            .det_index,
        [0]
    );

    let mut live = engine(&replay_spec(true));
    assert_eq!(ids(&mut live, 0.0, &[at(0.0)]), [1]);
    live.reconfigure(replay_spec(false), Options::default())
        .unwrap();
    let out = live.update(&flat(&[at(0.0)]), 0.1, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(out.det_index, [0]);
}

#[test]
fn rejected_changes_leave_state_untouched() {
    // Motion model type changes are rejected even on an empty engine.
    let opts = verbose_options();
    let base = spec();
    let mut live = with_options(&base, opts);
    let state = state_bytes(&live);
    let mut stationary = base.clone();
    stationary.motion = Motion::Stationary;
    assert_needs_new_tracker(live.reconfigure(&stationary, opts), "motion");
    assert_eq!(state_bytes(&live), state);

    // With tracks, replay cannot turn on and history cannot grow from 0.
    assert_eq!(ids(&mut live, 0.0, &[at(0.0)]), [1]);
    let with_track = snapshot(&live);
    let state = state_bytes(&live);
    assert_needs_new_tracker(live.reconfigure(replay_spec(true), opts), "replay_gaps");
    assert_eq!(snapshot(&live), with_track);
    assert_eq!(state_bytes(&live), state);

    let mut deeper = base.clone();
    deeper.stages[0].prefer = vec![Direction {
        per_radian: 0.1,
        steps: 1,
        min_shift: 0.0,
    }];
    assert_needs_new_tracker(live.reconfigure(&deeper, opts), "history");
    assert_eq!(snapshot(&live), with_track);
    assert_eq!(state_bytes(&live), state);

    // A history grow after an observation was evicted is refused too.
    let mut growing = common::engine(&depth_spec(1)); // history depth 2
    assert_eq!(ids(&mut growing, 0.0, &[at(0.0)]), [1]);
    growing.update(&flat(&[at(1.0)]), 0.1, None, None).unwrap();
    growing.update(&flat(&[at(2.0)]), 0.2, None, None).unwrap();
    assert_eq!(growing.tracks().observations(0), 3);
    let growing_before = snapshot(&growing);
    let growing_state = state_bytes(&growing);
    assert_needs_new_tracker(
        growing.reconfigure(depth_spec(2), Options::default()),
        "history",
    );
    assert_eq!(snapshot(&growing), growing_before);
    assert_eq!(state_bytes(&growing), growing_state);

    // Bad options are checked before mutation.
    let mut bad = base.clone();
    bad.lifecycle.max_tracks = 2;
    let bad_options = Options {
        include: 8,
        ..Options::default()
    };
    assert!(matches!(
        live.reconfigure(&bad, bad_options),
        Err(Error::Include { .. })
    ));
    assert_eq!(snapshot(&live), with_track);
    assert_eq!(state_bytes(&live), state);
    drop(growing);
    drop(live);
}
