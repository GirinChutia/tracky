//! Saving and restoring live engine state, bit for bit.

mod common;

use common::*;
use tracky_engine::{
    AppearanceBonus, AppearanceFloor, ConstantVelocity, EmbeddingInput, Engine, Memory, Motion,
    Options, Output, Plan, Reader, Spec, StateError, Term, Writer, dets, states,
};

fn options() -> Options {
    Options {
        include: states::TENTATIVE | states::LOST,
        ..Options::default()
    }
}

fn engine_of(spec: &Spec) -> Engine {
    with_options(spec, options())
}

fn save(engine: &Engine, frame: u64) -> Vec<u8> {
    let mut writer = Writer::with_capacity(1024);
    engine.encode_state(&mut writer);
    writer.u64(frame);
    writer.into_bytes()
}

fn restore(engine: &mut Engine, data: &[u8]) -> Result<u64, StateError> {
    let mut reader = Reader::new(data);
    engine.restore_state(&mut reader)?;
    let frame = reader.u64()?;
    reader.finish()?;
    Ok(frame)
}

fn fresh(spec: &Spec, options: Options) -> Engine {
    Engine::new(Plan::new(spec).expect("valid spec"), options).expect("valid options")
}

fn output_bits(out: &Output) -> Vec<u64> {
    let mut bits = Vec::new();
    bits.push(out.ids.len() as u64);
    bits.extend(out.ids.iter().map(|&v| v as u64));
    bits.push(out.boxes.len() as u64);
    for row in &out.boxes {
        for &value in row {
            bits.push(u64::from(value.to_bits()));
        }
    }
    bits.push(out.scores.len() as u64);
    bits.extend(out.scores.iter().map(|&v| u64::from(v.to_bits())));
    bits.push(out.class_ids.len() as u64);
    bits.extend(out.class_ids.iter().map(|&v| v as u64));
    bits.push(out.det_index.len() as u64);
    bits.extend(out.det_index.iter().map(|&v| v as u64));
    bits.push(out.states.len() as u64);
    bits.extend(out.states.iter().map(|&v| u64::from(v)));
    bits.push(out.age_s.len() as u64);
    bits.extend(out.age_s.iter().map(|&v| u64::from(v.to_bits())));
    bits.push(out.unseen_s.len() as u64);
    bits.extend(out.unseen_s.iter().map(|&v| u64::from(v.to_bits())));
    bits
}

fn history_spec(replay: bool) -> Spec {
    let mut s = spec();
    s.motion = Motion::ConstantVelocity(ConstantVelocity {
        replay_gaps: replay,
        ..KALMAN
    });
    s.stages[0].prefer = vec![tracky_engine::Direction {
        per_radian: 0.2,
        steps: 3,
        min_shift: 0.1,
    }];
    s.stages[1].similarity = vec![Term::IouLastSeen { buffer: 0.0 }];
    s
}

fn average_spec() -> Spec {
    let mut s = spec();
    s.motion = Motion::AverageVelocity { steps: 3 };
    s.stages.truncate(1);
    s.stages[0].prefer = vec![tracky_engine::Direction {
        per_radian: 0.1,
        steps: 2,
        min_shift: 0.0,
    }];
    s
}

fn stationary_spec() -> Spec {
    let mut s = spec();
    s.motion = Motion::Stationary;
    s
}

fn appearance_spec() -> Spec {
    let mut s = spec();
    s.stages = vec![
        stage(dets::STRONG, ALL, 0.1),
        stage(dets::STRONG, states::LOST, 0.5),
    ];
    s.stages[0].floor = Some(AppearanceFloor {
        max_distance: 0.35,
        min_iou: 0.4,
    });
    s.stages[0].bonus = Some(AppearanceBonus {
        weight: 0.75,
        boost: 0.5,
    });
    s.stages[1].similarity = vec![Term::Appearance];
    s.memory = Some(Memory {
        keep: 0.85,
        by_score: true,
        refresh_s: 1.0,
    });
    s
}

fn embeddings(rows: &[f32], frame: usize, rng: &mut Rng) -> Vec<f32> {
    let count = rows.len() / 6;
    let mut values = Vec::with_capacity(count * 4);
    for i in 0..count * 4 {
        let base = rng.uniform(-1.0, 1.0);
        let value = base + if (frame + i) % 3 == 0 { 0.1 } else { 0.0 };
        values.push(value);
    }
    values
}

#[test]
fn round_trip_matches_across_motions_history_replay_and_appearance() {
    let cases = [
        ("kalman-history", history_spec(false), false),
        ("ocsort-replay", history_spec(true), false),
        ("average", average_spec(), false),
        ("stationary", stationary_spec(), false),
        ("appearance", appearance_spec(), true),
    ];
    for (name, spec, appearance) in cases {
        let frames = scene(42, 90, 5, 2);
        let mut rng = Rng(9);
        let embeddings: Vec<Vec<f32>> = frames
            .iter()
            .enumerate()
            .map(|(frame, rows)| embeddings(rows, frame, &mut rng))
            .collect();
        let mut original = engine_of(&spec);
        let opts = options();
        for (frame, rows) in frames.iter().enumerate().take(45) {
            let values = appearance.then_some(EmbeddingInput {
                dim: 4,
                values: &embeddings[frame],
            });
            original
                .update(rows, frame as f64 / 30.0, None, values)
                .expect("accepted");
        }
        let saved = save(&original, 45);
        let mut restored = fresh(&spec, opts);
        assert_eq!(
            restore(&mut restored, &saved).expect("restored"),
            45,
            "{name}"
        );
        assert_eq!(save(&restored, 45), saved, "{name}");
        for (frame, rows) in frames.iter().enumerate().skip(45) {
            let values = appearance.then_some(EmbeddingInput {
                dim: 4,
                values: &embeddings[frame],
            });
            let a = original
                .update(rows, frame as f64 / 30.0, None, values)
                .expect("accepted");
            let a_bits = output_bits(a);
            let b = restored
                .update(rows, frame as f64 / 30.0, None, values)
                .expect("accepted");
            assert_eq!(a_bits, output_bits(b), "{name}, frame {frame}");
            assert_eq!(
                snapshot(&original),
                snapshot(&restored),
                "{name}, frame {frame}"
            );
            assert_eq!(
                save(&original, frame as u64 + 1),
                save(&restored, frame as u64 + 1),
                "{name}, frame {frame}"
            );
        }
    }
}

#[test]
fn skipped_frames_keep_camera_motion_and_frame_count() {
    let mut spec = history_spec(true);
    spec.stages[1].similarity = vec![Term::Iou { buffer: 0.0 }];
    let opts = Options {
        include: states::TENTATIVE | states::LOST,
        skip_bad_time: true,
        ..Options::default()
    };
    let mut original = fresh(&spec, opts);
    let mut restored = fresh(&spec, opts);
    let frames = scene(7, 30, 4, 2);
    original
        .update(&frames[0], 0.0, None, None)
        .expect("accepted");
    let first_pan = Matrix::new(PAN);
    let second_pan = Matrix::new([1.0, 0.0, -7.5, 0.0, 1.0, 2.25]);
    let skipped = original
        .update(&frames[1], 0.0, Some(first_pan.input()), None)
        .expect("accepted");
    assert_eq!(skipped.ids.len(), 0);
    original
        .update(&frames[2], -0.5, Some(second_pan.input()), None)
        .expect("accepted");
    assert_eq!(original.stats().skipped_frames, 2);
    let saved = save(&original, 3);
    assert_eq!(restore(&mut restored, &saved).expect("restored"), 3);
    assert_eq!(save(&restored, 3), saved);
    for (index, rows) in frames.iter().enumerate().skip(3) {
        let time = index as f64 / 30.0;
        let camera = Matrix::new([1.0, 0.0, 0.25, 0.0, 1.0, -0.25]);
        let a = original
            .update(rows, time, Some(camera.input()), None)
            .expect("accepted");
        let a_bits = output_bits(a);
        let b = restored
            .update(rows, time, Some(camera.input()), None)
            .expect("accepted");
        assert_eq!(a_bits, output_bits(b), "frame {index}");
        assert_eq!(
            original.stats().skipped_frames,
            restored.stats().skipped_frames
        );
        assert_eq!(
            save(&original, index as u64 + 1),
            save(&restored, index as u64 + 1)
        );
    }
}

#[test]
fn reset_keeps_stats_and_ids_across_restore() {
    let spec = history_spec(true);
    let opts = options();
    let mut original = engine_of(&spec);
    let mut restored = fresh(&spec, opts);
    let one = at(0.0);
    assert_eq!(ids(&mut original, 0.0, &[one]), [1]);
    let out = original.update(&flat(&[one]), 0.1, None, None).unwrap();
    assert_eq!(out.ids, [1]);
    original.reset();
    let stats = original.stats();
    assert!(original.tracks().is_empty());
    let saved = save(&original, 0);
    assert_eq!(restore(&mut restored, &saved).expect("restored"), 0);
    assert_eq!(restored.stats(), stats);
    assert_eq!(save(&restored, 0), saved);
    for (index, rows) in scene(11, 8, 3, 2).iter().enumerate() {
        let time = index as f64 / 30.0;
        let a = original.update(rows, time, None, None).unwrap();
        let a_bits = output_bits(a);
        let b = restored.update(rows, time, None, None).unwrap();
        assert_eq!(a_bits, output_bits(b), "frame {index}");
        assert_eq!(
            save(&original, index as u64 + 1),
            save(&restored, index as u64 + 1)
        );
    }
    assert!(
        restored.tracks().id().iter().all(|&id| id > 1),
        "new ids continue after the reset"
    );
}

fn decode_err(spec: &Spec, options: Options, data: &[u8]) -> Result<u64, StateError> {
    let mut engine = fresh(spec, options);
    restore(&mut engine, data)
}

#[test]
fn malformed_and_corrupt_states_are_rejected() {
    let spec = history_spec(true);
    let opts = options();
    let mut original = engine_of(&spec);
    original.update(&flat(&[at(0.0)]), 0.0, None, None).unwrap();
    let good = save(&original, 7);
    assert!(decode_err(&spec, opts, &good).is_ok());

    for length in [0, 1, 8, 16, 32, 64, good.len() - 1, good.len() - 8] {
        assert!(
            decode_err(&spec, opts, &good[..length]).is_err(),
            "length {length}"
        );
    }
    let mut trailing = good.clone();
    trailing.push(0);
    assert!(decode_err(&spec, opts, &trailing).is_err());

    // Time tag, kept tag and stats precede the tracks header.
    assert_eq!(good[0], 1, "time is Some");
    assert_eq!(good[9], 0, "kept is None");
    let header = 1 + 8 + 1 + 9 * 8;
    let mut bad_capacity = good.clone();
    bad_capacity[header..header + 4].copy_from_slice(&7_u32.to_le_bytes());
    assert!(decode_err(&spec, opts, &bad_capacity).is_err());
    let mut bad_len = good.clone();
    bad_len[header + 4..header + 8].copy_from_slice(&1001_u32.to_le_bytes());
    assert!(decode_err(&spec, opts, &bad_len).is_err());
    let mut bad_time = good.clone();
    bad_time[1..9].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(decode_err(&spec, opts, &bad_time).is_err());
    let mut bad_kept = good.clone();
    bad_kept[9] = 2;
    assert!(decode_err(&spec, opts, &bad_kept).is_err());

    // A state from another plan is refused.
    let other = stationary_spec();
    assert!(decode_err(&other, opts, &good).is_err());
}

#[test]
fn empty_engine_round_trips() {
    let spec = history_spec(false);
    let opts = options();
    let original = engine_of(&spec);
    let saved = save(&original, 0);
    let mut restored = fresh(&spec, opts);
    assert_eq!(restore(&mut restored, &saved).expect("restored"), 0);
    assert_eq!(save(&restored, 0), saved);
    assert_eq!(snapshot(&original), snapshot(&restored));
}
