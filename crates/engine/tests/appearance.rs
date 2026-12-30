//! Appearance in the engine: memories, floors and refusals, with hand-checked numbers.

mod common;

use common::spec;
use tracky_engine::{AppearanceFloor, EmbeddingInput, Engine, Error, Memory, Options, Plan, Spec};

/// The `ByteTrack` preset, with the first stage preferring a floor and a memory.
fn with_floor(keep: f32, by_score: bool) -> Spec {
    let mut s = spec();
    s.stages[0].floor = Some(AppearanceFloor {
        max_distance: 0.25,
        min_iou: 0.5,
    });
    s.memory = Some(Memory { keep, by_score });
    s
}

fn engine(s: &Spec, options: Options) -> Engine {
    Engine::new(Plan::new(s).expect("valid"), options).expect("valid")
}

/// One detection `[x1, y1, x2, y2, score, class]` of a 10 by 10 box at `x`.
fn one(x: f32, score: f32) -> [f32; 6] {
    [x, 0.0, x + 10.0, 10.0, score, 0.0]
}

fn embedding(dim: usize, values: &[f32]) -> EmbeddingInput<'_> {
    EmbeddingInput { dim, values }
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-6, "{a:?} != {b:?}");
    }
}

#[test]
fn the_first_embedding_is_stored_as_a_unit_vector() {
    let mut e = engine(&with_floor(0.9, false), Options::default());
    let emb = [3.0, 4.0];
    e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &emb)))
        .unwrap();
    close(e.tracks().appearance().row(0).unwrap(), &[0.6, 0.8]);
}

#[test]
fn a_strong_match_mixes_with_keep_and_normalizes() {
    // e = normalized(0.9 * [0.6, 0.8] + 0.1 * [0, 1]) = normalized([0.54, 0.82]).
    let mut e = engine(&with_floor(0.9, false), Options::default());
    e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &[3.0, 4.0])))
        .unwrap();
    e.update(&one(0.0, 0.9), 0.1, None, Some(embedding(2, &[0.0, 1.0])))
        .unwrap();
    let length = (0.54_f32 * 0.54 + 0.82 * 0.82).sqrt();
    close(
        e.tracks().appearance().row(0).unwrap(),
        &[0.54 / length, 0.82 / length],
    );
}

#[test]
fn a_weak_match_never_changes_the_memory() {
    // Score 0.3 is weak (above 0.1, at most 0.6): it matches, but keeps [0.6, 0.8].
    let mut e = engine(&with_floor(0.9, false), Options::default());
    e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &[3.0, 4.0])))
        .unwrap();
    let out = e
        .update(&one(0.0, 0.3), 0.1, None, Some(embedding(2, &[0.0, 1.0])))
        .unwrap();
    assert_eq!(out.det_index, vec![0]);
    close(e.tracks().appearance().row(0).unwrap(), &[0.6, 0.8]);
}

#[test]
fn by_score_sets_the_weight_from_the_score() {
    // Strong 0.6, score 0.8: a = 0.95 + 0.05 * (1 - 0.2 / 0.4) = 0.975.
    // e = normalized(0.975 * [1, 0] + 0.025 * [0, 1]) = normalized([0.975, 0.025]).
    let mut e = engine(&with_floor(0.95, true), Options::default());
    e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &[1.0, 0.0])))
        .unwrap();
    e.update(&one(0.0, 0.8), 0.1, None, Some(embedding(2, &[0.0, 1.0])))
        .unwrap();
    let length = (0.975_f32 * 0.975 + 0.025 * 0.025).sqrt();
    close(
        e.tracks().appearance().row(0).unwrap(),
        &[0.975 / length, 0.025 / length],
    );
}

#[test]
fn zero_rows_leave_a_track_without_memory() {
    let mut e = engine(&with_floor(0.9, false), Options::default());
    e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &[0.0, 0.0])))
        .unwrap();
    assert!(e.tracks().appearance().row(0).is_none());
    // The next embedding gives it a memory as a first one.
    e.update(&one(0.0, 0.9), 0.1, None, Some(embedding(2, &[0.0, 2.0])))
        .unwrap();
    close(e.tracks().appearance().row(0).unwrap(), &[0.0, 1.0]);
}

#[test]
fn a_floor_chooses_by_appearance_when_boxes_tie() {
    // Two tracks, two detections at the same place. The floor gives the pair with the same
    // embedding 1 against about 0.9 for the others, so each track takes its look-alike.
    let mut e = engine(&with_floor(0.9, false), Options::default());
    let first = [one(0.0, 0.9), one(0.5, 0.9)].concat();
    e.update(&first, 0.0, None, Some(embedding(2, &[1.0, 0.0, 0.0, 1.0])))
        .unwrap();
    let second = [one(0.2, 0.9), one(0.2, 0.9)].concat();
    let out = e
        .update(
            &second,
            0.1,
            None,
            Some(embedding(2, &[0.0, 1.0, 1.0, 0.0])),
        )
        .unwrap();
    assert_eq!(out.ids, vec![1, 2]);
    // Track 1 has (1, 0), which detection 1 has; track 2 has (0, 1), detection 0.
    assert_eq!(out.det_index, vec![1, 0]);
}

#[test]
fn dropped_detections_take_their_embeddings_away() {
    let options = Options {
        drop_invalid: true,
        ..Options::default()
    };
    let mut e = engine(&with_floor(0.9, false), options);
    // The second box is inverted, and its embedding is NaN: neither is checked.
    let rows = [one(0.0, 0.9), [5.0, 5.0, 1.0, 1.0, 0.9, 0.0]].concat();
    let values = [0.0, 3.0, f32::NAN, f32::NAN];
    e.update(&rows, 0.0, None, Some(embedding(2, &values)))
        .unwrap();
    assert_eq!(e.stats().invalid_boxes, 1);
    close(e.tracks().appearance().row(0).unwrap(), &[0.0, 1.0]);
}

#[test]
fn the_width_is_kept_until_reset() {
    let mut e = engine(&with_floor(0.9, false), Options::default());
    e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &[1.0, 0.0])))
        .unwrap();
    let refused = e.update(
        &one(0.0, 0.9),
        0.1,
        None,
        Some(embedding(3, &[1.0, 0.0, 0.0])),
    );
    assert!(matches!(
        refused,
        Err(Error::EmbeddingWidthChanged {
            expected: 2,
            got: 3
        })
    ));
    e.reset();
    e.update(
        &one(0.0, 0.9),
        0.2,
        None,
        Some(embedding(3, &[1.0, 0.0, 0.0])),
    )
    .unwrap();
    assert_eq!(e.tracks().appearance().row(0).map(<[f32]>::len), Some(3));
}

#[test]
fn refusals_change_nothing() {
    let mut e = engine(&with_floor(0.9, false), Options::default());
    let missing = e.update(&one(0.0, 0.9), 0.0, None, None);
    assert_eq!(missing.err(), Some(Error::EmbeddingsMissing));
    let short = e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &[1.0])));
    assert!(matches!(
        short,
        Err(Error::EmbeddingRows { rows: 1, values: 1 })
    ));
    let width = e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(0, &[])));
    assert_eq!(width.err(), Some(Error::EmbeddingWidth { value: 0 }));
    let nan = e.update(
        &one(0.0, 0.9),
        0.0,
        None,
        Some(embedding(2, &[f32::NAN, 1.0])),
    );
    assert!(matches!(nan, Err(Error::EmbeddingValue { row: 0, .. })));
    assert_eq!(e.stats().frames, 0);
    assert!(e.tracks().is_empty());
    assert_eq!(e.tracks().appearance().slot.len(), 0);
    // An empty frame needs none.
    e.update(&[], 0.0, None, None).unwrap();
}

#[test]
fn embeddings_without_appearance_are_refused() {
    let mut e = engine(&spec(), Options::default());
    let refused = e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &[1.0, 0.0])));
    assert_eq!(refused.err(), Some(Error::EmbeddingsUnused));
}

#[test]
fn a_floor_without_memory_is_refused() {
    let mut s = with_floor(0.9, false);
    s.memory = None;
    assert!(matches!(Plan::new(&s), Err(Error::NoMemory)));
}

#[test]
fn bad_appearance_values_are_refused_by_name() {
    let check = |edit: &dyn Fn(&mut Spec)| {
        let mut s = with_floor(0.9, false);
        edit(&mut s);
        Plan::new(&s).expect_err("refused")
    };
    assert!(matches!(
        check(&|s| s.memory = Some(Memory {
            keep: 1.5,
            by_score: false
        })),
        Error::Keep { .. }
    ));
    assert!(matches!(
        check(&|s| s.stages[0].floor = Some(AppearanceFloor {
            max_distance: 2.5,
            min_iou: 0.5
        })),
        Error::FloorDistance { stage: 0, .. }
    ));
    assert!(matches!(
        check(&|s| s.stages[0].floor = Some(AppearanceFloor {
            max_distance: 0.25,
            min_iou: 1.0
        })),
        Error::FloorIou { stage: 0, .. }
    ));
}

#[test]
fn a_bonus_is_checked_too() {
    use tracky_engine::AppearanceBonus;
    let mut s = with_floor(0.9, false);
    s.stages[0].floor = None;
    s.stages[0].bonus = Some(AppearanceBonus {
        weight: 11.0,
        boost: 0.5,
    });
    assert!(matches!(
        Plan::new(&s),
        Err(Error::BonusWeight { stage: 0, .. })
    ));
    s.stages[0].bonus = Some(AppearanceBonus {
        weight: 0.75,
        boost: 2.5,
    });
    assert!(matches!(
        Plan::new(&s),
        Err(Error::BonusBoost { stage: 0, .. })
    ));
}

#[test]
fn removed_tracks_give_their_memory_slots_back() {
    let mut s = with_floor(0.9, false);
    s.lifecycle.max_unseen_s = 0.0;
    s.lifecycle.max_tracks = 1;
    let mut e = engine(&s, Options::default());
    e.update(&one(0.0, 0.9), 0.0, None, Some(embedding(2, &[1.0, 0.0])))
        .unwrap();
    assert_eq!(e.tracks().appearance().slots.held(), 2);
    // The first track is removed at its first miss, and the new one takes its slot.
    let out = e
        .update(&one(100.0, 0.9), 0.1, None, Some(embedding(2, &[0.0, 1.0])))
        .unwrap();
    assert_eq!(out.ids, [2]);
    assert_eq!(e.tracks().appearance().slots.held(), 2);
    close(e.tracks().appearance().row(0).unwrap(), &[0.0, 1.0]);
}

#[test]
fn an_embedding_error_names_the_input_row_after_a_dropped_row() {
    let options = Options {
        drop_invalid: true,
        ..Options::default()
    };
    let mut e = engine(&with_floor(0.9, false), options);
    // Row 0 is invalid and dropped; its embedding is ignored. The embedding of row 1 is
    // infinite, and the error must name row 1 of the input, not row 0 of the kept rows.
    let rows = [[f32::NAN, 0.0, 10.0, 10.0, 0.9, 0.0], one(5.0, 0.9)].concat();
    let values = [1.0_f32, 0.0, f32::INFINITY, 0.0];
    let error = e
        .update(&rows, 0.0, None, Some(embedding(2, &values)))
        .unwrap_err();
    assert_eq!(
        error,
        Error::EmbeddingValue {
            row: 1,
            value: f32::INFINITY
        }
    );
    assert_eq!(e.stats().frames, 0);
}

#[test]
fn the_memory_follows_its_track_when_others_are_removed() {
    // Track 1 is lost and removed; track 2 keeps its own memory in the storage.
    let mut s = with_floor(0.9, false);
    s.lifecycle.max_unseen_s = 0.0;
    let mut e = engine(&s, Options::default());
    let first = [one(0.0, 0.9), one(100.0, 0.9)].concat();
    e.update(&first, 0.0, None, Some(embedding(2, &[1.0, 0.0, 0.0, 1.0])))
        .unwrap();
    // Only the second box is seen again, so track 1 is removed at its first miss.
    e.update(&one(100.0, 0.9), 0.1, None, Some(embedding(2, &[0.0, 1.0])))
        .unwrap();
    assert_eq!(e.tracks().len(), 1);
    assert_eq!(e.tracks().id(), &[2]);
    close(e.tracks().appearance().row(0).unwrap(), &[0.0, 1.0]);
}
