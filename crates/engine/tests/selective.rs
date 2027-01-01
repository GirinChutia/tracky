//! Selective `ReID` in the engine: the selection table, refresh, stats, errors and rollback.

mod common;

use common::{at, flat, spec, with_options};
use tracky_engine::{
    AppearanceFloor, CustomDetections, CustomFactor, CustomPairs, CustomTracks, Embedder, Engine,
    Error, Memory, Options, Plan, Reader, Spec, Term, Writer, dets, states,
};

/// What a test embedder returns.
enum Behavior {
    /// The same look for every box.
    Look(Vec<f32>),
    /// Fail with a message.
    Fail,
    /// Return a NaN row for every box.
    NonFinite,
    /// Return one number more than `width * boxes`.
    WrongCount,
}

/// Records every call and its boxes, and returns what `behavior` says.
struct TestEmbedder {
    calls: usize,
    boxes: Vec<Vec<[f32; 4]>>,
    behavior: Behavior,
}

impl TestEmbedder {
    fn new(look: &[f32]) -> Self {
        Self {
            calls: 0,
            boxes: Vec::new(),
            behavior: Behavior::Look(look.to_vec()),
        }
    }

    fn set(&mut self, behavior: Behavior) {
        self.behavior = behavior;
    }

    fn total_boxes(&self) -> usize {
        self.boxes.iter().map(Vec::len).sum()
    }
}

impl Embedder for TestEmbedder {
    fn embed(&mut self, boxes: &[[f32; 4]], out: &mut Vec<f32>) -> Result<usize, String> {
        self.calls += 1;
        self.boxes.push(boxes.to_vec());
        out.clear();
        match &self.behavior {
            Behavior::Look(look) => {
                for _ in boxes {
                    out.extend_from_slice(look);
                }
                Ok(look.len())
            }
            Behavior::Fail => Err("boom".to_string()),
            Behavior::NonFinite => {
                out.extend(std::iter::repeat_n(f32::NAN, boxes.len() * 2));
                Ok(2)
            }
            Behavior::WrongCount => {
                out.extend(std::iter::repeat_n(1.0_f32, boxes.len() * 2 + 1));
                Ok(2)
            }
        }
    }
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-6, "{a:?} != {b:?}");
    }
}

fn appearance(refresh_s: f64) -> Spec {
    let mut s = spec();
    s.stages[0].floor = Some(AppearanceFloor {
        max_distance: 0.25,
        min_iou: 0.5,
    });
    s.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s,
    });
    s
}

/// `appearance` plus a final appearance-only re-identification stage.
fn with_reid_stage(refresh_s: f64, tracks: u8) -> Spec {
    let mut s = appearance(refresh_s);
    s.scores.new_track = 0.8;
    s.stages.push(tracky_engine::Stage {
        dets: dets::STRONG,
        tracks,
        similarity: vec![Term::Appearance],
        min_similarity: 0.75,
        min_similarity_per_tenfold: 0.0,
        prefer: Vec::new(),
        confidence: None,
        floor: None,
        bonus: None,
        shape: None,
        mahalanobis: None,
    });
    s
}

fn engine(spec: &Spec) -> Engine {
    with_options(spec, Options::default())
}

fn state_bytes(engine: &Engine) -> Vec<u8> {
    let mut writer = Writer::new();
    engine.encode_state(&mut writer);
    writer.into_bytes()
}

#[test]
fn refresh_seconds_is_checked() {
    for value in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = appearance(1.0);
        s.memory.as_mut().expect("memory").refresh_s = value;
        let error = Plan::new(&s).expect_err("bad refresh_s");
        assert!(
            matches!(error, Error::RefreshSeconds { .. }),
            "{value}: {error:?}"
        );
        assert!(error.to_string().contains("Memory.refresh_s"));
    }
    assert!(Plan::new(&appearance(0.0)).is_ok());
    assert_eq!(Memory::default().refresh_s, 1.0);
}

#[test]
fn embedder_without_appearance_is_refused() {
    let mut e = engine(&spec());
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let error = e
        .update_with_embedder(&flat(&[at(0.0)]), 0.0, None, &mut embedder)
        .expect_err("no appearance");
    assert_eq!(error, Error::EmbeddingsUnused);
    assert_eq!(embedder.calls, 0);
    assert_eq!(e.stats().frames, 0);
    assert!(e.tracks().is_empty());
}

#[test]
fn an_unambiguous_fresh_track_does_not_embed_until_it_refreshes() {
    let mut e = engine(&appearance(1.0));
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let rows = flat(&[at(0.0)]);
    e.update_with_embedder(&rows, 0.0, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 1);
    close(e.tracks().appearance().row(0).unwrap(), &[1.0, 0.0]);
    assert_eq!(e.tracks().last_embedded(), [0.0]);

    // Fresh: within 1 second of its last embedding.
    for time in [0.1, 0.5, 1.0] {
        e.update_with_embedder(&rows, time, None, &mut embedder)
            .unwrap();
    }
    assert_eq!(embedder.calls, 1);
    assert_eq!(e.tracks().last_embedded(), [0.0]);

    // Strictly older than refresh_s: embedded again.
    e.update_with_embedder(&rows, 1.01, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 2);
    assert_eq!(embedder.total_boxes(), 2);
    assert_eq!(e.tracks().last_embedded(), [1.01]);
    assert_eq!(e.stats().embedder_calls, 2);
    assert_eq!(e.stats().embedded_boxes, 2);
}

#[test]
fn refresh_zero_embeds_every_needed_frame() {
    let mut e = engine(&appearance(0.0));
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let rows = flat(&[at(0.0)]);
    e.update_with_embedder(&rows, 0.0, None, &mut embedder)
        .unwrap();
    e.update_with_embedder(&rows, 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 2);
    assert_eq!(e.tracks().last_embedded(), [0.1]);
    assert_eq!(e.stats().embedder_calls, 2);
    assert_eq!(e.stats().embedded_boxes, 2);
}

#[test]
fn two_detections_over_one_track_are_both_embedded() {
    let mut e = engine(&appearance(1.0));
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    e.update_with_embedder(&flat(&[at(0.0)]), 0.0, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 1);

    let two = flat(&[at(0.0), at(0.5)]);
    e.update_with_embedder(&two, 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 2);
    assert_eq!(embedder.boxes[1].len(), 2);
    assert_eq!(e.stats().embedded_boxes, 3);
}

#[test]
fn one_detection_over_two_tracks_is_embedded() {
    let mut e = engine(&appearance(1.0));
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let first = flat(&[at(0.0), at(100.0)]);
    e.update_with_embedder(&first, 0.0, None, &mut embedder)
        .unwrap();
    assert_eq!(e.tracks().len(), 2);
    assert_eq!(embedder.calls, 1);
    assert_eq!(embedder.boxes[0].len(), 2);

    // One wide strong detection overlaps both predicted track boxes.
    let wide = [0.0_f32, 0.0, 110.0, 10.0, 0.9, 0.0];
    e.update_with_embedder(&flat(&[wide]), 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 2);
    assert_eq!(embedder.boxes[1].len(), 1);
    assert_eq!(e.stats().embedded_boxes, 3);
}

#[test]
fn no_overlap_uses_the_new_track_level_and_the_appearance_stage() {
    // A strong detection below new_track (0.9), with no tracks near it.
    let mut quiet = appearance(1.0);
    quiet.scores.new_track = 0.9;
    let mut e = engine(&quiet);
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let far = flat(&[[500.0, 0.0, 510.0, 10.0, 0.7, 0.0]]);

    // No tracks at all and no Appearance stage: nothing is embedded.
    e.update_with_embedder(&far, 0.0, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 0);
    assert_eq!(e.stats().embedded_boxes, 0);

    // Above new_track: selected, so its new track gets a memory.
    let strong = flat(&[[500.0, 0.0, 510.0, 10.0, 0.95, 0.0]]);
    e.update_with_embedder(&strong, 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 1);

    // An Appearance stage for lost tracks needs a matching live track state.
    let mut reid = engine(&with_reid_stage(1.0, states::LOST));
    let mut reid_embedder = TestEmbedder::new(&[1.0, 0.0]);
    // Track 1 starts confirmed at t=0.
    reid.update_with_embedder(&flat(&[at(0.0)]), 0.0, None, &mut reid_embedder)
        .unwrap();
    assert_eq!(reid_embedder.calls, 1);
    // No lost track yet: a far, below-new-track detection is not embedded.
    let far_below = flat(&[[500.0, 0.0, 510.0, 10.0, 0.7, 0.0]]);
    reid.update_with_embedder(&far_below, 0.1, None, &mut reid_embedder)
        .unwrap();
    assert_eq!(reid_embedder.calls, 1);
    // An empty frame makes track 1 lost.
    reid.update_with_embedder(&[], 0.15, None, &mut reid_embedder)
        .unwrap();
    // Now the Appearance stage can match, so the far strong detection is embedded.
    reid.update_with_embedder(&far_below, 0.2, None, &mut reid_embedder)
        .unwrap();
    assert_eq!(reid_embedder.calls, 2);
    assert_eq!(reid_embedder.boxes[1].len(), 1);
}

#[test]
fn an_appearance_stage_without_a_matching_track_state_does_not_force_embedding() {
    // The stage takes lost tracks only; the one track is confirmed.
    let s = with_reid_stage(1.0, states::LOST);
    let mut e = engine(&s);
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    e.update_with_embedder(&flat(&[at(0.0)]), 0.0, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 1);
    let far = flat(&[[500.0, 0.0, 510.0, 10.0, 0.7, 0.0]]);
    e.update_with_embedder(&far, 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 1);
}

#[test]
fn weak_detections_never_call_the_embedder() {
    let mut e = engine(&appearance(0.0));
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let weak = flat(&[[0.0, 0.0, 10.0, 10.0, 0.3, 0.0]]);
    e.update_with_embedder(&weak, 0.0, None, &mut embedder)
        .unwrap();
    e.update_with_embedder(&[], 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 0);
    assert_eq!(e.stats().embedder_calls, 0);
    assert_eq!(e.stats().embedded_boxes, 0);
}

#[test]
fn a_track_without_memory_is_embedded_again() {
    let mut e = engine(&appearance(1.0));
    let mut embedder = TestEmbedder::new(&[0.0, 0.0]);
    let rows = flat(&[at(0.0)]);
    e.update_with_embedder(&rows, 0.0, None, &mut embedder)
        .unwrap();
    assert!(e.tracks().appearance().row(0).is_none());
    assert_eq!(e.tracks().last_embedded(), [0.0]);
    // Fresh in time, but without a memory, so the next detection is embedded.
    e.update_with_embedder(&rows, 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 2);
    assert_eq!(e.stats().embedded_boxes, 2);
}

#[test]
fn a_lost_track_is_embedded() {
    let mut e = engine(&appearance(1.0));
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    e.update_with_embedder(&flat(&[at(0.0)]), 0.0, None, &mut embedder)
        .unwrap();
    e.update_with_embedder(&[], 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(e.tracks().state()[0], tracky_core::tracks::TrackState::Lost);
    e.update_with_embedder(&flat(&[at(0.0)]), 0.2, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 2);
}

#[test]
fn a_refused_mix_does_not_refresh_last_embedded() {
    let mut s = appearance(0.0);
    s.memory.as_mut().expect("memory").keep = 0.5;
    let mut e = engine(&s);
    let rows = flat(&[at(0.0)]);
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    e.update_with_embedder(&rows, 0.0, None, &mut embedder)
        .unwrap();
    assert_eq!(e.tracks().last_embedded(), [0.0]);
    // The opposite look cancels the memory at keep 0.5: the mix is refused.
    embedder.set(Behavior::Look(vec![-1.0, 0.0]));
    e.update_with_embedder(&rows, 0.1, None, &mut embedder)
        .unwrap();
    close(e.tracks().appearance().row(0).unwrap(), &[1.0, 0.0]);
    assert_eq!(e.tracks().last_embedded(), [0.0]);
    // A mix that succeeds refreshes it.
    embedder.set(Behavior::Look(vec![1.0, 0.0]));
    e.update_with_embedder(&rows, 0.2, None, &mut embedder)
        .unwrap();
    assert_eq!(e.tracks().last_embedded(), [0.2]);
    assert_eq!(embedder.calls, 3);
}

#[test]
fn embedder_errors_roll_back_the_whole_frame() {
    let mut e = engine(&appearance(0.0));
    let rows = flat(&[at(0.0)]);
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    e.update_with_embedder(&rows, 0.0, None, &mut embedder)
        .unwrap();
    let before = state_bytes(&e);
    let stats = e.stats();
    let last = e.tracks().last_embedded().to_vec();

    embedder.set(Behavior::Fail);
    assert_eq!(
        e.update_with_embedder(&rows, 0.1, None, &mut embedder)
            .expect_err("embedder failed"),
        Error::Embedder {
            message: "boom".to_string()
        }
    );
    assert_eq!(state_bytes(&e), before);
    assert_eq!(e.stats(), stats);
    assert_eq!(e.tracks().last_embedded(), last);

    embedder.set(Behavior::NonFinite);
    assert!(matches!(
        e.update_with_embedder(&rows, 0.1, None, &mut embedder),
        Err(Error::EmbeddingValue { row: 0, .. })
    ));
    assert_eq!(state_bytes(&e), before);

    embedder.set(Behavior::WrongCount);
    assert_eq!(
        e.update_with_embedder(&rows, 0.1, None, &mut embedder)
            .expect_err("wrong count"),
        Error::EmbeddingRows { rows: 1, values: 3 }
    );
    assert_eq!(state_bytes(&e), before);

    embedder.set(Behavior::Look(Vec::new()));
    assert_eq!(
        e.update_with_embedder(&rows, 0.1, None, &mut embedder)
            .expect_err("width 0"),
        Error::EmbeddingWidth { value: 0 }
    );
    assert_eq!(state_bytes(&e), before);

    embedder.set(Behavior::Look(vec![1.0, 0.0, 0.0]));
    assert_eq!(
        e.update_with_embedder(&rows, 0.1, None, &mut embedder)
            .expect_err("width changed"),
        Error::EmbeddingWidthChanged {
            expected: 2,
            got: 3
        }
    );
    assert_eq!(state_bytes(&e), before);
    assert_eq!(e.stats(), stats);
    assert_eq!(e.tracks().last_embedded(), last);
}

#[test]
fn an_embedder_error_names_the_input_row_after_a_dropped_row() {
    let options = Options {
        drop_invalid: true,
        ..Options::default()
    };
    let mut e = with_options(&appearance(0.0), options);
    let rows = [
        [f32::NAN, 0.0, 10.0, 10.0, 0.9, 0.0],
        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
    ]
    .concat();
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    embedder.set(Behavior::NonFinite);
    let error = e
        .update_with_embedder(&rows, 0.0, None, &mut embedder)
        .expect_err("non-finite embedder output");
    assert!(matches!(error, Error::EmbeddingValue { row: 1, .. }));
    assert_eq!(e.stats().frames, 0);
    assert!(e.tracks().is_empty());
}

#[test]
fn camera_moves_tracks_before_selection() {
    let mut e = engine(&appearance(1.0));
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    // Track at [0, 0, 10, 10] at t=0.
    e.update_with_embedder(&flat(&[at(0.0)]), 0.0, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 1);
    // The camera moves it 100 px right, and the detection is there.
    let camera = common::Matrix::new([1.0, 0.0, 100.0, 0.0, 1.0, 0.0]);
    e.update_with_embedder(
        &flat(&[at(100.0)]),
        0.1,
        Some(camera.input()),
        &mut embedder,
    )
    .unwrap();
    // It overlaps post-camera, is fresh and has memory: no new embedding.
    assert_eq!(embedder.calls, 1);
    assert_eq!(e.tracks().len(), 1);
}

#[test]
fn oriented_selection_uses_cached_aabb_boxes() {
    let mut s = appearance(1.0);
    s.geometry = tracky_engine::Geometry::Oriented;
    let mut e = engine(&s);
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let angle = std::f32::consts::FRAC_PI_4;
    let track = [50.0_f32, 50.0, 100.0, 10.0, angle, 0.9, 0.0];
    e.update_with_embedder(&track, 0.0, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 1);
    // The embedder sees the tight cached AABB, not [cx, cy, w, h]. The cached
    // bounds round outwards, so a positive size never collapses.
    let sin = f64::from(angle.sin().abs());
    let cos = f64::from(angle.cos().abs());
    let half_x = f64::midpoint(100.0 * cos, 10.0 * sin);
    let half_y = f64::midpoint(100.0 * sin, 10.0 * cos);
    let round_out = |value: f64, up: bool| {
        let rounded = value as f32;
        if up && f64::from(rounded) < value {
            f32::from_bits(rounded.to_bits() + 1)
        } else if !up && f64::from(rounded) > value {
            f32::from_bits(rounded.to_bits() - 1)
        } else {
            rounded
        }
    };
    close(
        &embedder.boxes[0][0],
        &[
            round_out(50.0 - half_x, false),
            round_out(50.0 - half_y, false),
            round_out(50.0 + half_x, true),
            round_out(50.0 + half_y, true),
        ],
    );
    // A box at the AABB corner overlaps the AABB but not the rotated box. It is fresh,
    // has memory and overlaps one track, so it is not embedded.
    let corner = [15.0_f32, 85.0, 2.0, 2.0, 0.0, 0.9, 0.0];
    e.update_with_embedder(&corner, 0.1, None, &mut embedder)
        .unwrap();
    assert_eq!(embedder.calls, 1);
    assert_eq!(e.stats().embedded_boxes, 1);
}

struct RecordingFactor {
    fail: bool,
    calls: usize,
}

impl CustomFactor for RecordingFactor {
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
        if self.fail {
            return Err("custom boom".to_string());
        }
        out.fill(1.0);
        assert_eq!(out.len(), pairs.len());
        Ok(())
    }
}

#[test]
fn selective_reid_with_a_custom_factor_calls_it_and_rolls_back_on_errors() {
    let mut s = appearance(0.0);
    s.stages[0].similarity.push(Term::Custom { index: 0 });
    let mut e = engine(&s);
    let rows = flat(&[at(0.0)]);
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let mut factor = RecordingFactor {
        fail: false,
        calls: 0,
    };

    // No tracks yet, so no candidate pairs and no custom call.
    let out = e
        .update_with_embedder_and_custom(&rows, 0.0, None, &mut embedder, Some(&mut factor))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(factor.calls, 0);

    // A candidate pair calls the factor and keeps the match.
    let out = e
        .update_with_embedder_and_custom(&rows, 0.1, None, &mut embedder, Some(&mut factor))
        .unwrap();
    assert_eq!(out.ids, [1]);
    assert_eq!(factor.calls, 1);

    // A factor error reports the custom error and rolls the whole frame back.
    let before = state_bytes(&e);
    let stats = e.stats();
    factor.fail = true;
    let error = e
        .update_with_embedder_and_custom(&rows, 0.2, None, &mut embedder, Some(&mut factor))
        .expect_err("custom factor failed");
    assert_eq!(
        error,
        Error::Custom {
            stage: 0,
            factor_index: 0,
            message: "custom boom".to_string(),
        }
    );
    assert_eq!(state_bytes(&e), before);
    assert_eq!(e.stats(), stats);
}

#[test]
fn state_round_trip_keeps_last_embedded_and_embedder_stats() {
    let s = appearance(1.0);
    let mut original = engine(&s);
    let mut embedder = TestEmbedder::new(&[1.0, 0.0]);
    let rows = flat(&[at(0.0)]);
    original
        .update_with_embedder(&rows, 0.5, None, &mut embedder)
        .unwrap();
    assert_eq!(original.stats().embedder_calls, 1);
    assert_eq!(original.stats().embedded_boxes, 1);
    assert_eq!(original.tracks().last_embedded(), [0.5]);

    let saved = state_bytes(&original);
    let mut restored = engine(&s);
    restored
        .restore_state(&mut Reader::new(&saved))
        .expect("restored");
    assert_eq!(state_bytes(&restored), saved);
    assert_eq!(restored.stats().embedder_calls, 1);
    assert_eq!(restored.stats().embedded_boxes, 1);
    assert_eq!(restored.tracks().last_embedded(), [0.5]);

    let mut next = TestEmbedder::new(&[1.0, 0.0]);
    // 0.5 s after the saved embedding: still fresh.
    restored
        .update_with_embedder(&rows, 1.0, None, &mut next)
        .unwrap();
    assert_eq!(next.calls, 0);
    // 1.1 s after it: refreshed.
    restored
        .update_with_embedder(&rows, 1.6, None, &mut next)
        .unwrap();
    assert_eq!(next.calls, 1);
    assert_eq!(restored.stats().embedder_calls, 2);
    assert_eq!(restored.stats().embedded_boxes, 2);
}
