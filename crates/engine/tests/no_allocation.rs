//! After warm-up, a frame must not touch the heap.

// A counting global allocator cannot be written without `unsafe`.
#![allow(unsafe_code)]

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use common::{ALL, KALMAN, Matrix, scene, spec, stage, with_options};
use tracky_engine::{
    AppearanceBonus, AppearanceFloor, ClassOverride, Confidence, ConstantVelocity, Direction,
    Embedder, EmbeddingInput, Geometry, Mahalanobis, Memory, Motion, Options, Shape, Spec, Stage,
    Term, dets, states,
};

thread_local! {
    /// Allocations made by this thread. Constant initialisers and no
    /// destructor, so reading it inside the allocator cannot allocate.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

fn count() {
    let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
}

// SAFETY: every call is passed on unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: same contract as this function.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: same contract as this function.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: same contract as this function.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as this function.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations() -> usize {
    ALLOCATIONS.with(Cell::get)
}

/// Everything that needs a buffer: subsets, factors, classes, several stages,
/// eviction, refusal, dropped rows and both sizes of overlap.
fn base() -> Spec {
    let mut s = spec();
    s.stages[0].similarity = vec![Term::Iou { buffer: 0.2 }, Term::Score];
    s.stages
        .push(stage(dets::STRONG | dets::WEAK, states::LOST, 0.1));
    s.lifecycle.confirm_hits = 3;
    s.lifecycle.max_tracks = 100;
    s
}

#[test]
#[allow(clippy::too_many_lines)] // One block after another, with its comment.
fn frames_do_not_allocate_after_warm_up() {
    let before = allocations();
    drop(black_box(Vec::<u8>::with_capacity(1)));
    assert!(allocations() > before, "the counter does not count");

    // The blocks of `ocsort`.
    let mut observed = base();
    observed.motion = Motion::ConstantVelocity(ConstantVelocity {
        replay_gaps: true,
        ..KALMAN
    });
    observed.stages[0].prefer = vec![Direction {
        per_radian: 0.2,
        steps: 3,
        min_shift: 0.1,
    }];
    observed.stages[1].similarity = vec![Term::IouLastSeen { buffer: 0.0 }];

    // Those of `cbiou`.
    let mut averaged = base();
    averaged.motion = Motion::AverageVelocity { steps: 30 };

    // Those of `sfsort`.
    let mut still = base();
    still.motion = Motion::Stationary;
    still.stages[0].similarity = vec![Term::Bbsi];
    still.stages[0].min_similarity = 0.5;
    still.stages[0].min_similarity_per_tenfold = 0.05;
    still.scores.strong_per_tenfold = -0.1;
    still.scores.new_track_per_tenfold = 0.1;
    still.lifecycle.edge_margin = 0.1;
    still.lifecycle.edge_unseen_s = 0.3;
    still.image_size = Some((900.0, 900.0));

    // Appearance: a floor and a bonus in the first stage, with the memory by score and a
    // direction, so that every per-stage buffer of appearance is used.
    let mut appearing = base();
    appearing.stages[0].floor = Some(AppearanceFloor {
        max_distance: 0.25,
        min_iou: 0.5,
    });
    appearing.stages[0].bonus = Some(AppearanceBonus {
        weight: 0.75,
        boost: 0.5,
    });
    appearing.stages[0].prefer = vec![Direction {
        per_radian: 0.2,
        steps: 3,
        min_shift: 0.1,
    }];
    appearing.memory = Some(Memory {
        keep: 0.95,
        by_score: true,
        refresh_s: 1.0,
    });

    // Fading of lost tracks, on the same stages as `base`.
    let mut fading = base();
    fading.lifecycle.fade_s = 0.5;
    fading.lifecycle.fade_to = 0.3;

    // Those of `hybridsort`: HeightOverlap in every stage and Confidence after pruning.
    let mut hybrid = base();
    hybrid.motion = Motion::ConstantVelocity(ConstantVelocity {
        replay_gaps: true,
        ..KALMAN
    });
    hybrid.stages[0].similarity = vec![Term::Iou { buffer: 0.0 }, Term::HeightOverlap];
    hybrid.stages[0].confidence = Some(Confidence { weight: 0.2 });
    hybrid.stages[1].similarity = vec![Term::Iou { buffer: 0.0 }, Term::HeightOverlap];
    hybrid.stages[1].confidence = Some(Confidence { weight: 0.2 });
    let mut recovery = stage(dets::STRONG, ALL, 0.2);
    recovery.similarity = vec![Term::IouLastSeen { buffer: 0.0 }, Term::HeightOverlap];
    hybrid.stages.push(recovery);

    // Those of `boosttrack`: Shape and Mahalanobis after Confidence, in one stage.
    let mut boosted = base();
    boosted.stages = vec![Stage {
        dets: dets::STRONG | dets::WEAK,
        tracks: ALL,
        similarity: vec![Term::Iou { buffer: 0.15 }],
        min_similarity: 0.25,
        min_similarity_per_tenfold: 0.0,
        prefer: Vec::new(),
        confidence: None,
        floor: None,
        bonus: None,
        shape: Some(Shape { weight: 0.25 }),
        mahalanobis: Some(Mahalanobis { weight: 0.25 }),
    }];

    // An appearance-only re-identification stage for lost tracks, with a memory.
    let mut reid = base();
    reid.stages.push(Stage {
        dets: dets::STRONG,
        tracks: states::LOST,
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
    reid.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s: 1.0,
    });

    // Track-Aware Initialization: candidates sorted in a reusable buffer.
    let mut track_aware = base();
    track_aware.lifecycle.new_track_max_iou = 0.5;

    // Per-class overrides, both with and without class groups.
    let mut overrides = base();
    overrides.per_class = vec![
        ClassOverride {
            class_id: 1,
            strong: Some(0.5),
            weak: Some(0.05),
            new_track: Some(0.7),
            confirm_hits: Some(2),
            max_unseen_s: Some(2.0),
            edge_unseen_s: Some(0.1),
            fade_s: Some(1.0),
            fade_to: Some(0.2),
            new_track_max_iou: Some(0.5),
        },
        ClassOverride {
            class_id: 2,
            fade_s: Some(0.0),
            fade_to: Some(0.4),
            ..ClassOverride::default()
        },
    ];
    let mut grouped = overrides.clone();
    grouped.class_groups = vec![vec![0, 1, 2]];
    grouped.lifecycle.edge_margin = 0.1;
    grouped.image_size = Some((900.0, 900.0));

    let axes = [
        base(),
        observed,
        averaged,
        still,
        appearing,
        fading,
        hybrid,
        boosted,
        reid,
        track_aware,
        overrides,
        grouped,
    ];
    for s in &axes {
        check(s);
    }
    for mut s in axes {
        s.geometry = Geometry::Oriented;
        check(&s);
    }
}

/// A deterministic embedder that allocates nothing once `out` has grown.
struct FixedEmbedder {
    width: usize,
}

impl Embedder for FixedEmbedder {
    fn embed(&mut self, boxes: &[[f32; 4]], out: &mut Vec<f32>) -> Result<usize, String> {
        out.clear();
        out.resize(boxes.len() * self.width, 0.0);
        for (i, row) in out.chunks_exact_mut(self.width).enumerate() {
            row[0] = 1.0;
            if self.width > 1 {
                row[1] = 0.1 * (i as f32 + 1.0);
            }
        }
        Ok(self.width)
    }
}

#[test]
fn selective_reid_frames_do_not_allocate_after_warm_up() {
    let mut every_frame = base();
    every_frame.stages[0].floor = Some(AppearanceFloor {
        max_distance: 0.25,
        min_iou: 0.5,
    });
    every_frame.stages[0].bonus = Some(AppearanceBonus {
        weight: 0.75,
        boost: 0.5,
    });
    every_frame.memory = Some(Memory {
        keep: 0.9,
        by_score: true,
        refresh_s: 0.0,
    });

    let mut refreshing = every_frame.clone();
    refreshing.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s: 1.0,
    });

    let mut reid = refreshing.clone();
    reid.stages.push(Stage {
        dets: dets::STRONG,
        tracks: states::LOST,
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

    for s in [&every_frame, &refreshing, &reid] {
        check_selective(s);
    }
    for mut s in [every_frame, refreshing, reid] {
        s.geometry = Geometry::Oriented;
        check_selective(&s);
    }
}

fn check_selective(s: &Spec) {
    let oriented = s.geometry == Geometry::Oriented;
    let options = Options {
        include: states::TENTATIVE | states::LOST,
        drop_invalid: true,
        skip_bad_time: true,
    };
    let mut frames = scene(2, 120, 20, 3);
    if oriented {
        frames = frames
            .into_iter()
            .enumerate()
            .map(|(frame, rows)| {
                let mut out = Vec::with_capacity(rows.len() / 6 * 7);
                for (i, row) in rows.chunks_exact(6).enumerate() {
                    let [x1, y1, x2, y2, score, class] = row.try_into().expect("six columns");
                    let cx = f32::midpoint(x1, x2);
                    let cy = f32::midpoint(y1, y2);
                    let w = x2 - x1;
                    let h = y2 - y1;
                    let angle = (((i * 37 + frame * 13) % 628) as f32) / 100.0 - 3.0;
                    out.extend([cx, cy, w, h, angle, score, class]);
                }
                out
            })
            .collect();
    }
    for rows in frames.iter_mut().step_by(7) {
        if oriented {
            rows.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0]);
        } else {
            rows.extend([0.0, 0.0, 0.0, 0.0, 0.9, 0.0]);
        }
    }
    let pans = [
        Matrix::new([1.0, 0.0, 1.5, 0.0, 1.0, -0.5]),
        Matrix::new([1.0, 0.0, -2.0, 0.0, 1.0, 0.25]),
    ];
    let zoom = Matrix::new([1.01, 0.0, 0.0, 0.0, 0.99, 0.0]);
    let mut embedder = FixedEmbedder { width: 8 };
    let mut engine = with_options(s, options);
    // Warm-up: one full run, so every buffer, including the rollback snapshot, has grown.
    for (f, rows) in frames.iter().enumerate() {
        let time = f as f64 / 30.0;
        engine
            .update_with_embedder(rows, time, Some(pans[f % 2].input()), &mut embedder)
            .unwrap();
        engine
            .update_with_embedder(rows, time, Some(zoom.input()), &mut embedder)
            .unwrap();
    }
    engine.reset();

    for (f, rows) in frames.iter().enumerate() {
        let time = f as f64 / 30.0;
        let before = allocations();
        engine
            .update_with_embedder(rows, time, Some(pans[f % 2].input()), &mut embedder)
            .unwrap();
        engine
            .update_with_embedder(rows, time, Some(zoom.input()), &mut embedder)
            .unwrap();
        assert_eq!(allocations() - before, 0, "frame {f}");
    }
    let stats = engine.stats();
    assert!(
        stats.embedder_calls > 0 && stats.embedded_boxes > 0,
        "{stats:?}"
    );
    assert!(stats.invalid_boxes > 0 && stats.skipped_frames > 0);
}

#[test]
fn p2_features_do_not_allocate_after_warm_up() {
    for oriented in [false, true] {
        let mut s = base();
        s.geometry = if oriented {
            Geometry::Oriented
        } else {
            Geometry::AxisAligned
        };
        s.lifecycle.reentry_unseen_s = 8.0;
        s.lifecycle.reentry_margin = 0.0;
        s.lifecycle.reentry_min_pan = 0.35;
        s.lifecycle.reentry_pan_tau_s = 3.0;
        s.image_size = Some((900.0, 900.0));
        s.motion = Motion::ConstantVelocity(ConstantVelocity {
            noise_by_score: true,
            noise_score_scale: 2.5,
            noise_score_floor: 0.25,
            freeze_lost_size: true,
            ..KALMAN
        });
        let mut reentry = stage(dets::STRONG, states::REENTRY, 0.05);
        reentry.similarity = vec![Term::IouLastSeen { buffer: 0.3 }, Term::HeightOverlap];
        s.stages.push(reentry);

        let mut frames = scene(1, 120, 100, 3);
        if oriented {
            frames = frames
                .into_iter()
                .enumerate()
                .map(|(frame, rows)| {
                    let mut out = Vec::with_capacity(rows.len() / 6 * 7);
                    for (i, row) in rows.chunks_exact(6).enumerate() {
                        let [x1, y1, x2, y2, score, class] = row.try_into().expect("six columns");
                        let angle = (((i * 37 + frame * 13) % 628) as f32) / 100.0 - 3.0;
                        out.extend([
                            f32::midpoint(x1, x2),
                            f32::midpoint(y1, y2),
                            x2 - x1,
                            y2 - y1,
                            angle,
                            score,
                            class,
                        ]);
                    }
                    out
                })
                .collect();
        }
        let options = Options {
            include: states::TENTATIVE | states::LOST,
            drop_invalid: true,
            skip_bad_time: true,
        };
        let pans = [
            Matrix::new([1.0, 0.0, 4.0, 0.0, 1.0, -1.0]),
            Matrix::new([1.0, 0.0, -3.0, 0.0, 1.0, 0.5]),
        ];
        let mut engine = with_options(&s, options);
        // Warm-up over every buffer, both with a camera matrix and without one.
        for (f, rows) in frames.iter().enumerate() {
            let time = f as f64 / 30.0;
            let camera = if f % 2 == 0 {
                Some(pans[f % 4 / 2].input())
            } else {
                None
            };
            engine.update(rows, time, camera, None).unwrap();
        }
        engine.reset();
        for (f, rows) in frames.iter().enumerate() {
            let time = f as f64 / 30.0;
            let camera = if f % 2 == 0 {
                Some(pans[f % 4 / 2].input())
            } else {
                None
            };
            let before = allocations();
            engine.update(rows, time, camera, None).unwrap();
            assert_eq!(allocations() - before, 0, "oriented {oriented}, frame {f}");
        }
    }
}

fn check(s: &Spec) {
    let oriented = s.geometry == Geometry::Oriented;
    let options = Options {
        include: states::TENTATIVE | states::LOST,
        drop_invalid: true,
        skip_bad_time: true,
    };
    let mut frames = scene(1, 200, 200, 3);
    if oriented {
        frames = frames
            .into_iter()
            .enumerate()
            .map(|(frame, rows)| {
                let mut out = Vec::with_capacity(rows.len() / 6 * 7);
                for (i, row) in rows.chunks_exact(6).enumerate() {
                    let [x1, y1, x2, y2, score, class] = row.try_into().expect("six columns");
                    let cx = f32::midpoint(x1, x2);
                    let cy = f32::midpoint(y1, y2);
                    let w = x2 - x1;
                    let h = y2 - y1;
                    let angle = (((i * 37 + frame * 13) % 628) as f32) / 100.0 - 3.0;
                    out.extend([cx, cy, w, h, angle, score, class]);
                }
                out
            })
            .collect();
    }
    let width = if oriented { 7 } else { 6 };
    for rows in frames.iter_mut().step_by(5) {
        if oriented {
            rows.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0]);
        } else {
            rows.extend([0.0, 0.0, 0.0, 0.0, 0.9, 0.0]);
        }
    }
    // Embeddings for every row, 8 numbers each, made before anything is measured.
    let embeddings: Vec<Vec<f32>> = frames
        .iter()
        .map(|rows| {
            (0..rows.len() / width * 8)
                .map(|i| (i * 7 % 13) as f32 - 6.0)
                .collect()
        })
        .collect();
    let input = |f: usize| {
        s.memory.map(|_| EmbeddingInput {
            dim: 8,
            values: &embeddings[f],
        })
    };
    let mut engine = with_options(s, options);
    // A camera on every frame: a pan, then a zoom on the second call, which is skipped
    // and keeps its matrix for the next frame.
    let pans = [
        Matrix::new([1.0, 0.0, 1.5, 0.0, 1.0, -0.5]),
        Matrix::new([1.0, 0.0, -2.0, 0.0, 1.0, 0.25]),
    ];
    let zoom = Matrix::new([1.01, 0.0, 0.0, 0.0, 0.99, 0.0]);
    // Warm-up is one full run, so every buffer has met its largest frame.
    for (f, rows) in frames.iter().enumerate() {
        let time = f as f64 / 30.0;
        engine
            .update(rows, time, Some(pans[f % 2].input()), input(f))
            .unwrap();
        engine
            .update(rows, time, Some(zoom.input()), input(f))
            .unwrap();
    }
    engine.reset();

    for (f, rows) in frames.iter().enumerate() {
        let time = f as f64 / 30.0;
        let before = allocations();
        engine
            .update(rows, time, Some(pans[f % 2].input()), input(f))
            .unwrap();
        engine
            .update(rows, time, Some(zoom.input()), input(f))
            .unwrap();
        assert_eq!(allocations() - before, 0, "frame {f}");
    }
    let stats = engine.stats();
    assert!(
        stats.tracks_evicted > 0 && stats.tracks_refused > 0,
        "{stats:?}"
    );
    assert!(stats.invalid_boxes > 0 && stats.skipped_frames > 0);
}
