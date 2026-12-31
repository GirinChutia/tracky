//! What the engine costs over a tracker written by hand for one algorithm.
//!
//! `cargo run --release -p tracky-engine --example overhead`
//!
//! Both sides run `ByteTrack` (strong 0.6, weak 0.1, minimum `IoU` 0.2 in both
//! stages, confirmed at once, lost tracks kept 1 s, one class rule) with the
//! core routines, on the same frames. They take turns frame by frame, the first
//! one alternating, and their ids and boxes are compared on every frame. The
//! project gate is an overhead of at most 5% in the median.

// As in the engine: `&` keeps loops vectorisable. The tracker is one function
// per step on purpose.
#![allow(clippy::needless_bitwise_bool, clippy::too_many_lines)]

use std::hint::black_box;
use std::time::Instant;

use tracky_core::assignment::Assigner;
use tracky_core::boxes::{Boxes, BoxesRef};
use tracky_core::candidates::Candidates;
use tracky_core::filter::Noise;
use tracky_core::overlap::{Gating, OverlapScratch, iou_candidates};
use tracky_core::tracks::{TrackState, Tracks};
use tracky_engine::{
    ConstantVelocity, Engine, Geometry, Lifecycle, Motion, Options, Plan, ScoreLevels, Spec, Stage,
    Term, dets, states,
};

const SIZES: [usize; 4] = [30, 100, 200, 500];
const FRAMES: usize = 300;
/// Passes over the frames per size, each with two new trackers. The first is
/// warm-up.
const PASSES: usize = 16;

const STRONG: f32 = 0.6;
const WEAK: f32 = 0.1;
const MIN_IOU: f32 = 0.2;
const MAX_UNSEEN: f64 = 1.0;
const MAX_TRACKS: usize = 1000;
const NOISE: Noise = Noise {
    q_pos: 0.35 * 0.35,
    q_vel: 0.75 * 0.75,
    r: 0.05 * 0.05,
    var_pos: 0.05 * 0.05,
    var_vel: 1.0,
};

fn engine() -> Engine {
    let stage = |dets| Stage {
        dets,
        tracks: states::TENTATIVE | states::CONFIRMED | states::LOST,
        similarity: vec![Term::Iou { buffer: 0.0 }],
        min_similarity: MIN_IOU,
        min_similarity_per_tenfold: 0.0,
        prefer: Vec::new(),
        confidence: None,
        floor: None,
        bonus: None,
        shape: None,
        mahalanobis: None,
    };
    let spec = Spec {
        scores: ScoreLevels {
            strong: STRONG,
            weak: WEAK,
            new_track: STRONG,
            strong_per_tenfold: 0.0,
            new_track_per_tenfold: 0.0,
        },
        geometry: Geometry::AxisAligned,
        motion: Motion::ConstantVelocity(ConstantVelocity {
            position_noise: 0.35,
            velocity_noise: 0.75,
            detection_noise: 0.05,
            start_position_noise: 0.05,
            start_velocity_noise: 1.0,
            replay_gaps: false,
            noise_by_score: false,
            noise_score_scale: 2.5,
            noise_score_floor: 0.25,
            freeze_lost_size: false,
        }),
        stages: vec![stage(dets::STRONG), stage(dets::WEAK)],
        lifecycle: Lifecycle {
            confirm_hits: 1,
            max_unseen_s: MAX_UNSEEN,
            new_track_max_iou: 1.0,
            max_tracks: MAX_TRACKS,
            edge_margin: 0.0,
            edge_unseen_s: MAX_UNSEEN,
            fade_s: 0.0,
            fade_to: 0.5,
            reentry_unseen_s: 0.0,
            reentry_margin: 0.0,
            reentry_min_pan: 0.35,
            reentry_pan_tau_s: 3.0,
        },
        same_class: true,
        image_size: None,
        memory: None,
        per_class: Vec::new(),
        class_groups: Vec::new(),
    };
    Engine::new(Plan::new(&spec).expect("valid"), Options::default()).expect("valid")
}

/// Detections of one score level, or unmatched tracks, with their rows in the
/// full arrays.
#[derive(Default)]
struct Part {
    index: Vec<u32>,
    boxes: Boxes,
}

impl Part {
    /// Copy the boxes named by `index`, one edge at a time.
    fn gather(&mut self, from: BoxesRef<'_>) {
        for (to, from) in [
            (&mut self.boxes.x1, from.x1),
            (&mut self.boxes.y1, from.y1),
            (&mut self.boxes.x2, from.x2),
            (&mut self.boxes.y2, from.y2),
        ] {
            to.clear();
            to.extend(self.index.iter().map(|&i| from[i as usize]));
        }
    }
}

#[derive(Default)]
struct Out {
    ids: Vec<i64>,
    boxes: Vec<[f32; 4]>,
    scores: Vec<f32>,
    class_ids: Vec<i32>,
    det_index: Vec<i32>,
    states: Vec<u8>,
    age_s: Vec<f32>,
    unseen_s: Vec<f32>,
}

/// `ByteTrack` and nothing else.
struct Hand {
    tracks: Tracks,
    time: Option<f64>,
    boxes: Boxes,
    dets: Boxes,
    score: Vec<f32>,
    class_id: Vec<i32>,
    strong: Part,
    weak: Part,
    left: Part,
    overlap: OverlapScratch,
    candidates: Candidates,
    assigner: Assigner,
    pairs: Vec<(u32, u32)>,
    rows: Vec<u32>,
    cols: Vec<u32>,
    r_scale: Vec<f32>,
    used: Vec<bool>,
    out: Out,
}

impl Hand {
    fn new() -> Self {
        Self {
            tracks: Tracks::new(MAX_TRACKS),
            time: None,
            boxes: Boxes::default(),
            dets: Boxes::default(),
            score: Vec::new(),
            class_id: Vec::new(),
            strong: Part::default(),
            weak: Part::default(),
            left: Part::default(),
            overlap: OverlapScratch::default(),
            candidates: Candidates::default(),
            assigner: Assigner::default(),
            pairs: Vec::new(),
            rows: Vec::new(),
            cols: Vec::new(),
            r_scale: Vec::new(),
            used: Vec::new(),
            out: Out::default(),
        }
    }

    /// Copy the frame into one array per field, checking it on the way.
    fn read(&mut self, rows: &[f32]) {
        let n = rows.len() / 6;
        let Boxes { x1, y1, x2, y2 } = &mut self.dets;
        for v in [&mut *x1, y1, x2, y2, &mut self.score] {
            v.resize(n, 0.0);
        }
        self.class_id.resize(n, 0);
        let (x1, y1) = (&mut x1[..n], &mut y1[..n]);
        let (x2, y2) = (&mut x2[..n], &mut y2[..n]);
        let score = &mut self.score[..n];
        let class_id = &mut self.class_id[..n];
        let mut all_valid = true;
        for (i, row) in rows.chunks_exact(6).enumerate().take(n) {
            let row: &[f32; 6] = row.try_into().expect("chunks of 6");
            [x1[i], y1[i], x2[i], y2[i], score[i]] = [row[0], row[1], row[2], row[3], row[4]];
            class_id[i] = row[5] as i32;
            let near = |v: f32| v.abs() <= 1e6;
            all_valid &= (row[2] > row[0])
                & (row[3] > row[1])
                & near(row[0])
                & near(row[1])
                & near(row[2])
                & near(row[3])
                & (row[4] >= 0.0)
                & (row[4] <= 1.0)
                & (row[5].abs() <= 16_777_216.0);
            #[allow(clippy::float_cmp)]
            {
                all_valid &= row[5].trunc() == row[5];
            }
        }
        assert!(all_valid, "the scene has no invalid detections");
    }

    fn predict(&mut self, time: f64) {
        if let Some(previous) = self.time {
            self.tracks.predict((time - previous) as f32, NOISE);
        }
        self.time = Some(time);
        self.tracks.write_boxes(&mut self.boxes);
        let within = |values: &[f32], limit: f32| {
            values.iter().fold(true, |all, &v| all & (v.abs() <= limit))
        };
        let b = &self.boxes;
        let t = &self.tracks;
        let usable = [&b.x1, &b.y1, &b.x2, &b.y2].iter().all(|v| within(v, 1e6))
            && [t.cx(), t.cy(), t.w(), t.h()].iter().all(|c| {
                [&c.vel, &c.p_pp, &c.p_pv, &c.p_vv]
                    .iter()
                    .all(|v| within(v, f32::MAX))
            });
        assert!(usable, "the scene loses no track this way");
        self.tracks.det_index_mut().fill(-1);
    }

    /// Match `tracks` (rows `track_index` of the storage, or all of them) with
    /// the detections of `part`.
    #[allow(clippy::too_many_arguments)]
    fn stage(&mut self, second: bool, check_class: bool) {
        let part = if second { &self.weak } else { &self.strong };
        let tracks = if second {
            self.left.boxes.as_ref()
        } else {
            self.boxes.as_ref()
        };
        if tracks.is_empty() || part.index.is_empty() {
            return;
        }
        iou_candidates(
            tracks,
            part.boxes.as_ref(),
            MIN_IOU,
            0.0,
            Gating::Auto,
            &mut self.overlap,
            &mut self.candidates,
        );
        if check_class {
            let c = &mut self.candidates;
            let (mut start, mut kept) = (0, 0);
            for row in 0..c.row_start.len() - 1 {
                let track = if second {
                    self.left.index[row] as usize
                } else {
                    row
                };
                let class = self.tracks.class_id()[track];
                let end = c.row_start[row + 1] as usize;
                for k in start..end {
                    let col = c.col[k];
                    c.col[kept] = col;
                    c.gain[kept] = c.gain[k];
                    let det = part.index[col as usize] as usize;
                    kept += usize::from(self.class_id[det] == class);
                }
                start = end;
                c.row_start[row + 1] = kept as u32;
            }
            c.col.truncate(kept);
            c.gain.truncate(kept);
        }
        self.assigner.solve(&self.candidates, &mut self.pairs);
        for &(row, col) in &self.pairs {
            let row = if second {
                self.left.index[row as usize]
            } else {
                row
            };
            let col = part.index[col as usize];
            self.rows.push(row);
            self.cols.push(col);
            self.used[col as usize] = true;
        }
    }

    fn update(&mut self, input: &[f32], time: f64) -> &Out {
        self.read(input);
        self.predict(time);

        self.strong.index.clear();
        self.weak.index.clear();
        for (i, &s) in self.score.iter().enumerate() {
            if s > STRONG {
                self.strong.index.push(i as u32);
            } else if s > WEAK {
                self.weak.index.push(i as u32);
            }
        }
        self.strong.gather(self.dets.as_ref());
        self.weak.gather(self.dets.as_ref());
        self.used.clear();
        self.used.resize(self.score.len(), false);
        self.rows.clear();
        self.cols.clear();

        // Classes are only compared if some pair could differ.
        let check_class = self.class_id.first().is_some_and(|&first| {
            let same = |v: &[i32]| v.iter().fold(true, |all, &c| all & (c == first));
            !(same(&self.class_id) && same(self.tracks.class_id()))
        });
        self.stage(false, check_class);
        // The tracks the first stage left. `rows` ascends at this point.
        self.left.index.clear();
        let mut matched = self.rows.iter().peekable();
        for i in 0..self.tracks.len() {
            if matched.next_if(|&&row| row as usize == i).is_none() {
                self.left.index.push(i as u32);
            }
        }
        self.left.gather(self.boxes.as_ref());
        self.stage(true, check_class);

        let dets = self.dets.as_ref();
        self.r_scale.resize(self.rows.len(), 1.0);
        self.tracks
            .correct(&self.rows, dets, &self.cols, &self.r_scale, NOISE);
        for (&row, &col) in self.rows.iter().zip(&self.cols) {
            let c = col as usize;
            self.tracks.set_match(
                row as usize,
                self.score[c],
                self.class_id[c],
                col as i32,
                time,
            );
        }
        for row in 0..self.tracks.len() {
            let state = if self.tracks.det_index()[row] >= 0 {
                TrackState::Confirmed
            } else {
                TrackState::Lost
            };
            self.tracks.state_mut()[row] = state;
        }
        self.tracks.retain(|t, row| {
            t.det_index()[row] >= 0 || time - t.last_seen()[row] <= MAX_UNSEEN + 1e-6
        });
        for &i in &self.strong.index {
            let i = i as usize;
            if self.used[i] {
                continue;
            }
            if self.tracks.len() == MAX_TRACKS {
                let Some(oldest) = self.tracks.longest_unseen_lost() else {
                    break;
                };
                self.tracks.remove(oldest);
            }
            let d = &self.dets;
            let row = self
                .tracks
                .add(
                    [d.x1[i], d.y1[i], d.x2[i], d.y2[i]],
                    self.score[i],
                    self.class_id[i],
                    i as i32,
                    time,
                    NOISE,
                )
                .expect("there is a free row");
            self.tracks.state_mut()[row] = TrackState::Confirmed;
        }

        let t = &self.tracks;
        let o = &mut self.out;
        o.ids.clear();
        o.boxes.clear();
        o.scores.clear();
        o.class_ids.clear();
        o.det_index.clear();
        o.states.clear();
        o.age_s.clear();
        o.unseen_s.clear();
        for i in 0..t.len() {
            if t.state()[i] != TrackState::Confirmed {
                continue;
            }
            let (cx, cy) = (t.cx().pos[i], t.cy().pos[i]);
            let (half_w, half_h) = (0.5 * t.w().pos[i], 0.5 * t.h().pos[i]);
            o.ids.push(t.id()[i]);
            o.boxes
                .push([cx - half_w, cy - half_h, cx + half_w, cy + half_h]);
            o.scores.push(t.score()[i]);
            o.class_ids.push(t.class_id()[i]);
            o.det_index.push(t.det_index()[i]);
            o.states.push(t.state()[i] as u8);
            o.age_s.push((time - t.start_time()[i]) as f32);
            o.unseen_s.push((time - t.last_seen()[i]) as f32);
        }
        &self.out
    }
}

/// `SplitMix64`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, low: f32, high: f32) -> f32 {
        let unit = (self.next() >> 40) as f32 / (1_u64 << 24) as f32;
        low + unit * (high - low)
    }
}

/// `n` objects moving over a 1920 by 1080 image: a tenth of them detected
/// weakly and a tenth missed in each frame, a twentieth as many false
/// detections, shuffled.
fn scene(n: usize) -> Vec<Vec<f32>> {
    let mut rng = Rng(n as u64);
    let objects: Vec<[f32; 6]> = (0..n)
        .map(|_| {
            [
                rng.uniform(0.0, 1920.0),
                rng.uniform(0.0, 1080.0),
                rng.uniform(30.0, 90.0),
                rng.uniform(60.0, 180.0),
                rng.uniform(-60.0, 60.0),
                rng.uniform(-20.0, 20.0),
            ]
        })
        .collect();
    (0..FRAMES)
        .map(|f| {
            let time = f as f32 / 30.0;
            let mut rows = Vec::with_capacity(n + n / 20);
            let mut row = |rng: &mut Rng, cx: f32, cy: f32, w: f32, h: f32, score: f32| {
                let (x, y) = (cx + rng.uniform(-1.5, 1.5), cy + rng.uniform(-1.5, 1.5));
                rows.push([
                    x - w / 2.0,
                    y - h / 2.0,
                    x + w / 2.0,
                    y + h / 2.0,
                    score,
                    0.0,
                ]);
            };
            for &[x, y, w, h, vx, vy] in &objects {
                let chance = rng.uniform(0.0, 1.0);
                if chance < 0.1 {
                    continue;
                }
                let score = if chance < 0.2 {
                    rng.uniform(0.15, 0.55)
                } else {
                    rng.uniform(0.65, 1.0)
                };
                row(&mut rng, x + vx * time, y + vy * time, w, h, score);
            }
            for _ in 0..n / 20 {
                let (x, y) = (rng.uniform(0.0, 1920.0), rng.uniform(0.0, 1080.0));
                let score = rng.uniform(0.0, 1.0);
                row(&mut rng, x, y, 50.0, 100.0, score);
            }
            for i in (1..rows.len()).rev() {
                rows.swap(i, (rng.next() % (i as u64 + 1)) as usize);
            }
            rows.concat()
        })
        .collect()
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() {
    println!(
        "median microseconds per frame, {FRAMES} frames, {} passes",
        PASSES - 1
    );
    println!(
        "{:>6} {:>10} {:>10} {:>10}",
        "boxes", "by hand", "engine", "overhead"
    );
    for n in SIZES {
        let frames = scene(n);
        check(&frames);
        let (mut by_hand, mut by_engine) = (Vec::new(), Vec::new());
        for pass in 0..PASSES {
            let mut hand = Hand::new();
            let mut engine = engine();
            for (f, frame) in frames.iter().enumerate() {
                let time = f as f64 / 30.0;
                let mut run_hand = || {
                    let start = Instant::now();
                    black_box(hand.update(black_box(frame), time));
                    start.elapsed().as_secs_f64() * 1e6
                };
                let mut run_engine = || {
                    let start = Instant::now();
                    black_box(
                        engine
                            .update(black_box(frame), time, None, None)
                            .expect("valid"),
                    );
                    start.elapsed().as_secs_f64() * 1e6
                };
                let (a, b) = if (f + pass) % 2 == 0 {
                    let a = run_hand();
                    (a, run_engine())
                } else {
                    let b = run_engine();
                    (run_hand(), b)
                };
                // The first pass is warm-up.
                if pass > 0 {
                    by_hand.push(a);
                    by_engine.push(b);
                }
            }
        }
        let (a, b) = (median(&mut by_hand), median(&mut by_engine));
        println!("{n:>6} {a:>10.2} {b:>10.2} {:>9.1}%", (b / a - 1.0) * 100.0);
    }
}

/// Both must report the same ids and boxes, bit for bit, on every frame.
fn check(frames: &[Vec<f32>]) {
    let mut hand = Hand::new();
    let mut engine = engine();
    for (f, frame) in frames.iter().enumerate() {
        let time = f as f64 / 30.0;
        let a = hand.update(frame, time);
        let b = engine.update(frame, time, None, None).expect("valid");
        assert_eq!(a.ids, b.ids, "ids at frame {f}");
        assert_eq!(a.boxes, b.boxes, "boxes at frame {f}");
        assert_eq!(a.det_index, b.det_index, "rows at frame {f}");
        assert_eq!(a.scores, b.scores, "scores at frame {f}");
    }
    let stats = engine.stats();
    assert!(stats.ignored_boxes > 0 && stats.tracks_started > 0);
}
