//! Configs, frames and state snapshots shared by the engine tests.

#![allow(dead_code)] // No test crate uses all of it.

use tracky_engine::{
    CameraInput, ConstantVelocity, Engine, Geometry, Lifecycle, Motion, Options, Plan, ScoreLevels,
    Spec, Stage, Term, dets, states,
};

/// Every track, in any state.
pub const ALL: u8 = states::TENTATIVE | states::CONFIRMED | states::LOST;

pub const IOU: Term = Term::Iou { buffer: 0.0 };

pub fn stage(dets: u8, tracks: u8, min_similarity: f32) -> Stage {
    Stage {
        dets,
        tracks,
        similarity: vec![IOU],
        min_similarity,
        min_similarity_per_tenfold: 0.0,
        prefer: Vec::new(),
        confidence: None,
        floor: None,
        bonus: None,
        shape: None,
        mahalanobis: None,
    }
}

/// The Kalman filter of [`spec`].
pub const KALMAN: ConstantVelocity = ConstantVelocity {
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
};

/// The `ByteTrack` preset.
pub fn spec() -> Spec {
    Spec {
        scores: ScoreLevels {
            strong: 0.6,
            weak: 0.1,
            new_track: 0.6,
            strong_per_tenfold: 0.0,
            new_track_per_tenfold: 0.0,
        },
        geometry: Geometry::AxisAligned,
        motion: Motion::ConstantVelocity(KALMAN),
        stages: vec![stage(dets::STRONG, ALL, 0.2), stage(dets::WEAK, ALL, 0.2)],
        lifecycle: Lifecycle {
            confirm_hits: 1,
            max_unseen_s: 1.0,
            new_track_max_iou: 1.0,
            max_tracks: 1000,
            edge_margin: 0.0,
            edge_unseen_s: 1.0,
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
    }
}

pub fn engine(spec: &Spec) -> Engine {
    with_options(spec, Options::default())
}

/// An engine that also reports lost and tentative tracks.
pub fn verbose(spec: &Spec) -> Engine {
    with_options(
        spec,
        Options {
            include: states::TENTATIVE | states::LOST,
            ..Options::default()
        },
    )
}

pub fn with_options(spec: &Spec, options: Options) -> Engine {
    Engine::new(Plan::new(spec).expect("valid spec"), options).expect("valid options")
}

/// A detection row of class 0.
pub fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> [f32; 6] {
    [x1, y1, x2, y2, score, 0.0]
}

/// A 10 by 10 box with its top left corner at `(x, 0)`.
pub fn at(x: f32) -> [f32; 6] {
    det(x, 0.0, x + 10.0, 10.0, 0.9)
}

pub fn flat(rows: &[[f32; 6]]) -> Vec<f32> {
    rows.concat()
}

/// Ids reported for one frame.
pub fn ids(engine: &mut Engine, time: f64, rows: &[[f32; 6]]) -> Vec<i64> {
    engine
        .update(&flat(rows), time, None, None)
        .expect("accepted")
        .ids
        .clone()
}

/// Every field of every track and the stats, floats as bits.
pub fn snapshot(engine: &Engine) -> Vec<u64> {
    let t = engine.tracks();
    let s = engine.stats();
    let mut all = vec![
        s.frames,
        s.skipped_frames,
        s.invalid_boxes,
        s.ignored_boxes,
        s.tracks_started,
        s.tracks_evicted,
        s.tracks_refused,
        s.embedder_calls,
        s.embedded_boxes,
    ];
    for row in 0..t.len() {
        all.extend([
            t.id()[row] as u64,
            t.state()[row] as u64,
            u64::from(t.score()[row].to_bits()),
            t.class_id()[row] as u64,
            t.det_index()[row] as u64,
            u64::from(t.hits()[row]),
            t.start_time()[row].to_bits(),
            t.last_seen()[row].to_bits(),
            t.last_embedded()[row].to_bits(),
            u64::from(t.away()[row]),
        ]);
        for c in [t.cx(), t.cy(), t.w(), t.h()] {
            for v in [&c.pos, &c.vel, &c.p_pp, &c.p_pv, &c.p_vv] {
                all.push(u64::from(v[row].to_bits()));
            }
        }
    }
    all
}

/// A camera matrix that owns its values, to lend to the engine as a [`CameraInput`].
pub struct Matrix {
    shape: Vec<usize>,
    values: Vec<f64>,
}

impl Matrix {
    /// The `[2, 3]` matrix `[[a, b, tx], [c, d, ty]]` with these values.
    pub fn new(values: [f64; 6]) -> Self {
        Self {
            shape: vec![2, 3],
            values: values.to_vec(),
        }
    }

    /// Any shape, with these values.
    pub fn shaped(shape: &[usize], values: &[f64]) -> Self {
        Self {
            shape: shape.to_vec(),
            values: values.to_vec(),
        }
    }

    pub fn input(&self) -> CameraInput<'_> {
        CameraInput {
            shape: &self.shape,
            values: &self.values,
        }
    }
}

/// A pan of 20 pixels left and 5 down, as `[a, b, tx, c, d, ty]`.
pub const PAN: [f64; 6] = [1.0, 0.0, -20.0, 0.0, 1.0, 5.0];

/// `SplitMix64`.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        let unit = (self.next() >> 40) as f32 / (1_u64 << 24) as f32;
        low + unit * (high - low)
    }
}

/// Frames of moving objects in `classes` classes, with weak and ignored
/// detections, misses and false positives.
pub fn scene(seed: u64, frames: usize, objects: usize, classes: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng(seed);
    let side = 60.0 * (objects as f32).sqrt();
    let start: Vec<[f32; 6]> = (0..objects)
        .map(|k| {
            [
                rng.uniform(0.0, side),
                rng.uniform(0.0, side),
                rng.uniform(20.0, 60.0),
                rng.uniform(20.0, 60.0),
                rng.uniform(-30.0, 30.0),
                (k as u64 % classes) as f32,
            ]
        })
        .collect();
    (0..frames)
        .map(|f| {
            let mut rows = Vec::new();
            for &[x, y, w, h, vx, class] in &start {
                if rng.uniform(0.0, 1.0) < 0.15 {
                    continue;
                }
                let x = x + vx * f as f32 / 30.0 + rng.uniform(-1.0, 1.0);
                let score = rng.uniform(0.05, 1.0);
                rows.extend([x, y, x + w, y + h, score, class]);
            }
            for _ in 0..rng.next() % 4 {
                let (x, y) = (rng.uniform(0.0, side), rng.uniform(0.0, side));
                let class = (rng.next() % classes) as f32;
                rows.extend([x, y, x + 30.0, y + 40.0, rng.uniform(0.05, 1.0), class]);
            }
            rows
        })
        .collect()
}
