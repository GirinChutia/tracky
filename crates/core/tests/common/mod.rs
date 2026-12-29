//! A small tracker built from the core routines, and a synthetic scene to run
//! it on. Shared by the integration tests.

use tracky_core::assignment::Assigner;
use tracky_core::boxes::Boxes;
use tracky_core::candidates::Candidates;
use tracky_core::filter::Noise;
use tracky_core::overlap::{Gating, OverlapScratch, iou_candidates};
use tracky_core::tracks::{TrackState, Tracks};

/// Objects that never come near each other or the crowd, and live all run.
pub const SEPARATED: usize = 12;

const CROWD: usize = 30;
const CAPACITY: usize = 128;
const MIN_IOU: f32 = 0.2;
const CONFIRM_HITS: u32 = 3;
const MAX_UNSEEN: f64 = 1.0;
const NOISE: Noise = Noise {
    q_pos: 0.0025,
    q_vel: 0.05,
    r: 0.0025,
    var_pos: 0.01,
    var_vel: 1.0,
};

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

    fn chance(&mut self, p: f32) -> bool {
        self.uniform(0.0, 1.0) < p
    }
}

/// The detections of one frame.
pub struct Frame {
    pub dt: f32,
    pub time: f64,
    pub dets: Boxes,
    /// For each detection, the separated object it came from.
    #[allow(dead_code)] // Only one of the two test crates reads it.
    pub truth: Vec<Option<usize>>,
}

struct Object {
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    vx: f32,
    vy: f32,
    frames_left: u32,
    misses: u32,
}

fn crowd_object(rng: &mut Rng) -> Object {
    Object {
        cx: rng.uniform(100.0, 800.0),
        cy: rng.uniform(700.0, 950.0),
        w: rng.uniform(30.0, 90.0),
        h: rng.uniform(60.0, 180.0),
        vx: rng.uniform(-60.0, 60.0),
        vy: rng.uniform(-20.0, 20.0),
        frames_left: 5 + (rng.next() % 120) as u32,
        misses: 0,
    }
}

/// Two rows of separated objects above a crowd with births, deaths, misses and
/// false detections. Detection order is shuffled.
pub fn scene(seed: u64, frames: usize) -> Vec<Frame> {
    let mut rng = Rng(seed);
    let mut separated: Vec<Object> = (0..SEPARATED)
        .map(|k| Object {
            cx: 200.0 + 200.0 * (k % 6) as f32,
            cy: 100.0 + 200.0 * (k / 6) as f32,
            w: 40.0,
            h: 80.0,
            vx: if k < 6 { 25.0 } else { -12.0 },
            vy: 0.0,
            frames_left: u32::MAX,
            misses: 0,
        })
        .collect();
    let mut crowd: Vec<Object> = (0..CROWD).map(|_| crowd_object(&mut rng)).collect();

    let mut time = 0.0;
    (0..frames)
        .map(|f| {
            let dt = rng.uniform(0.02, 0.05);
            time += f64::from(dt);
            let mut found: Vec<([f32; 4], Option<usize>)> = Vec::new();
            let jitter = |rng: &mut Rng, o: &Object| {
                let cx = o.cx + rng.uniform(-1.5, 1.5);
                let cy = o.cy + rng.uniform(-1.5, 1.5);
                let w = o.w + rng.uniform(-1.0, 1.0);
                let h = o.h + rng.uniform(-1.0, 1.0);
                [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
            };
            for (k, o) in separated.iter_mut().enumerate() {
                o.cx += o.vx * dt;
                // No misses until the track is confirmed, and short gaps only.
                if f >= 5 && o.misses < 5 && rng.chance(0.15) {
                    o.misses += 1;
                } else {
                    o.misses = 0;
                    found.push((jitter(&mut rng, o), Some(k)));
                }
            }
            for o in &mut crowd {
                o.cx += o.vx * dt;
                o.cy += o.vy * dt;
                if o.frames_left == 0 {
                    *o = crowd_object(&mut rng);
                }
                o.frames_left -= 1;
                if !rng.chance(0.1) {
                    found.push((jitter(&mut rng, o), None));
                }
            }
            for _ in 0..rng.next() % 6 {
                let o = crowd_object(&mut rng);
                found.push((jitter(&mut rng, &o), None));
            }
            for i in (1..found.len()).rev() {
                found.swap(i, (rng.next() % (i as u64 + 1)) as usize);
            }
            let mut dets = Boxes::default();
            for &(b, _) in &found {
                dets.push(b);
            }
            Frame {
                dt,
                time,
                dets,
                truth: found.iter().map(|&(_, t)| t).collect(),
            }
        })
        .collect()
}

/// One tracker with all its buffers.
pub struct Tracker {
    pub tracks: Tracks,
    pub boxes: Boxes,
    gating: Gating,
    scratch: OverlapScratch,
    candidates: Candidates,
    assigner: Assigner,
    pairs: Vec<(u32, u32)>,
    rows: Vec<u32>,
    cols: Vec<u32>,
    r_scale: Vec<f32>,
    used: Vec<bool>,
}

impl Tracker {
    pub fn new(gating: Gating) -> Self {
        Self {
            tracks: Tracks::new(CAPACITY),
            boxes: Boxes::default(),
            gating,
            scratch: OverlapScratch::default(),
            candidates: Candidates::default(),
            assigner: Assigner::default(),
            pairs: Vec::new(),
            rows: Vec::new(),
            cols: Vec::new(),
            r_scale: Vec::new(),
            used: Vec::new(),
        }
    }

    /// One association step.
    pub fn step(&mut self, frame: &Frame) {
        let dets = frame.dets.as_ref();
        self.tracks.predict(frame.dt, NOISE);
        self.tracks.det_index_mut().fill(-1);
        self.tracks.write_boxes(&mut self.boxes);
        iou_candidates(
            self.boxes.as_ref(),
            dets,
            MIN_IOU,
            0.0,
            self.gating,
            &mut self.scratch,
            &mut self.candidates,
        );
        self.assigner.solve(&self.candidates, &mut self.pairs);

        self.rows.clear();
        self.cols.clear();
        self.r_scale.clear();
        self.used.clear();
        self.used.resize(dets.len(), false);
        for &(row, col) in &self.pairs {
            self.rows.push(row);
            self.cols.push(col);
            self.r_scale.push(1.0);
            self.used[col as usize] = true;
        }
        self.tracks
            .correct(&self.rows, dets, &self.cols, &self.r_scale, NOISE);
        for &(row, col) in &self.pairs {
            let row = row as usize;
            self.tracks.set_match(row, 0.9, 0, col as i32, frame.time);
            if self.tracks.hits()[row] >= CONFIRM_HITS {
                self.tracks.state_mut()[row] = TrackState::Confirmed;
            }
        }
        for row in 0..self.tracks.len() {
            if self.tracks.det_index()[row] < 0 && self.tracks.state()[row] == TrackState::Confirmed
            {
                self.tracks.state_mut()[row] = TrackState::Lost;
            }
        }
        self.tracks.retain(|t, row| {
            t.det_index()[row] >= 0
                || (t.state()[row] == TrackState::Lost
                    && frame.time - t.last_seen()[row] <= MAX_UNSEEN)
        });
        for (col, &used) in self.used.iter().enumerate() {
            if used {
                continue;
            }
            if self.tracks.len() == self.tracks.capacity() {
                let Some(oldest) = self.tracks.longest_unseen_lost() else {
                    break;
                };
                self.tracks.remove(oldest);
            }
            let b = [dets.x1[col], dets.y1[col], dets.x2[col], dets.y2[col]];
            self.tracks
                .add(b, 0.9, 0, col as i32, frame.time, NOISE)
                .expect("a row was just freed");
        }
    }
}
