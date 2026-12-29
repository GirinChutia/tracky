//! Times one association step on random scenes.
//!
//! `cargo run --release -p tracky-core --example step`

use std::hint::black_box;
use std::time::Instant;

use tracky_core::assignment::Assigner;
use tracky_core::boxes::Boxes;
use tracky_core::candidates::Candidates;
use tracky_core::filter::Noise;
use tracky_core::overlap::{Gating, OverlapScratch, iou_candidates};
use tracky_core::tracks::Tracks;

const SIZES: [usize; 4] = [30, 100, 200, 500];
const REPEATS: usize = 300;
/// Repetitions run first and not counted.
const WARM_UP: usize = 20;
const PARTS: [&str; 5] = ["predict+boxes", "overlap", "match", "correct", "total"];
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

    /// In `(0, 1]`.
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) + 1) as f32 / (1_u64 << 24) as f32
    }

    fn uniform(&mut self, low: f32, high: f32) -> f32 {
        low + self.unit() * (high - low)
    }

    /// Standard normal, by the Box-Muller transform.
    fn normal(&mut self) -> f32 {
        let radius = (-2.0 * self.unit().ln()).sqrt();
        radius * (std::f32::consts::TAU * self.unit()).cos()
    }
}

/// New tracks, and detections that are their shuffled, jittered boxes.
fn fill_scene(rng: &mut Rng, n: usize, tracks: &mut Tracks, dets: &mut Boxes) {
    tracks.clear();
    let mut found = Vec::with_capacity(n);
    for _ in 0..n {
        let (cx, cy) = (rng.uniform(0.0, 1920.0), rng.uniform(0.0, 1080.0));
        let (w, h) = (rng.uniform(30.0, 90.0), rng.uniform(60.0, 180.0));
        let around = |cx: f32, cy: f32| [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0];
        tracks
            .add(around(cx, cy), 0.9, 0, -1, 0.0, NOISE)
            .expect("capacity is n");
        found.push(around(cx + 3.0 * rng.normal(), cy + 3.0 * rng.normal()));
    }
    for i in (1..n).rev() {
        found.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    dets.clear();
    for b in found {
        dets.push(b);
    }
}

fn main() {
    let mut rng = Rng(1);
    println!("one association step, microseconds, {REPEATS} scenes per size");
    println!(
        "{:>5}  {:<13} {:>9} {:>9}",
        "boxes", "part", "median", "p99"
    );
    for n in SIZES {
        let mut tracks = Tracks::new(n);
        let mut dets = Boxes::default();
        let mut boxes = Boxes::default();
        let mut scratch = OverlapScratch::default();
        let mut candidates = Candidates::default();
        let mut assigner = Assigner::default();
        let mut pairs = Vec::new();
        let (mut rows, mut cols, mut r_scale) = (Vec::new(), Vec::new(), Vec::new());
        let mut times: [Vec<f64>; 5] = Default::default();

        for repeat in 0..WARM_UP + REPEATS {
            fill_scene(&mut rng, n, &mut tracks, &mut dets);
            let start = Instant::now();
            tracks.predict(1.0 / 30.0, NOISE);
            tracks.write_boxes(&mut boxes);
            let predicted = Instant::now();
            iou_candidates(
                boxes.as_ref(),
                dets.as_ref(),
                0.2,
                0.0,
                Gating::Auto,
                &mut scratch,
                &mut candidates,
            );
            let overlapped = Instant::now();
            assigner.solve(&candidates, &mut pairs);
            let matched = Instant::now();
            rows.clear();
            cols.clear();
            r_scale.clear();
            for &(row, col) in &pairs {
                rows.push(row);
                cols.push(col);
                r_scale.push(1.0);
            }
            tracks.correct(&rows, dets.as_ref(), &cols, &r_scale, NOISE);
            for &(row, col) in &pairs {
                tracks.set_match(row as usize, 0.9, 0, col as i32, 1.0 / 30.0);
            }
            let corrected = Instant::now();
            black_box(&tracks);

            if repeat >= WARM_UP {
                let marks = [start, predicted, overlapped, matched, corrected];
                for (part, mark) in marks.windows(2).enumerate() {
                    times[part].push((mark[1] - mark[0]).as_secs_f64() * 1e6);
                }
                times[4].push((corrected - start).as_secs_f64() * 1e6);
            }
        }
        for (part, mut values) in PARTS.into_iter().zip(times) {
            values.sort_by(f64::total_cmp);
            let median = values[values.len() / 2];
            let p99 = values[values.len() * 99 / 100];
            println!("{n:>5}  {part:<13} {median:>9.2} {p99:>9.2}");
        }
    }
}
