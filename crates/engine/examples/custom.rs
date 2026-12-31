//! A tracker from a hand-written `Spec`: a one-stage `IoU` matcher with a constant-velocity
//! Kalman filter.

use tracky_engine::{
    ConstantVelocity, Engine, Geometry, Lifecycle, Motion, Options, Plan, ScoreLevels, Spec, Stage,
    Term, dets, states,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let all = states::TENTATIVE | states::CONFIRMED | states::LOST;
    let spec = Spec {
        scores: ScoreLevels {
            strong: 0.6,
            weak: 0.1,
            new_track: 0.6,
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
            noise_by_score: true,
            noise_score_scale: 2.5,
            noise_score_floor: 0.25,
            freeze_lost_size: true,
        }),
        stages: vec![Stage {
            dets: dets::STRONG,
            tracks: all,
            similarity: vec![Term::Iou { buffer: 0.0 }],
            min_similarity: 0.2,
            min_similarity_per_tenfold: 0.0,
            prefer: Vec::new(),
            confidence: None,
            floor: None,
            bonus: None,
            shape: None,
            mahalanobis: None,
        }],
        lifecycle: Lifecycle {
            confirm_hits: 2,
            max_unseen_s: 1.0,
            new_track_max_iou: 0.5,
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
        image_size: Some((1920.0, 1080.0)),
        memory: None,
        per_class: Vec::new(),
        class_groups: Vec::new(),
    };

    let mut engine = Engine::new(Plan::new(&spec)?, Options::default())?;
    for frame in 0..3 {
        let x = 100.0 + 5.0 * frame as f32;
        // Rows of x1, y1, x2, y2, score, class
        let detections = [x, 50.0, x + 40.0, 130.0, 0.9, 0.0];
        let tracks = engine.update(&detections, f64::from(frame) / 30.0, None, None)?;
        println!("{frame} {:?} {:?}", tracks.ids, tracks.boxes);
    }
    Ok(())
}
