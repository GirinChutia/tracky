//! Ready-made [`Spec`]s for Rust users.
//!
//! Only the default preset, `tracky`, is here. It equals what
//! `tracky.Tracker("tracky")` runs in Python with default options, and the Python
//! tests compare the two. The other named presets are in the Python package.
//!
//! A [`Spec`] is plain data, so any field can be changed before [`crate::Plan::new`]
//! checks it:
//!
//! ```
//! use tracky_engine::{Plan, Spec, presets};
//!
//! let spec = Spec {
//!     image_size: Some((1920.0, 1080.0)),
//!     ..presets::tracky()
//! };
//! let plan = Plan::new(&spec)?;
//! # Ok::<(), tracky_engine::Error>(())
//! ```

use crate::plan::{
    ConstantVelocity, Geometry, Lifecycle, Motion, ScoreLevels, Spec, Stage, Term, dets, states,
};

/// The `tracky` preset: four stages on `IoU` times height overlap with constant
/// velocity motion, then a border re-entry stage.
///
/// Matched detections are strong above 0.6 and weak above 0.1, a track starts
/// above 0.7, is confirmed on its second match and is kept 1.5 seconds unseen.
/// The design is in `docs/decisions/0010-tracky-preset-v2.md`.
///
/// `image_size` is `None`, which leaves border re-entry off. Set it to the frame
/// size to turn re-entry on; it also needs the camera motion in
/// [`crate::Engine::update`].
///
/// The stages are fixed data: changing [`Lifecycle::confirm_hits`] or
/// [`Lifecycle::max_unseen_s`] does not add or remove stages, as the options of the
/// Python preset do.
#[must_use]
pub fn tracky() -> Spec {
    let iou = Term::Iou { buffer: 0.0 };
    Spec {
        scores: ScoreLevels {
            strong: 0.6,
            weak: 0.1,
            new_track: 0.7,
            strong_per_tenfold: 0.0,
            new_track_per_tenfold: 0.0,
        },
        geometry: Geometry::AxisAligned,
        motion: Motion::ConstantVelocity(ConstantVelocity {
            position_noise: 0.25,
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
        stages: vec![
            stage(dets::STRONG, states::CONFIRMED | states::LOST, iou, 0.2),
            stage(dets::WEAK, states::CONFIRMED, iou, 0.5),
            stage(dets::STRONG, states::TENTATIVE, iou, 0.3),
            // Rescue on enlarged boxes.
            stage(
                dets::STRONG,
                states::TENTATIVE | states::CONFIRMED,
                Term::Iou { buffer: 0.5 },
                0.2,
            ),
            // Border re-entry, on the box where the track was last seen.
            stage(
                dets::STRONG,
                states::REENTRY,
                Term::IouLastSeen { buffer: 0.3 },
                0.05,
            ),
        ],
        lifecycle: Lifecycle {
            confirm_hits: 2,
            max_unseen_s: 1.5,
            new_track_max_iou: 0.5,
            max_tracks: 1000,
            edge_margin: 0.0,
            edge_unseen_s: 1.0,
            fade_s: 0.0,
            fade_to: 0.5,
            reentry_unseen_s: 8.0,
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

/// A stage on `spatial` times height overlap, without preferences.
fn stage(dets: u8, tracks: u8, spatial: Term, min_similarity: f32) -> Stage {
    Stage {
        dets,
        tracks,
        similarity: vec![spatial, Term::HeightOverlap],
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
