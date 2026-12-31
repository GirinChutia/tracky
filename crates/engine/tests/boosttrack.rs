//! The building blocks of `BoostTrack++`: `Shape` and `Mahalanobis`, with hand-checked numbers.

mod common;

use common::*;
use tracky_engine::{
    ConstantVelocity, Error, Mahalanobis, Memory, Motion, Plan, Shape, Spec, Term, dets,
};

fn single(min_similarity: f32) -> Spec {
    Spec {
        motion: Motion::Stationary,
        stages: vec![stage(dets::STRONG, ALL, min_similarity)],
        ..spec()
    }
}

/// The detection that track 1 matched in one frame.
fn matched(e: &mut tracky_engine::Engine, time: f64, rows: &[[f32; 6]]) -> i32 {
    let out = e.update(&flat(rows), time, None, None).expect("accepted");
    let at = out
        .ids
        .iter()
        .position(|&id| id == 1)
        .expect("track 1 is shown");
    out.det_index[at]
}

#[test]
fn shape_prefers_equal_aspects_over_a_higher_iou() {
    // Track [0, 0, 10, 10]. Detection A [2, 0, 12, 10] has IoU 0.667 and shape 1.
    // Detection B [0, -1.5, 10, 11.5] has IoU 0.769 and shape exp(-3/13) = 0.794.
    // Without Shape, B wins on IoU. With weight 1, A gets 1.667 and B 1.563, so A wins.
    for (shape, expected) in [(None, 1), (Some(0.0), 1), (Some(1.0), 0)] {
        let mut s = single(0.2);
        s.stages[0].shape = shape.map(|weight| Shape { weight });
        let mut e = engine(&s);
        assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
        let a = det(2.0, 0.0, 12.0, 10.0, 0.9);
        let b = det(0.0, -1.5, 10.0, 11.5, 0.9);
        assert_eq!(matched(&mut e, 0.1, &[a, b]), expected, "{shape:?}");
    }
}

#[test]
fn shape_never_allows_a_pair_below_the_minimum() {
    // IoU 1/3 is below minimum 0.5. Shape cannot be added before pruning.
    let mut s = single(0.5);
    s.stages[0].shape = Some(Shape { weight: 10.0 });
    let mut e = engine(&s);
    assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
    let shifted = det(5.0, 0.0, 15.0, 10.0, 0.9);
    assert_eq!(ids(&mut e, 0.1, &[shifted]), [2]);
}

#[test]
fn mahalanobis_uses_the_filters_uncertainty_per_box_size() {
    // A Kalman filter without process noise. Track 1 is 10x10 at [0, 0], track 2 is
    // 12x12 at [0, 0]. Both its position variance and measurement noise scale with
    // size squared, so track 2 has more than twice the innovation variance of track 1.
    let motion = Motion::ConstantVelocity(ConstantVelocity {
        position_noise: 0.0,
        velocity_noise: 0.0,
        detection_noise: 0.05,
        start_position_noise: 0.05,
        start_velocity_noise: 0.0,
        replay_gaps: false,
        noise_by_score: false,
        noise_score_scale: 2.5,
        noise_score_floor: 0.25,
        freeze_lost_size: false,
    });
    let first = [
        det(0.0, 0.0, 10.0, 10.0, 0.9),
        det(0.0, 0.0, 12.0, 12.0, 0.9),
    ];
    // Detection [0, 0, 11.8, 10]: IoU 0.847 with track 1 and 0.819 with track 2, so
    // without Mahalanobis track 1 matches. Its squared Mahalanobis distance is
    // 8.1 / 0.5 = 16.2, while track 2's is 5.05 / 0.72 = 7.01. With weight 10, track
    // 2 gains 10 * exp(-7.01 / 9.4877) = 4.78 against track 1's 4.26, and wins.
    let second = [det(0.0, 0.0, 11.8, 10.0, 0.9)];
    for (mahalanobis, expected) in [(None, 1), (Some(0.0), 1), (Some(10.0), 2)] {
        let mut s = single(0.2);
        s.motion = motion;
        s.stages[0].mahalanobis = mahalanobis.map(|weight| Mahalanobis { weight });
        let mut e = engine(&s);
        assert_eq!(ids(&mut e, 0.0, &first), [1, 2]);
        let got = ids(&mut e, 0.1, &second);
        assert_eq!(got, [expected], "{mahalanobis:?}");
    }
}

#[test]
fn mahalanobis_never_allows_a_pair_below_the_minimum() {
    let motion = Motion::ConstantVelocity(ConstantVelocity {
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
    });
    let mut s = single(0.5);
    s.motion = motion;
    s.stages[0].mahalanobis = Some(Mahalanobis { weight: 10.0 });
    let mut e = engine(&s);
    assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
    let shifted = det(5.0, 0.0, 15.0, 10.0, 0.9);
    assert_eq!(ids(&mut e, 0.1, &[shifted]), [2]);
}

#[test]
fn invalid_shape_and_mahalanobis_are_rejected() {
    let mut s = single(0.2);
    s.stages[0].shape = Some(Shape { weight: 10.5 });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::ShapeWeight {
            stage: 0,
            value: 10.5
        })
    );
    let mut s = single(0.2);
    s.stages[0].shape = Some(Shape { weight: -0.1 });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::ShapeWeight {
            stage: 0,
            value: -0.1
        })
    );

    let mut s = single(0.2);
    s.stages[0].mahalanobis = Some(Mahalanobis { weight: 10.5 });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::MahalanobisWeight {
            stage: 0,
            value: 10.5
        })
    );
    let mut s = single(0.2);
    s.stages[0].mahalanobis = Some(Mahalanobis { weight: -0.1 });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::MahalanobisWeight {
            stage: 0,
            value: -0.1
        })
    );

    // Mahalanobis needs the Kalman filter's position variance.
    let mut s = single(0.2);
    s.stages[0].mahalanobis = Some(Mahalanobis { weight: 0.25 });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::MahalanobisMotion { stage: 0 })
    );
    let mut s = single(0.2);
    s.motion = Motion::AverageVelocity { steps: 1 };
    s.stages[0].mahalanobis = Some(Mahalanobis { weight: 0.25 });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::MahalanobisMotion { stage: 0 })
    );

    // Shape and Mahalanobis are allowed with an Appearance stage, as Direction and
    // Confidence are; only floor and bonus are not.
    let mut s = single(0.2);
    s.motion = Motion::ConstantVelocity(ConstantVelocity {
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
    });
    s.stages[0].similarity = vec![Term::Appearance];
    s.stages[0].shape = Some(Shape { weight: 0.25 });
    s.stages[0].mahalanobis = Some(Mahalanobis { weight: 0.25 });
    s.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s: 1.0,
    });
    assert!(Plan::new(&s).is_ok());
}
