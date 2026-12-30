//! Hybrid-SORT's building blocks: `HeightOverlap` and `Confidence`, with hand-checked
//! numbers.

mod common;

use common::*;
use tracky_engine::{AppearanceFloor, Confidence, Error, Memory, Motion, Plan, Spec, Term, dets};

fn single(min_similarity: f32) -> Spec {
    Spec {
        motion: Motion::Stationary,
        stages: vec![stage(dets::STRONG, ALL, min_similarity)],
        ..spec()
    }
}

#[test]
fn height_overlap_lowers_a_pair_below_the_minimum() {
    // Both boxes are 10 high and shifted by 5: IoU is 1/3 and HeightOverlap is 1/3,
    // so their product is 1/9. With the minimum at 0.2 only the plain IoU stage
    // matches the track.
    for (terms, expected) in [
        (vec![Term::Iou { buffer: 0.0 }], 1),
        (vec![Term::Iou { buffer: 0.0 }, Term::HeightOverlap], 2),
    ] {
        let mut s = single(0.2);
        s.stages[0].similarity = terms;
        let mut e = engine(&s);
        assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
        let shifted = det(0.0, 5.0, 10.0, 15.0, 0.9);
        assert_eq!(ids(&mut e, 0.1, &[shifted]), [expected]);
    }
}

#[test]
fn height_overlap_uses_the_last_seen_box_of_a_recovery_stage() {
    // The track moves down by 1 px per 0.1 s. After 0.9 s of missed frames the
    // predicted box is y = 10..20 while the last-seen box is y = 1..11. A detection
    // at y = 1..11 has IoU 1 with the last-seen box, but vertical overlap only 1/19
    // with the predicted one. The factor must use the last-seen box, like the measure.
    let mut s = single(0.5);
    s.motion = Motion::AverageVelocity { steps: 1 };
    s.lifecycle.max_unseen_s = 2.0;
    s.stages[0].similarity = vec![Term::IouLastSeen { buffer: 0.0 }, Term::HeightOverlap];
    let mut e = engine(&s);
    assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
    assert_eq!(ids(&mut e, 0.1, &[det(0.0, 1.0, 10.0, 11.0, 0.9)]), [1]);
    // A single jump of 0.9 s moves the predicted box to y = 10..20.
    assert_eq!(ids(&mut e, 1.0, &[det(0.0, 1.0, 10.0, 11.0, 0.9)]), [1]);
    assert_eq!(e.tracks().id(), [1]);
}

#[test]
fn confidences_break_a_tie_by_score_match() {
    // Track 1 has score 0.9 and box x = 0..10; track 2 has score 0.7 and box
    // x = 2..12. Detection [1.5, 11.5] overlaps track 2 more (IoU 0.905 against
    // 0.739), so without Confidence track 2 wins. With weight 1, track 1 gains
    // 1 - |0.9 - 0.9| = 1 and track 2 gains 1 - |0.7 - 0.9| = 0.8:
    // 0.739 + 1 = 1.739 > 0.905 + 0.8 = 1.705, so track 1 wins.
    let first = [at(0.0), det(2.0, 0.0, 12.0, 10.0, 0.7)];
    let second = det(1.5, 0.0, 11.5, 10.0, 0.9);
    for (weight, expected) in [(None, 2), (Some(0.0), 2), (Some(1.0), 1)] {
        let mut s = single(0.2);
        s.stages[0].confidence = weight.map(|weight| Confidence { weight });
        let mut e = engine(&s);
        assert_eq!(ids(&mut e, 0.0, &first), [1, 2]);
        assert_eq!(ids(&mut e, 0.1, &[second]), [expected], "{weight:?}");
    }
}

#[test]
fn confidence_never_allows_a_pair_below_the_minimum() {
    // Track [0, 0, 10, 10], detection [5, 0, 15, 10]: IoU is 1/3, below the minimum
    // 0.5. Even with weight 1 the pair is pruned before Confidence adds its 1.0.
    let mut s = single(0.5);
    s.stages[0].confidence = Some(Confidence { weight: 1.0 });
    let mut e = engine(&s);
    assert_eq!(ids(&mut e, 0.0, &[at(0.0)]), [1]);
    let shifted = det(5.0, 0.0, 15.0, 10.0, 0.9);
    assert_eq!(ids(&mut e, 0.1, &[shifted]), [2]);
    assert_eq!(e.tracks().len(), 2);
}

#[test]
fn invalid_height_overlap_and_confidence_are_rejected() {
    let mut s = single(0.2);
    s.stages[0].similarity = vec![Term::Appearance, Term::HeightOverlap];
    s.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s: 1.0,
    });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::HeightOverlapAppearance { stage: 0 })
    );

    let mut s = single(0.2);
    s.stages[0].similarity = vec![
        Term::Iou { buffer: 0.0 },
        Term::HeightOverlap,
        Term::HeightOverlap,
    ];
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::HeightOverlapDuplicate { stage: 0 })
    );

    let mut s = single(0.2);
    s.stages[0].confidence = Some(Confidence { weight: 1.1 });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::ConfidenceWeight {
            stage: 0,
            value: 1.1
        })
    );

    // Confidence is allowed with an Appearance stage; only floor and bonus are not.
    let mut s = single(0.2);
    s.stages[0].similarity = vec![Term::Appearance];
    s.stages[0].confidence = Some(Confidence { weight: 0.2 });
    s.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s: 1.0,
    });
    assert!(Plan::new(&s).is_ok());
    s.stages[0].floor = Some(AppearanceFloor {
        max_distance: 0.25,
        min_iou: 0.5,
    });
    assert_eq!(
        Plan::new(&s).err(),
        Some(Error::AppearancePreference { stage: 0 })
    );
}
