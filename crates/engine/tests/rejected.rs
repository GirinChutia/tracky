//! A rejected frame changes nothing, and a skipped one only its counter.

mod common;

use common::*;
use tracky_engine::Options;

#[test]
fn rejected_frames_change_nothing() {
    let frames = scene(3, 60, 40, 2);
    let mut e = verbose(&spec());
    let mut twin = verbose(&spec());
    for (f, rows) in frames.iter().enumerate() {
        let time = f as f64 / 30.0;
        // Everything about these frames is different from the accepted one.
        let mut bad = frames[(f + 7) % frames.len()].clone();
        bad.extend([0.0, 0.0, -1.0, 1.0, 0.9, 0.0]);
        let before = snapshot(&e);
        assert!(e.update(&bad, time, None, None).is_err());
        assert!(e.update(&[0.0; 5], time, None, None).is_err());
        assert!(e.update(rows, f64::NAN, None, None).is_err());
        if f > 0 {
            assert!(e.update(rows, 0.0, None, None).is_err());
        }
        assert_eq!(snapshot(&e), before, "frame {f}");

        // The time of the last accepted frame was not touched either.
        let got = e.update(rows, time, None, None).unwrap();
        let expected = twin.update(rows, time, None, None).unwrap();
        assert_eq!(got.ids, expected.ids);
        assert_eq!(got.boxes, expected.boxes);
        assert_eq!(got.det_index, expected.det_index);
        assert_eq!(snapshot(&e), snapshot(&twin), "frame {f}");
    }
    assert!(e.stats().tracks_started > 40);
}

#[test]
fn a_frame_that_is_not_run_changes_nothing() {
    let options = Options {
        drop_invalid: true,
        ..Options::default()
    };
    let mut e = with_options(&spec(), options);
    ids(&mut e, 0.0, &[at(0.0)]);
    let before = snapshot(&e);
    let rows = flat(&[at(100.0), det(0.0, 0.0, 0.0, 0.0, 0.9)]);
    let frame = e.load(&rows, 1.0, None, None).unwrap().unwrap();
    assert_eq!(frame.detections(), 1);
    drop(frame);
    assert_eq!(snapshot(&e), before);
    assert_eq!(ids(&mut e, 0.5, &[at(0.0)]), [1]);
}

#[test]
fn a_skipped_frame_only_counts() {
    let options = Options {
        skip_bad_time: true,
        ..Options::default()
    };
    let mut e = with_options(&spec(), options);
    ids(&mut e, 1.0, &[at(0.0)]);
    let mut before = snapshot(&e);
    assert_eq!(
        e.update(&flat(&[at(50.0)]), 1.0, None, None).unwrap().ids,
        [0_i64; 0]
    );
    before[1] += 1;
    assert_eq!(snapshot(&e), before);
}
