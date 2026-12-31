//! The named presets compile and track.

use tracky_engine::{Engine, Options, Plan, Spec, presets};

/// The IDs returned on each of `frames` frames of one box moving right.
fn track_moving_box(spec: &Spec, frames: u16) -> Vec<Vec<i64>> {
    let plan = Plan::new(spec).expect("the preset compiles");
    let mut engine = Engine::new(plan, Options::default()).expect("the options are valid");
    (0..frames)
        .map(|frame| {
            let x = 100.0 + 5.0 * f32::from(frame);
            let detections = [x, 50.0, x + 40.0, 130.0, 0.9, 0.0];
            let time = f64::from(frame) / 30.0;
            let tracks = engine
                .update(&detections, time, None, None)
                .expect("the frame is valid");
            tracks.ids.clone()
        })
        .collect()
}

#[test]
fn tracky_confirms_a_moving_box_on_its_second_match() {
    let ids = track_moving_box(&presets::tracky(), 5);
    assert_eq!(ids, [vec![], vec![1], vec![1], vec![1], vec![1]]);
}

#[test]
fn tracky_compiles_with_an_image_size() {
    let spec = Spec {
        image_size: Some((1920.0, 1080.0)),
        ..presets::tracky()
    };
    assert_eq!(track_moving_box(&spec, 3), [vec![], vec![1], vec![1]]);
}
