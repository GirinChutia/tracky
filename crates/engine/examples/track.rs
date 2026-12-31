//! Minimal complete tracker: the `tracky` preset on two moving boxes.

use tracky_engine::{Engine, Options, Plan, presets};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tracker = Engine::new(Plan::new(&presets::tracky())?, Options::default())?;
    for frame in 0..5_u16 {
        let step = 5.0 * f32::from(frame);
        let (a, b) = (100.0 + step, 600.0 - step);
        // Rows of x1, y1, x2, y2, score, class
        let boxes = [
            [a, 50.0, a + 40.0, 130.0, 0.9, 0.0],
            [b, 200.0, b + 40.0, 280.0, 0.8, 0.0],
        ];
        let time = f64::from(frame) / 30.0;
        let tracks = tracker.update(boxes.as_flattened(), time, None, None)?;
        println!("{frame} {:?} {:?}", tracks.ids, tracks.boxes);
    }
    Ok(())
}
