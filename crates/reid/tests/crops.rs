//! Crops against themselves: identity, a constant, a black crop and the rejected inputs.

use tracky_reid::{Error, Image, crops_into};

fn ramp(height: usize, width: usize) -> Vec<u8> {
    (0..height * width * 3)
        .map(|k| ((k / 3) % width * 255 / (width - 1)) as u8)
        .collect()
}

#[test]
fn whole_image_at_its_own_size_is_a_copy() {
    let data = ramp(6, 5);
    let image = Image {
        data: &data,
        height: 6,
        width: 5,
    };
    let mut out = vec![0; data.len()];
    crops_into(image, &[0.0, 0.0, 5.0, 6.0], 6, 5, &mut out).unwrap();
    assert_eq!(out, data);
}

#[test]
fn constant_image_stays_constant_when_shrunk_and_enlarged() {
    let data = vec![77_u8; 40 * 30 * 3];
    let image = Image {
        data: &data,
        height: 40,
        width: 30,
    };
    let mut out = vec![0; 2 * 7 * 9 * 3];
    crops_into(
        image,
        &[1.5, 2.25, 29.0, 39.0, -4.0, -4.0, 3.0, 3.0],
        7,
        9,
        &mut out,
    )
    .unwrap();
    assert!(out.iter().all(|&v| v == 77));
}

#[test]
fn box_outside_the_image_gives_black() {
    let data = vec![200_u8; 10 * 10 * 3];
    let image = Image {
        data: &data,
        height: 10,
        width: 10,
    };
    let mut out = vec![1; 2 * 4 * 4 * 3];
    // The first box is past the right edge, the second has no height.
    crops_into(
        image,
        &[12.0, 0.0, 20.0, 5.0, 2.0, 3.0, 8.0, 3.0],
        4,
        4,
        &mut out,
    )
    .unwrap();
    assert!(out.iter().all(|&v| v == 0));
}

#[test]
fn bad_inputs_are_rejected_and_not_written() {
    let data = vec![9_u8; 4 * 4 * 3];
    let image = Image {
        data: &data,
        height: 4,
        width: 4,
    };
    let mut out = vec![5; 4 * 4 * 3];
    assert_eq!(
        crops_into(image, &[3.0, 0.0, 1.0, 2.0], 4, 4, &mut out),
        Err(Error::Boxes)
    );
    assert_eq!(
        crops_into(image, &[f64::NAN, 0.0, 1.0, 2.0], 4, 4, &mut out),
        Err(Error::Boxes)
    );
    assert_eq!(
        crops_into(image, &[0.0, 0.0, 1.0], 4, 4, &mut out),
        Err(Error::Boxes)
    );
    assert_eq!(
        crops_into(image, &[0.0, 0.0, 1.0, 1.0], 0, 4, &mut out),
        Err(Error::Size)
    );
    assert_eq!(
        crops_into(image, &[0.0, 0.0, 1.0, 1.0], 4, 4, &mut [0; 3]),
        Err(Error::Output)
    );
    let short = Image {
        data: &data[..10],
        height: 4,
        width: 4,
    };
    assert_eq!(crops_into(short, &[], 4, 4, &mut out), Err(Error::Image));
    assert!(out.iter().all(|&v| v == 5));
}

#[test]
fn sizes_that_overflow_are_memory_errors_and_allocate_nothing() {
    let data = vec![0_u8; 2 * 2 * 3];
    let image = Image {
        data: &data,
        height: 2,
        width: 2,
    };
    let mut out = Vec::new();
    assert_eq!(
        crops_into(image, &[0.0, 0.0, 1.0, 1.0], usize::MAX, 2, &mut out),
        Err(Error::Memory)
    );
    // Too large for the output slice that was given, which is checked before any buffer.
    assert_eq!(
        crops_into(image, &[0.0, 0.0, 1.0, 1.0], 1 << 40, 1, &mut out),
        Err(Error::Output)
    );
    // The image size overflows before it can be compared with the data length.
    let huge = Image {
        data: &[],
        height: usize::MAX,
        width: 2,
    };
    assert_eq!(crops_into(huge, &[], 1, 1, &mut out), Err(Error::Image));
    // The gathered scratch buffer is `BLOCK * width`, checked before it is sized.
    let tiny = Image {
        data: &[0, 0, 0],
        height: 1,
        width: 1,
    };
    assert_eq!(
        crops_into(tiny, &[], 1, usize::MAX / 4, &mut out),
        Err(Error::Memory)
    );
}
