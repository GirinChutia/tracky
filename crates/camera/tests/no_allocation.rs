//! After warm-up, an update must not touch the heap.

// A counting global allocator cannot be written without `unsafe`.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use tracky_camera::{CameraMotion, Image};

thread_local! {
    /// Allocations made by this thread. Constant initialisers and no
    /// destructor, so reading it inside the allocator cannot allocate.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

fn count() {
    let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
}

// SAFETY: every call is passed on unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: same contract as this function.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: same contract as this function.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: same contract as this function.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as this function.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations() -> usize {
    ALLOCATIONS.with(Cell::get)
}

/// A colour frame with texture that moves by `shift` pixels to the left each time.
fn frame(height: usize, width: usize, shift: usize) -> Vec<u8> {
    let mut data = vec![0; height * width * 3];
    for y in 0..height {
        for x in 0..width {
            let (u, v) = (x + shift, y);
            let value = (u * 37 + v * 91) ^ (u * v * 5) ^ (u * u / 7);
            for c in 0..3 {
                data[(y * width + x) * 3 + c] = (value.wrapping_mul(c + 1) % 251) as u8;
            }
        }
    }
    data
}

#[test]
fn update_does_not_allocate_after_warm_up() {
    let before = allocations();
    drop(black_box(Vec::<u8>::with_capacity(1)));
    assert!(allocations() > before, "the counter does not count");

    let (height, width) = (240, 320);
    let frames: Vec<Vec<u8>> = (0..12).map(|k| frame(height, width, k)).collect();
    let boxes = [10.0, 10.0, 60.0, 60.0, 200.0, 120.0, 400.0, 300.0];
    let mut camera = CameraMotion::new(640).expect("valid size");
    // Warm-up: a few frames, so that every buffer has met its largest use.
    for data in &frames[..3] {
        let image = Image {
            data,
            height,
            width,
            channels: 3,
        };
        camera.update(image, &boxes).expect("valid image");
    }
    for (k, data) in frames[3..].iter().enumerate() {
        let image = Image {
            data,
            height,
            width,
            channels: 3,
        };
        let before = allocations();
        let estimate = camera.update(image, &boxes).expect("valid image");
        black_box(estimate);
        assert_eq!(allocations() - before, 0, "frame {}", k + 3);
    }
}
