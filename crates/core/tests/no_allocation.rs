//! After warm-up, an association step must not touch the heap.

// A counting global allocator cannot be written without `unsafe`.
#![allow(unsafe_code)]

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use common::{Tracker, scene};
use tracky_core::overlap::Gating;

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

#[test]
fn association_step_does_not_allocate_after_warm_up() {
    let before = allocations();
    drop(black_box(Vec::<u8>::with_capacity(1)));
    assert!(allocations() > before, "the counter does not count");

    let frames = scene(1, 300);
    for gating in [Gating::Auto, Gating::AllPairs, Gating::Sorted] {
        let mut tracker = Tracker::new(gating);
        // Warm-up is one full run, so every buffer has met its largest frame.
        for frame in &frames {
            tracker.step(frame);
        }
        tracker.tracks.clear();

        for (f, frame) in frames.iter().enumerate() {
            let before = allocations();
            tracker.step(frame);
            tracker.tracks.write_boxes(&mut tracker.boxes);
            assert_eq!(allocations() - before, 0, "{gating:?}, frame {f}");
        }
    }
}
