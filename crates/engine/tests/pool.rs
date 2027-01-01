//! The stream pool: per-stream FIFO order, cross-stream independence and clean shutdown.

mod common;

use common::*;
use tracky_engine::{
    AppearanceFloor, CameraInput, EmbeddingInput, Error, Memory, Output, Spec, StreamPool, Ticket,
};

/// One frame of a stream, with everything needed to compare sequential and pooled runs.
struct Frame {
    rows: Vec<f32>,
    time: f64,
    camera: Option<[f64; 6]>,
    embeddings: Option<Vec<f32>>,
    embedding_width: usize,
}

/// Every output array, as bits, so comparisons are exact.
fn output_bits(out: &Output) -> Vec<u64> {
    let mut all = Vec::new();
    for &id in &out.ids {
        all.push(id as u64);
    }
    for row in &out.boxes {
        for &value in row {
            all.push(u64::from(value.to_bits()));
        }
    }
    for &value in &out.scores {
        all.push(u64::from(value.to_bits()));
    }
    for &value in &out.class_ids {
        all.push(value as u64);
    }
    for &value in &out.det_index {
        all.push(value as u64);
    }
    for &value in &out.states {
        all.push(u64::from(value));
    }
    for &value in &out.age_s {
        all.push(u64::from(value.to_bits()));
    }
    for &value in &out.unseen_s {
        all.push(u64::from(value.to_bits()));
    }
    all
}

/// A spec with appearance memory, so embeddings are exercised too.
fn appearance_spec() -> Spec {
    let mut s = spec();
    s.stages[0].floor = Some(AppearanceFloor {
        max_distance: 0.25,
        min_iou: 0.5,
    });
    s.memory = Some(Memory {
        keep: 0.9,
        by_score: false,
        refresh_s: 1.0,
    });
    s
}

/// Deterministic embeddings with `width` numbers per detection row.
fn embeddings(rows: usize, width: usize, frame: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(rows * width);
    for row in 0..rows {
        for column in 0..width {
            let phase = (row * 3 + column * 5 + frame) % 7;
            values.push(phase as f32 + 1.0);
        }
    }
    values
}

/// Build frames for one stream. `stream` selects camera motion and embeddings.
fn make_frames(
    seed: u64,
    count: usize,
    objects: usize,
    classes: u64,
    stream: usize,
    with_embeddings: bool,
) -> Vec<Frame> {
    let raw = scene(seed, count, objects, classes);
    raw.into_iter()
        .enumerate()
        .map(|(f, rows)| {
            let camera = match (stream % 4, f % 11) {
                (1, 5) => Some(PAN),
                (3, 7) => Some([1.1, 0.0, 2.0, 0.0, 0.9, -1.5]),
                _ => None,
            };
            let detection_rows = rows.len() / 6;
            let (vectors, width) = if with_embeddings {
                (Some(embeddings(detection_rows, 4, f)), 4)
            } else {
                (None, 0)
            };
            Frame {
                rows,
                time: f as f64 / 30.0,
                camera,
                embeddings: vectors,
                embedding_width: width,
            }
        })
        .collect()
}

/// Run frames sequentially on one engine, returning every output and the final snapshot.
fn sequential(spec: &Spec, frames: &[Frame]) -> (Vec<Vec<u64>>, Vec<u64>) {
    let mut engine = engine(spec);
    let mut outputs = Vec::with_capacity(frames.len());
    for frame in frames {
        let camera = frame.camera.as_ref().map(|values| CameraInput {
            shape: &[2, 3],
            values,
        });
        let embeddings = frame.embeddings.as_ref().map(|values| EmbeddingInput {
            dim: frame.embedding_width,
            values,
        });
        let out = engine
            .update(&frame.rows, frame.time, camera, embeddings)
            .expect("accepted");
        outputs.push(output_bits(out));
    }
    (outputs, snapshot(&engine))
}

fn submit(pool: &StreamPool, id: &str, frame: &Frame) -> Ticket {
    let camera = frame.camera.as_ref().map(|values| CameraInput {
        shape: &[2, 3],
        values,
    });
    pool.submit(
        id,
        frame.rows.clone(),
        frame.time,
        camera,
        frame.embeddings.clone(),
        frame.embedding_width,
    )
    .expect("known stream")
}

#[test]
fn worker_count_does_not_change_any_output() {
    // Four streams with different lengths, seeds, camera motion and (one) appearance.
    let streams: Vec<(&str, Spec, Vec<Frame>)> = vec![
        ("cam-0", spec(), make_frames(11, 55, 25, 2, 0, false)),
        ("cam-1", spec(), make_frames(22, 40, 18, 3, 1, false)),
        ("cam-2", spec(), make_frames(33, 70, 30, 1, 2, false)),
        (
            "cam-3",
            appearance_spec(),
            make_frames(44, 48, 22, 2, 3, true),
        ),
    ];
    let expected: Vec<(Vec<Vec<u64>>, Vec<u64>)> = streams
        .iter()
        .map(|(_, spec, frames)| sequential(spec, frames))
        .collect();

    for workers in [1, 4] {
        let pool = StreamPool::new(workers).expect("workers");
        for (id, spec, _) in &streams {
            pool.add_stream(*id, engine(spec)).expect("new stream");
        }
        // Interleave arrivals: each round submits one frame from each stream that has
        // one left, rotating the starting stream so the order varies.
        let mut next = vec![0_usize; streams.len()];
        let mut tickets: Vec<Vec<Ticket>> = streams.iter().map(|_| Vec::new()).collect();
        loop {
            let mut any = false;
            for offset in 0..streams.len() {
                let index = (offset + next[0]) % streams.len();
                let frames = &streams[index].2;
                if next[index] < frames.len() {
                    any = true;
                    tickets[index].push(submit(&pool, streams[index].0, &frames[next[index]]));
                    next[index] += 1;
                }
            }
            if !any {
                break;
            }
        }
        for (index, (id, _, _)) in streams.iter().enumerate() {
            for (f, ticket) in tickets[index].drain(..).enumerate() {
                let out = ticket.wait().expect("frame accepted");
                assert_eq!(
                    output_bits(&out),
                    expected[index].0[f],
                    "workers={workers}, stream={id}, frame={f}"
                );
            }
            let removed = pool.remove_stream(id).expect("removed");
            assert_eq!(
                snapshot(&removed),
                expected[index].1,
                "workers={workers}, stream={id} final state"
            );
        }
        assert_eq!(pool.stream_ids(), Vec::<String>::new());
    }
}

#[test]
fn a_burst_on_one_stream_keeps_exact_fifo_order() {
    let frames = make_frames(7, 120, 15, 2, 1, false);
    let (expected, final_state) = sequential(&spec(), &frames);
    let pool = StreamPool::new(4).expect("workers");
    pool.add_stream("cam", engine(&spec())).expect("stream");
    // Submit every frame without waiting, as fast as possible.
    let tickets: Vec<Ticket> = frames
        .iter()
        .map(|frame| submit(&pool, "cam", frame))
        .collect();
    for (f, ticket) in tickets.into_iter().enumerate() {
        let out = ticket.wait().expect("frame accepted");
        assert_eq!(output_bits(&out), expected[f], "frame {f}");
    }
    let engine = pool.remove_stream("cam").expect("stream");
    assert_eq!(snapshot(&engine), final_state);
}

#[test]
fn errors_do_not_poison_the_pool_or_other_streams() {
    let pool = StreamPool::new(2).expect("workers");
    pool.add_stream("a", engine(&spec())).expect("stream");
    pool.add_stream("b", engine(&spec())).expect("stream");
    assert!(pool.has_stream("a"));
    assert!(!pool.has_stream("missing"));
    assert_eq!(pool.stream_ids(), ["a", "b"]);

    assert!(matches!(StreamPool::new(0), Err(Error::Workers)));
    assert!(matches!(
        pool.add_stream("a", engine(&spec())),
        Err(Error::DuplicateStream { .. })
    ));
    assert!(matches!(
        pool.submit("missing", vec![], 0.0, None, None, 0),
        Err(Error::UnknownStream { .. })
    ));
    assert!(matches!(
        pool.remove_stream("missing"),
        Err(Error::UnknownStream { .. })
    ));

    let first = flat(&[at(0.0)]);
    let out = pool
        .submit("a", first, 0.0, None, None, 0)
        .expect("submit")
        .wait()
        .expect("first frame");
    assert_eq!(out.ids, [1]);

    // A badly shaped frame and a non-advancing time both fail on their ticket.
    let bad_shape = pool
        .submit("a", vec![0.0; 5], 0.1, None, None, 0)
        .expect("queued")
        .wait();
    assert!(matches!(bad_shape, Err(Error::Shape { .. })));
    let bad_time = pool
        .submit("a", flat(&[at(5.0)]), 0.0, None, None, 0)
        .expect("queued")
        .wait();
    assert!(matches!(bad_time, Err(Error::TimeNotAfter { .. })));

    // The rejected frames changed nothing: the next frame matches an engine that
    // never saw them.
    let mut reference = engine(&spec());
    reference
        .update(&flat(&[at(0.0)]), 0.0, None, None)
        .expect("reference");
    let expected = reference
        .update(&flat(&[at(1.0)]), 0.1, None, None)
        .expect("reference");
    let expected = output_bits(expected);
    let got = pool
        .submit("a", flat(&[at(1.0)]), 0.1, None, None, 0)
        .expect("queued")
        .wait()
        .expect("valid frame after errors");
    assert_eq!(output_bits(&got), expected);

    // Another stream is unaffected and still runs its own frames.
    let other = pool
        .submit("b", flat(&[at(100.0), at(200.0)]), 0.0, None, None, 0)
        .expect("queued")
        .wait()
        .expect("other stream");
    assert_eq!(other.ids, [1, 2]);

    // Removing an idle stream returns its engine, and the pool stays usable.
    let a = pool.remove_stream("a").expect("remove a");
    assert_eq!(snapshot(&a), snapshot(&reference));
    assert!(!pool.has_stream("a"));
    pool.add_stream("a", engine(&spec())).expect("re-add");
    assert_eq!(pool.stream_ids(), ["a", "b"]);
}

#[test]
fn malformed_camera_values_are_errors_and_the_stream_keeps_serving() {
    let pool = StreamPool::new(1).expect("workers");
    pool.add_stream("cam", engine(&spec())).expect("stream");
    let camera = CameraInput {
        shape: &[2, 3],
        values: &[],
    };
    let bad = pool
        .submit("cam", vec![], 0.0, Some(camera), None, 0)
        .expect("queued");
    let error = bad.wait().expect_err("malformed camera must fail");
    assert!(error.to_string().contains("camera"), "{error}");
    let good = pool
        .submit("cam", flat(&[at(0.0)]), 0.1, None, None, 0)
        .expect("queued");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let result = loop {
        if let Some(result) = good.try_wait() {
            break result;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "stream stalled after a bad camera"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    let out = result.expect("stream still works");
    assert_eq!(out.ids, [1]);
}

#[test]
fn remove_waits_for_frames_already_queued() {
    let frames = make_frames(91, 40, 20, 2, 0, false);
    let (expected, final_state) = sequential(&spec(), &frames);
    let pool = StreamPool::new(2).expect("workers");
    pool.add_stream("cam", engine(&spec())).expect("stream");
    let tickets: Vec<Ticket> = frames
        .iter()
        .map(|frame| submit(&pool, "cam", frame))
        .collect();
    // Removing while frames are queued waits for all of them, then returns the engine.
    let engine = pool.remove_stream("cam").expect("removed");
    assert_eq!(snapshot(&engine), final_state);
    for (f, ticket) in tickets.into_iter().enumerate() {
        let out = ticket.wait().expect("frame accepted");
        assert_eq!(output_bits(&out), expected[f]);
    }
}

#[test]
fn drop_shuts_down_cleanly_and_fails_unfinished_tickets() {
    let pool = StreamPool::new(1).expect("workers");
    pool.add_stream("cam", engine(&spec())).expect("stream");
    // A large first frame occupies the only worker while a small frame waits behind it.
    let mut big = Vec::with_capacity(6 * 5000);
    for k in 0..5000 {
        let x = (k % 100) as f32 * 3.0;
        big.extend(det(x, 0.0, x + 2.0, 2.0, 0.9));
    }
    let first = pool.submit("cam", big, 0.0, None, None, 0).expect("first");
    let second = pool
        .submit("cam", flat(&[at(0.0)]), 1.0, None, None, 0)
        .expect("second");
    drop(pool);
    // Dropping wakes and joins the worker. The in-flight frame either finished or was
    // cancelled; the queued second frame can never finish and reports PoolClosed.
    assert!(matches!(second.wait(), Err(Error::PoolClosed)));
    let first_result = first.wait();
    assert!(first_result.is_ok() || matches!(first_result, Err(Error::PoolClosed)));
}

#[test]
fn idle_pool_drops_without_hanging() {
    let pool = StreamPool::new(3).expect("workers");
    pool.add_stream("a", engine(&spec())).expect("stream");
    pool.add_stream("b", engine(&spec())).expect("stream");
    drop(pool);
}
