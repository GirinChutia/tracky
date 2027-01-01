//! A pool of independent tracker streams sharing a fixed set of worker threads.
//!
//! Frames of different streams run concurrently as soon as a worker is free. Frames
//! of one stream run strictly in submission order, never two at once, so a stream's
//! output does not depend on the number of workers.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use crate::camera::CameraInput;
use crate::engine::{Engine, Output};
use crate::error::Error;
use crate::input::EmbeddingInput;

/// Owned copy of a camera matrix, so that queued frames outlive the caller's borrow.
struct OwnedCamera {
    shape: Vec<usize>,
    values: Vec<f64>,
}

/// One frame waiting to be tracked.
struct Frame {
    rows: Vec<f32>,
    time: f64,
    camera: Option<OwnedCamera>,
    embeddings: Option<Vec<f32>>,
    embedding_width: usize,
}

/// One frame waiting to be tracked, and the channel that returns its output.
struct Task {
    frame: Frame,
    completion: SyncSender<Result<Output, Error>>,
}

/// The state of one stream. `engine` is `None` only while a worker runs a frame,
/// or after a worker panicked on it.
struct Stream {
    engine: Option<Engine>,
    queue: VecDeque<Task>,
    in_flight: bool,
    failed: bool,
}

/// State shared by every worker and by the pool handle.
struct Shared {
    state: Mutex<PoolState>,
    wake: Condvar,
}

/// Everything behind the pool's mutex.
struct PoolState {
    streams: HashMap<String, Stream>,
    /// Streams that have a frame waiting and no frame running, in wake order.
    ready: VecDeque<String>,
    /// Set by `Drop`, after which workers exit and submissions are refused.
    shutdown: bool,
}

/// Shared state of a [`StreamPool`], cloned into each worker thread.
struct SharedState(Arc<Shared>);

impl SharedState {
    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(
        &self,
        state: std::sync::MutexGuard<'a, PoolState>,
    ) -> std::sync::MutexGuard<'a, PoolState> {
        self.0
            .wake
            .wait(state)
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// A pool of independent tracking streams on a fixed set of worker threads.
///
/// Each stream owns one [`Engine`]. Frames submitted for the same stream run in FIFO
/// order, one at a time; frames of different streams run concurrently on the pool's
/// workers. `remove_stream` waits until the stream is idle, then removes it and
/// returns its engine; submissions made while it waits are processed before removal.
pub struct StreamPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl StreamPool {
    /// Make a pool with `workers` worker threads.
    ///
    /// # Errors
    ///
    /// [`Error::Workers`] if `workers` is 0.
    pub fn new(workers: usize) -> Result<Self, Error> {
        if workers == 0 {
            return Err(Error::Workers);
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(PoolState {
                streams: HashMap::new(),
                ready: VecDeque::new(),
                shutdown: false,
            }),
            wake: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let worker_shared = Arc::clone(&shared);
            let spawned = thread::Builder::new()
                .name(format!("tracky-pool-{index}"))
                .spawn(move || run_worker(&SharedState(worker_shared)));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    {
                        let mut state = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
                        state.shutdown = true;
                        shared.wake.notify_all();
                    }
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(Error::Spawn {
                        message: error.to_string(),
                    });
                }
            }
        }
        Ok(Self {
            shared,
            workers: handles,
        })
    }

    /// Add a stream with its own engine. The id must not already be in the pool.
    ///
    /// # Errors
    ///
    /// [`Error::DuplicateStream`] if `id` is already present, or [`Error::PoolClosed`]
    /// if the pool is shut down.
    pub fn add_stream(&self, id: impl Into<String>, engine: Engine) -> Result<(), Error> {
        let id = id.into();
        let state = SharedState(Arc::clone(&self.shared));
        let mut state = state.lock();
        if state.shutdown {
            return Err(Error::PoolClosed);
        }
        if state.streams.contains_key(&id) {
            return Err(Error::DuplicateStream { id });
        }
        state.streams.insert(
            id,
            Stream {
                engine: Some(engine),
                queue: VecDeque::new(),
                in_flight: false,
                failed: false,
            },
        );
        Ok(())
    }

    /// Remove a stream and return its engine.
    ///
    /// Waits until every frame queued on the stream has finished and no worker is
    /// running one of its frames. Frames submitted for the stream while this waits are
    /// processed before the stream is removed.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownStream`] if `id` is not in the pool.
    pub fn remove_stream(&self, id: &str) -> Result<Engine, Error> {
        let shared = SharedState(Arc::clone(&self.shared));
        let mut state = shared.lock();
        loop {
            let idle = match state.streams.get(id) {
                Some(entry) => !entry.in_flight && entry.queue.is_empty(),
                None => {
                    return Err(Error::UnknownStream { id: id.to_owned() });
                }
            };
            if idle {
                break;
            }
            state = shared.wait(state);
        }
        let Some(mut entry) = state.streams.remove(id) else {
            return Err(Error::UnknownStream { id: id.to_owned() });
        };
        if entry.failed {
            return Err(Error::WorkerPanicked);
        }
        entry.engine.take().ok_or(Error::PoolClosed)
    }

    /// Whether a stream named `id` is in the pool.
    #[must_use]
    pub fn has_stream(&self, id: &str) -> bool {
        let shared = SharedState(Arc::clone(&self.shared));
        shared.lock().streams.contains_key(id)
    }

    /// The ids of the streams in the pool, sorted.
    #[must_use]
    pub fn stream_ids(&self) -> Vec<String> {
        let shared = SharedState(Arc::clone(&self.shared));
        let state = shared.lock();
        let mut ids: Vec<String> = state.streams.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Queue a frame for stream `id` and return immediately.
    ///
    /// `rows` are the flat `[N, 6]` axis-aligned detections or `[N, 7]` oriented
    /// detections of the stream's engine, `time` is in seconds, `camera` is the `[2, 3]`
    /// motion matrix copied into the pool, and `embeddings` is `[N, D]` with
    /// `embedding_width` equal to `D`.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownStream`] if `id` is not in the pool, or [`Error::PoolClosed`]
    /// if the pool is shut down. Errors from the frame itself are returned by
    /// [`Ticket::wait`].
    pub fn submit(
        &self,
        id: &str,
        rows: Vec<f32>,
        time: f64,
        camera: Option<CameraInput<'_>>,
        embeddings: Option<Vec<f32>>,
        embedding_width: usize,
    ) -> Result<Ticket, Error> {
        let (completion, receiver) = mpsc::sync_channel(1);
        let camera = camera.map(|camera| OwnedCamera {
            shape: camera.shape.to_vec(),
            values: camera.values.to_vec(),
        });
        let task = Task {
            frame: Frame {
                rows,
                time,
                camera,
                embeddings,
                embedding_width,
            },
            completion,
        };
        let shared = SharedState(Arc::clone(&self.shared));
        let mut state = shared.lock();
        if state.shutdown {
            return Err(Error::PoolClosed);
        }
        let Some(entry) = state.streams.get_mut(id) else {
            return Err(Error::UnknownStream { id: id.to_owned() });
        };
        if entry.failed {
            let _ = task.completion.send(Err(Error::WorkerPanicked));
            return Ok(Ticket { receiver });
        }
        let start = !entry.in_flight && entry.queue.is_empty();
        entry.queue.push_back(task);
        if start {
            state.ready.push_back(id.to_owned());
        }
        shared.0.wake.notify_all();
        Ok(Ticket { receiver })
    }
}

impl Drop for StreamPool {
    fn drop(&mut self) {
        let shared = SharedState(Arc::clone(&self.shared));
        {
            let mut state = shared.lock();
            state.shutdown = true;
            self.shared.wake.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        let mut state = shared.lock();
        for (_, entry) in state.streams.drain() {
            for task in entry.queue {
                let _ = task.completion.send(Err(Error::PoolClosed));
            }
        }
        self.shared.wake.notify_all();
    }
}

/// A frame submitted to a [`StreamPool`]. Wait on it for the frame's output.
pub struct Ticket {
    receiver: Receiver<Result<Output, Error>>,
}

impl Ticket {
    /// Block until the frame finishes and return its output.
    ///
    /// # Errors
    ///
    /// Any error the frame produced, or [`Error::PoolClosed`] if the pool was dropped
    /// before the frame finished.
    pub fn wait(self) -> Result<Output, Error> {
        match self.receiver.recv() {
            Ok(result) => result,
            Err(_) => Err(Error::PoolClosed),
        }
    }

    /// Return the frame's output if it has finished, or `None` while it is still
    /// running or queued.
    #[must_use]
    pub fn try_wait(&self) -> Option<Result<Output, Error>> {
        match self.receiver.try_recv() {
            Ok(result) => Some(result),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err(Error::PoolClosed)),
        }
    }
}

/// Worker loop: take one ready stream, run its next frame, put the engine back.
fn run_worker(shared: &SharedState) {
    run_worker_with(shared, run_frame);
}

/// Run one frame on an engine.
fn run_frame(engine: &mut Engine, frame: &Frame) -> Result<Output, Error> {
    let camera = frame.camera.as_ref().map(|camera| CameraInput {
        shape: &camera.shape,
        values: &camera.values,
    });
    let embeddings = frame.embeddings.as_ref().map(|values| EmbeddingInput {
        dim: frame.embedding_width,
        values,
    });
    engine
        .update(&frame.rows, frame.time, camera, embeddings)
        .cloned()
}

/// Worker loop with the frame runner supplied, so tests can exercise a panic.
fn run_worker_with(
    shared: &SharedState,
    mut run: impl FnMut(&mut Engine, &Frame) -> Result<Output, Error>,
) {
    loop {
        let (id, mut engine, task) = {
            let mut state = shared.lock();
            loop {
                if state.shutdown {
                    return;
                }
                let mut work = None;
                while let Some(id) = state.ready.pop_front() {
                    let Some(entry) = state.streams.get_mut(&id) else {
                        continue;
                    };
                    if entry.in_flight || entry.failed || entry.queue.is_empty() {
                        continue;
                    }
                    let Some(task) = entry.queue.pop_front() else {
                        continue;
                    };
                    let Some(engine) = entry.engine.take() else {
                        continue;
                    };
                    entry.in_flight = true;
                    work = Some((id, engine, task));
                    break;
                }
                if let Some((id, engine, task)) = work {
                    break (id, engine, task);
                }
                state = shared.wait(state);
            }
        };

        let Task { frame, completion } = task;
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&mut engine, &frame)));
        if let Ok(result) = outcome {
            let mut state = shared.lock();
            let mut requeue = false;
            if let Some(entry) = state.streams.get_mut(&id) {
                entry.engine = Some(engine);
                entry.in_flight = false;
                requeue = !entry.failed && !entry.queue.is_empty();
            }
            if requeue {
                state.ready.push_back(id);
            }
            shared.0.wake.notify_all();
            drop(state);
            let _ = completion.send(result);
        } else {
            let mut state = shared.lock();
            if let Some(entry) = state.streams.get_mut(&id) {
                entry.failed = true;
                entry.in_flight = false;
                entry.engine = None;
                for pending in entry.queue.drain(..) {
                    let _ = pending.completion.send(Err(Error::WorkerPanicked));
                }
            }
            shared.0.wake.notify_all();
            drop(state);
            let _ = completion.send(Err(Error::WorkerPanicked));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Options;
    use crate::plan::Plan;
    use crate::presets;

    fn test_engine() -> Engine {
        Engine::new(
            Plan::new(&presets::tracky()).expect("valid plan"),
            Options::default(),
        )
        .expect("valid engine")
    }

    #[test]
    fn a_panicking_worker_fails_its_stream_and_keeps_serving_others() {
        let shared = Arc::new(Shared {
            state: Mutex::new(PoolState {
                streams: HashMap::new(),
                ready: VecDeque::new(),
                shutdown: false,
            }),
            wake: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::spawn(move || {
            run_worker_with(&SharedState(worker_shared), |engine, frame| {
                assert!(frame.time != 0.0, "test panic");
                run_frame(engine, frame)
            });
        });
        let pool = StreamPool {
            shared: Arc::clone(&shared),
            workers: Vec::new(),
        };
        pool.add_stream("bad", test_engine()).expect("bad stream");
        pool.add_stream("good", test_engine()).expect("good stream");
        let bad = pool
            .submit("bad", vec![], 0.0, None, None, 0)
            .expect("submit");
        let pending = pool
            .submit("bad", vec![], 1.0, None, None, 0)
            .expect("submit");
        let good = pool
            .submit("good", vec![], 1.0, None, None, 0)
            .expect("submit");
        assert!(matches!(bad.wait(), Err(Error::WorkerPanicked)));
        assert!(matches!(pending.wait(), Err(Error::WorkerPanicked)));
        assert!(
            good.wait().is_ok(),
            "the worker keeps serving other streams"
        );
        let later = pool
            .submit("bad", vec![], 2.0, None, None, 0)
            .expect("submit");
        assert!(matches!(later.wait(), Err(Error::WorkerPanicked)));
        assert!(matches!(
            pool.remove_stream("bad"),
            Err(Error::WorkerPanicked)
        ));
        assert!(!pool.has_stream("bad"));
        drop(pool);
        worker.join().expect("worker exits cleanly");
    }
}
