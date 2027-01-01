//! The frame loop and the life cycle of tracks.

use tracky_core::appearance::{Rows, Vectors, normalize};
use tracky_core::boxes::{Boxes, OrientedBoxes};
use tracky_core::oriented::{aabb_bounds, normalize_angle, oriented_iou};
use tracky_core::state::{Reader, StateError, Writer};
use tracky_core::tracks::{Affine, TrackState, Tracks};

use crate::camera::{self, CameraInput};
use crate::custom::CustomFactor;
use crate::error::Error;
use crate::input::{Detections, EmbeddingInput, LARGEST_COORDINATE, MOST_WIDTH};
use crate::plan::{
    BELOW_ONE, CompiledMotion, CompiledStage, Geometry, Measure, Memory, Plan, Spec, dets, states,
};
use crate::stage::{Matcher, Sides};

/// Absorbs the rounding of frame times in `f64`, in seconds.
const TIME_MARGIN: f64 = 1e-6;

/// A confirmed or tentative track was matched in the previous frame, so it has missed
/// nothing, however long ago that was. It still expires if the time since then is over its
/// limit, over this many seconds, and over [`STALL_INTERVALS`] times its usual interval.
/// A camera that is slow by design, such as one frame every few seconds, stays below that.
const STALL_S: f64 = 1.0;

/// See [`STALL_S`].
const STALL_INTERVALS: f64 = 10.0;

/// A model that turns detection boxes into appearance embeddings, called only for the
/// detections a frame needs.
pub trait Embedder {
    /// Embed `boxes`, each `[x1, y1, x2, y2]`, into `out` as one row of `width` numbers
    /// per box, and return `width`.
    ///
    /// # Errors
    ///
    /// A message describing why the boxes could not be embedded. The engine then
    /// refuses the frame and leaves its state unchanged.
    fn embed(&mut self, boxes: &[[f32; 4]], out: &mut Vec<f32>) -> Result<usize, String>;
}

/// Choices about input and output, which do not change the tracking.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// States written besides confirmed: [`states::TENTATIVE`] and
    /// [`states::LOST`].
    pub include: u8,
    /// Drop invalid detections and count them, instead of refusing the frame.
    pub drop_invalid: bool,
    /// Skip a frame whose time does not move forward, instead of refusing it.
    pub skip_bad_time: bool,
}

/// Counts since the engine was made. [`Engine::reset`] keeps them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Frames tracked.
    pub frames: u64,
    /// Frames skipped because their time did not move forward.
    pub skipped_frames: u64,
    /// Invalid detections dropped.
    pub invalid_boxes: u64,
    /// Valid detections at or below the weak level.
    pub ignored_boxes: u64,
    /// Tracks started.
    pub tracks_started: u64,
    /// Lost tracks removed to make room.
    pub tracks_evicted: u64,
    /// Tracks not started for lack of room.
    pub tracks_refused: u64,
    /// Calls made to the embedder.
    pub embedder_calls: u64,
    /// Boxes embedded by the embedder.
    pub embedded_boxes: u64,
}

/// The tracks reported for one frame, one entry per field, in id order.
#[derive(Clone, Debug, Default)]
pub struct Output {
    /// Track ids, from 1.
    pub ids: Vec<i64>,
    /// Filtered boxes `[x1, y1, x2, y2]` in pixels for an axis-aligned geometry.
    pub boxes: Vec<[f32; 4]>,
    /// Filtered boxes `[cx, cy, w, h, angle]` for an oriented geometry, with the angle
    /// normalized to `[-pi/2, pi/2)`.
    pub oriented_boxes: Vec<[f32; 5]>,
    /// Scores of the latest matched detections.
    pub scores: Vec<f32>,
    /// Classes of the latest matched detections.
    pub class_ids: Vec<i32>,
    /// Input row of this frame's matched detection, or -1.
    pub det_index: Vec<i32>,
    /// `TrackState` as a number.
    pub states: Vec<u8>,
    /// Seconds since the track started.
    pub age_s: Vec<f32>,
    /// Seconds since the track was last matched.
    pub unseen_s: Vec<f32>,
}

impl Output {
    fn clear(&mut self) {
        self.ids.clear();
        self.boxes.clear();
        self.oriented_boxes.clear();
        self.scores.clear();
        self.class_ids.clear();
        self.det_index.clear();
        self.states.clear();
        self.age_s.clear();
        self.unseen_s.clear();
    }
}

/// Reused buffers of selective `ReID` and the snapshot for rolling a frame back.
#[derive(Default)]
struct Selective {
    /// Appearance vector of each kept detection, empty if the frame has none.
    det_vectors: Vectors,
    /// Number of tracks overlapping each detection.
    det_overlaps: Vec<u32>,
    /// The first track overlapping each detection.
    det_first: Vec<u32>,
    /// Number of kept detections overlapping each track.
    track_overlaps: Vec<u32>,
    /// Detections chosen for the embedder, in order.
    embedding_rows: Vec<u32>,
    /// Boxes of the detections chosen for the embedder.
    embedding_boxes: Vec<[f32; 4]>,
    /// The embedder's flat output, `embedding_rows.len() * width` numbers.
    embedding_values: Vec<f32>,
    /// Snapshot of the engine, to roll back a frame whose embedder fails.
    snapshot: Writer,
}

/// One tracker: a plan, its tracks and its buffers.
pub struct Engine {
    plan: Plan,
    options: Options,
    tracks: Tracks,
    /// Time of the latest tracked frame.
    time: Option<f64>,
    /// Camera motion of the frames skipped since the latest tracked one, or None.
    /// It is kept for the next tracked frame, which starts from where these ended.
    kept: Option<Affine>,
    stats: Stats,
    /// Smoothed camera pan speed, in box heights per second.
    pan: f32,
    /// Time since the previous tracked frame, in seconds.
    last_dt: f32,
    /// Scratch buffers of the pan speed estimate, reused every frame.
    pan_h: Vec<f32>,
    dets: Detections,
    matcher: Matcher,
    /// Predicted box of each track.
    boxes: Boxes,
    /// Predicted oriented box of each track, when the geometry is oriented.
    oriented_boxes: Option<Box<OrientedBoxes>>,
    /// Last observed box of each track, if some stage compares with it.
    last_boxes: Boxes,
    /// Last observed oriented box of each track, when the geometry is oriented.
    last_oriented_boxes: Option<Box<OrientedBoxes>>,
    /// Tenfolds of objects in this frame: `log10` of the number of detections
    /// above the weak level. 0 if no level depends on it.
    tenfolds: f64,
    /// State bit of each track that no stage has matched yet, else 0.
    track_bits: Vec<u8>,
    /// Kind bit of each detection that is still unused, else 0.
    det_bits: Vec<u8>,
    /// Class-group keys of the tracks, empty unless `class_groups` is set.
    track_keys: Vec<u64>,
    /// Class-group keys of the detections, empty unless `class_groups` is set.
    det_keys: Vec<u64>,
    rows: Vec<u32>,
    cols: Vec<u32>,
    r_scale: Vec<f32>,
    /// Unmatched strong detections considered for new tracks, by score.
    start_candidates: Vec<u32>,
    /// Buffers of selective `ReID` and the rollback snapshot.
    selective: Box<Selective>,
    /// Rows to write out.
    shown: Vec<u32>,
    out: Output,
}

/// A frame that has been read and accepted, but not yet tracked. Dropping it
/// changes nothing.
#[must_use = "a frame is only tracked by `run`"]
pub struct Frame<'a> {
    engine: &'a mut Engine,
    time: f64,
    /// The motion to apply to the tracks first, if any.
    camera: Option<Affine>,
}

impl<'a> Frame<'a> {
    /// Number of valid detections.
    #[must_use]
    pub fn detections(&self) -> usize {
        self.engine.dets.len()
    }

    /// Track the frame and return what it reports.
    ///
    /// # Panics
    ///
    /// If the plan has a custom similarity factor, which needs
    /// [`Frame::run_with_custom`] to supply a hook.
    #[allow(clippy::must_use_candidate)] // Tracking is the point.
    pub fn run(self) -> &'a Output {
        self.run_with_custom(None)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Track the frame with `custom` for any custom similarity factors, and
    /// return what it reports.
    ///
    /// # Errors
    ///
    /// [`Error::Custom`] or [`Error::CustomMissing`] if a custom factor fails or
    /// no hook was given. The frame then changes nothing.
    ///
    /// # Panics
    ///
    /// If restoring the internal snapshot of a frame whose custom factor failed
    /// fails, which cannot happen for a state the engine just encoded.
    #[allow(clippy::must_use_candidate)] // Tracking is the point.
    pub fn run_with_custom(
        self,
        custom: Option<&mut dyn CustomFactor>,
    ) -> Result<&'a Output, Error> {
        let time = self.time;
        let camera = self.camera;
        let engine = self.engine;
        if !engine.plan.custom {
            engine.step(time, camera, custom)?;
            return Ok(&engine.out);
        }
        let mut writer = Writer::new();
        engine.encode_state(&mut writer);
        let snapshot = writer.into_bytes();
        match engine.step(time, camera, custom) {
            Ok(()) => Ok(&engine.out),
            Err(error) => {
                let mut reader = Reader::new(&snapshot);
                engine
                    .restore_state(&mut reader)
                    .expect("a snapshot restores");
                Err(error)
            }
        }
    }

    /// Track the frame, embedding only the detections a selective `ReID` needs with
    /// `embedder`.
    ///
    /// On any error of the embedder or of the frame, the whole frame is rolled back:
    /// stats, tracks, time and each track's last embedded time are unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::Embedder`] if the embedder fails, or the appearance errors of an
    /// embedding shape, width or value.
    ///
    /// # Panics
    ///
    /// If restoring the internal snapshot of a frame whose embedder failed fails,
    /// which cannot happen for a state the engine just encoded.
    #[allow(clippy::must_use_candidate)] // Tracking is the point.
    pub fn run_with_embedder(self, embedder: &mut dyn Embedder) -> Result<&'a Output, Error> {
        self.run_with_embedder_and_custom(embedder, None)
    }

    /// Track the frame with `embedder` and `custom`, embedding only the detections a
    /// selective `ReID` needs.
    ///
    /// On any error of the embedder, the custom factor or the frame, the whole frame
    /// is rolled back: stats, tracks, time and each track's last embedded time are
    /// unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::Embedder`] if the embedder fails, [`Error::Custom`] or
    /// [`Error::CustomMissing`] if a custom factor fails or has no hook, or the
    /// appearance errors of an embedding shape, width or value.
    ///
    /// # Panics
    ///
    /// If restoring the internal snapshot of a frame that failed fails, which cannot
    /// happen for a state the engine just encoded.
    #[allow(clippy::must_use_candidate)] // Tracking is the point.
    pub fn run_with_embedder_and_custom(
        self,
        embedder: &mut dyn Embedder,
        custom: Option<&mut dyn CustomFactor>,
    ) -> Result<&'a Output, Error> {
        let time = self.time;
        let camera = self.camera;
        let engine = self.engine;
        let mut writer = std::mem::take(&mut engine.selective.snapshot);
        writer.clear();
        engine.encode_state(&mut writer);
        let result = engine.step_with_embedder(time, camera, embedder, custom);
        if result.is_err() {
            let mut reader = Reader::new(writer.as_slice());
            engine
                .restore_state(&mut reader)
                .expect("a snapshot restores");
        }
        engine.selective.snapshot = writer;
        result.map(|()| &engine.out)
    }
}

/// A configuration or compiled plan accepted by [`Engine::reconfigure`].
pub trait ReconfigurePlan {
    /// Check and resolve this value into a plan.
    ///
    /// # Errors
    ///
    /// [`Error`] if a [`Spec`] is invalid.
    fn resolve(self) -> Result<Plan, Error>;
}

impl ReconfigurePlan for &Spec {
    fn resolve(self) -> Result<Plan, Error> {
        Plan::new(self)
    }
}

impl ReconfigurePlan for Spec {
    fn resolve(self) -> Result<Plan, Error> {
        Plan::new(&self)
    }
}

impl ReconfigurePlan for Plan {
    fn resolve(self) -> Result<Plan, Error> {
        Ok(self)
    }
}

impl ReconfigurePlan for &Plan {
    fn resolve(self) -> Result<Plan, Error> {
        Ok(self.clone())
    }
}

/// Check the choices about input and output.
fn check_options(options: Options) -> Result<(), Error> {
    if options.include & !(states::TENTATIVE | states::LOST) != 0 {
        return Err(Error::Include {
            bits: options.include,
        });
    }
    Ok(())
}

/// Which motion model a plan uses, ignoring its parameters.
fn motion_kind(motion: CompiledMotion) -> u8 {
    match motion {
        CompiledMotion::Kalman => 0,
        CompiledMotion::Average { .. } => 1,
        CompiledMotion::Stationary => 2,
    }
}

impl Engine {
    /// A new engine without tracks. Allocates room for `max_tracks`.
    ///
    /// # Errors
    ///
    /// [`Error::Include`] if `options.include` asks for other states.
    pub fn new(plan: Plan, options: Options) -> Result<Self, Error> {
        check_options(options)?;
        let oriented = plan.geometry == Geometry::Oriented;
        let tracks = Tracks::with_history_oriented(
            plan.lifecycle.max_tracks,
            plan.history,
            plan.replay,
            oriented,
        );
        Ok(Self {
            plan,
            options,
            tracks,
            time: None,
            kept: None,
            stats: Stats::default(),
            pan: 0.0,
            last_dt: 0.0,
            pan_h: Vec::new(),
            dets: Detections::default(),
            matcher: Matcher::default(),
            boxes: Boxes::default(),
            oriented_boxes: oriented.then(Box::<OrientedBoxes>::default),
            last_boxes: Boxes::default(),
            last_oriented_boxes: oriented.then(Box::<OrientedBoxes>::default),
            tenfolds: 0.0,
            track_bits: Vec::new(),
            det_bits: Vec::new(),
            track_keys: Vec::new(),
            det_keys: Vec::new(),
            rows: Vec::new(),
            cols: Vec::new(),
            r_scale: Vec::new(),
            start_candidates: Vec::new(),
            selective: Box::default(),
            shown: Vec::new(),
            out: Output::default(),
        })
    }

    /// Change the config and options of a live engine, keeping every track.
    ///
    /// Checks everything before changing anything, so on error the engine, its
    /// plan and its tracks are unchanged.
    ///
    /// # Errors
    ///
    /// An invalid `spec` or `options`, or an [`Error::NeedsNewTracker`] for a
    /// change that cannot keep the live tracks.
    pub fn reconfigure(
        &mut self,
        config: impl ReconfigurePlan,
        options: Options,
    ) -> Result<(), Error> {
        let plan = config.resolve()?;
        check_options(options)?;
        if motion_kind(self.plan.motion) != motion_kind(plan.motion) {
            return Err(Error::NeedsNewTracker {
                field: "Config.motion",
                reason: "the motion model cannot change while tracking",
            });
        }
        if self.plan.geometry != plan.geometry {
            return Err(Error::NeedsNewTracker {
                field: "Config.geometry",
                reason: "the box geometry cannot change while tracking",
            });
        }
        if !self.plan.replay && plan.replay && !self.tracks.is_empty() {
            return Err(Error::NeedsNewTracker {
                field: "Config.motion.replay_gaps",
                reason: "replay_gaps cannot be turned on while tracks exist",
            });
        }
        if plan.lifecycle.max_tracks < self.tracks.len() {
            return Err(Error::NeedsNewTracker {
                field: "Lifecycle.max_tracks",
                reason: "max_tracks cannot shrink below the number of live tracks",
            });
        }
        let old_depth = self.plan.history;
        let new_depth = plan.history;
        // A last-seen stage can turn on while tracking: existing tracks seed their
        // history from their current state. Other history grows still need the old
        // observations to be stored.
        let can_seed = old_depth == 0 && plan.last_seen;
        if new_depth > old_depth
            && !self.tracks.is_empty()
            && (if old_depth == 0 {
                !can_seed
            } else {
                (0..self.tracks.len()).any(|row| self.tracks.observations(row) as usize > old_depth)
            })
        {
            return Err(Error::NeedsNewTracker {
                field: "Plan.history",
                reason: "history cannot grow once observations have been evicted",
            });
        }

        self.tracks
            .reconfigure(plan.lifecycle.max_tracks, plan.history, plan.replay);
        if plan.reentry.is_none() {
            self.tracks.clear_away();
            self.pan = 0.0;
        }
        self.plan = plan;
        self.options = options;
        self.clear_scratch();
        Ok(())
    }

    /// The live tracks.
    #[must_use]
    pub fn tracks(&self) -> &Tracks {
        &self.tracks
    }

    /// The kind of box the engine was built for.
    #[must_use]
    pub fn geometry(&self) -> Geometry {
        self.plan.geometry
    }

    /// Counts since the engine was made.
    #[must_use]
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Smoothed camera pan speed, in box heights per second.
    #[must_use]
    pub fn pan(&self) -> f32 {
        self.pan
    }

    /// Remove all tracks and forget the time and the camera, for a new video. Ids and
    /// stats continue.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.time = None;
        self.kept = None;
        self.pan = 0.0;
        self.last_dt = 0.0;
    }

    /// Append the live engine and tracks to `writer`. Scratch buffers are not saved.
    pub fn encode_state(&self, writer: &mut Writer) {
        if let Some(time) = self.time {
            writer.u8(1);
            writer.f64(time);
        } else {
            writer.u8(0);
        }
        if let Some(m) = self.kept {
            writer.u8(1);
            for value in [m.a, m.b, m.tx, m.c, m.d, m.ty] {
                writer.f64(value);
            }
        } else {
            writer.u8(0);
        }
        let s = self.stats;
        for value in [
            s.frames,
            s.skipped_frames,
            s.invalid_boxes,
            s.ignored_boxes,
            s.tracks_started,
            s.tracks_evicted,
            s.tracks_refused,
            s.embedder_calls,
            s.embedded_boxes,
        ] {
            writer.u64(value);
        }
        self.tracks.encode_state(writer);
        writer.f32(self.pan);
    }

    /// Replace the live engine and tracks with those read from `reader`, checking them
    /// against this engine's plan. Scratch buffers are cleared.
    ///
    /// # Errors
    ///
    /// [`StateError`] on truncated, extra, inconsistent or invalid state.
    pub fn restore_state(&mut self, reader: &mut Reader<'_>) -> Result<(), StateError> {
        let time = match reader.u8()? {
            0 => None,
            1 => Some(reader.finite_f64()?),
            other => {
                return Err(StateError::new(format!(
                    "invalid state: unknown time marker {other}"
                )));
            }
        };
        let kept = match reader.u8()? {
            0 => None,
            1 => {
                let a = reader.finite_f64()?;
                let b = reader.finite_f64()?;
                let tx = reader.finite_f64()?;
                let c = reader.finite_f64()?;
                let d = reader.finite_f64()?;
                let ty = reader.finite_f64()?;
                Some(Affine { a, b, tx, c, d, ty })
            }
            other => {
                return Err(StateError::new(format!(
                    "invalid state: unknown camera marker {other}"
                )));
            }
        };
        let stats = Stats {
            frames: reader.u64()?,
            skipped_frames: reader.u64()?,
            invalid_boxes: reader.u64()?,
            ignored_boxes: reader.u64()?,
            tracks_started: reader.u64()?,
            tracks_evicted: reader.u64()?,
            tracks_refused: reader.u64()?,
            embedder_calls: reader.u64()?,
            embedded_boxes: reader.u64()?,
        };
        let tracks = Tracks::decode_state_oriented(
            reader,
            self.plan.lifecycle.max_tracks,
            self.plan.history,
            self.plan.replay,
            self.plan.memory.is_some(),
            self.plan.geometry == Geometry::Oriented,
        )?;
        let pan = reader.finite_f32()?;
        if pan < 0.0 {
            return Err(StateError::new(
                "invalid state: pan speed must be 0 or more",
            ));
        }

        self.time = time;
        self.kept = kept;
        self.stats = stats;
        self.tracks = tracks;
        self.pan = pan;
        self.last_dt = 0.0;
        self.clear_scratch();
        Ok(())
    }

    /// Forget everything that only the last frame used.
    fn clear_scratch(&mut self) {
        self.dets = Detections::default();
        self.matcher = Matcher::default();
        self.selective.det_vectors = Vectors::default();
        self.boxes = Boxes::default();
        if let Some(boxes) = &mut self.oriented_boxes {
            **boxes = OrientedBoxes::default();
        }
        self.last_boxes = Boxes::default();
        if let Some(boxes) = &mut self.last_oriented_boxes {
            **boxes = OrientedBoxes::default();
        }
        self.tenfolds = 0.0;
        self.track_bits.clear();
        self.det_bits.clear();
        self.track_keys.clear();
        self.det_keys.clear();
        self.rows.clear();
        self.cols.clear();
        self.r_scale.clear();
        self.start_candidates.clear();
        self.selective.det_overlaps.clear();
        self.selective.det_first.clear();
        self.selective.track_overlaps.clear();
        self.selective.embedding_rows.clear();
        self.selective.embedding_boxes.clear();
        self.selective.embedding_values.clear();
        self.shown.clear();
        self.out.clear();
    }

    /// Check a frame and copy it in. `rows` holds
    /// `x1, y1, x2, y2, score, class_id` for each detection, and `time` is in
    /// seconds. `camera` maps the frame of the previous call to this one, or is
    /// `None`. `embeddings` has a row for each detection, or is `None`. A frame
    /// whose time does not move forward is skipped: this returns `None`, counts the
    /// skip, and keeps the camera for the next tracked frame.
    ///
    /// # Errors
    ///
    /// A rejected frame changes nothing. The checks come in this order: the time,
    /// then the camera, then the detections, then the embeddings.
    pub fn load(
        &mut self,
        rows: &[f32],
        time: f64,
        camera: Option<CameraInput<'_>>,
        embeddings: Option<EmbeddingInput<'_>>,
    ) -> Result<Option<Frame<'_>>, Error> {
        let Some((time, camera)) = self.accept(rows, time, camera)? else {
            return Ok(None);
        };
        let width = match self.plan.geometry {
            Geometry::AxisAligned => 6,
            Geometry::Oriented => 7,
        };
        self.read_embeddings(embeddings, rows.len() / width)?;
        Ok(Some(Frame {
            engine: self,
            time,
            camera,
        }))
    }

    /// Check a frame and read its detections, without embeddings. `None` means the
    /// frame was skipped because its time did not move forward.
    fn accept(
        &mut self,
        rows: &[f32],
        time: f64,
        camera: Option<CameraInput<'_>>,
    ) -> Result<Option<(f64, Option<Affine>)>, Error> {
        let width = match self.plan.geometry {
            Geometry::AxisAligned => 6,
            Geometry::Oriented => 7,
        };
        if rows.len() % width != 0 {
            return Err(match self.plan.geometry {
                Geometry::AxisAligned => Error::Shape { values: rows.len() },
                Geometry::Oriented => Error::ShapeOriented { values: rows.len() },
            });
        }
        if !time.is_finite() {
            return Err(Error::TimeNotFinite { time });
        }
        let skip = match self.time.filter(|&previous| time <= previous) {
            Some(previous) if !self.options.skip_bad_time => {
                return Err(Error::TimeNotAfter { time, previous });
            }
            Some(_) => true,
            None => false,
        };
        let camera = camera::effective(self.kept, camera)?;
        if skip {
            self.stats.skipped_frames += 1;
            self.kept = camera;
            return Ok(None);
        }
        match self.plan.geometry {
            Geometry::AxisAligned => self.dets.read(rows, self.options.drop_invalid)?,
            Geometry::Oriented => self.dets.read_oriented(rows, self.options.drop_invalid)?,
        }
        Ok(Some((time, camera)))
    }

    /// [`Engine::load`] for a frame whose embeddings come from an embedder in
    /// [`Frame::run_with_embedder`].
    ///
    /// # Errors
    ///
    /// As [`Engine::load`], and [`Error::EmbeddingsUnused`] if the plan does not use
    /// appearance.
    fn load_with_embedder(
        &mut self,
        rows: &[f32],
        time: f64,
        camera: Option<CameraInput<'_>>,
    ) -> Result<Option<Frame<'_>>, Error> {
        let Some((time, camera)) = self.accept(rows, time, camera)? else {
            return Ok(None);
        };
        if self.plan.memory.is_none() {
            return Err(Error::EmbeddingsUnused);
        }
        self.selective.det_vectors.dim = 0;
        self.selective.det_vectors.present.clear();
        self.selective.det_vectors.values.clear();
        Ok(Some(Frame {
            engine: self,
            time,
            camera,
        }))
    }

    /// [`Engine::load`] and [`Frame::run`]. A skipped frame gives empty output.
    ///
    /// # Errors
    ///
    /// As [`Engine::load`], and [`Error::CustomMissing`] if the plan has a custom
    /// similarity factor.
    pub fn update(
        &mut self,
        rows: &[f32],
        time: f64,
        camera: Option<CameraInput<'_>>,
        embeddings: Option<EmbeddingInput<'_>>,
    ) -> Result<&Output, Error> {
        self.update_with_custom(rows, time, camera, embeddings, None)
    }

    /// [`Engine::update`] with `custom` for any custom similarity factors.
    ///
    /// The hook is called at most once per custom factor of each stage and frame,
    /// only when the stage has candidate pairs. Without any custom factor in the
    /// plan, this takes the same path as [`Engine::update`]. If the hook fails,
    /// the frame is rolled back and changes nothing.
    ///
    /// # Errors
    ///
    /// As [`Engine::update`], and [`Error::Custom`] if a custom factor fails.
    pub fn update_with_custom(
        &mut self,
        rows: &[f32],
        time: f64,
        camera: Option<CameraInput<'_>>,
        embeddings: Option<EmbeddingInput<'_>>,
        custom: Option<&mut dyn CustomFactor>,
    ) -> Result<&Output, Error> {
        if let Some(frame) = self.load(rows, time, camera, embeddings)? {
            frame.run_with_custom(custom)?;
        } else {
            self.out.clear();
        }
        Ok(&self.out)
    }

    /// [`Engine::update`] with `embedder` for selective `ReID`: only the detections the
    /// frame needs are embedded, see [`Frame::run_with_embedder`].
    ///
    /// # Errors
    ///
    /// As [`Engine::load`], [`Error::Embedder`] if the embedder fails, or one of the
    /// appearance errors if the embedder's output is not a valid embedding matrix.
    /// The frame then changes nothing.
    pub fn update_with_embedder(
        &mut self,
        rows: &[f32],
        time: f64,
        camera: Option<CameraInput<'_>>,
        embedder: &mut dyn Embedder,
    ) -> Result<&Output, Error> {
        self.update_with_embedder_and_custom(rows, time, camera, embedder, None)
    }

    /// [`Engine::update_with_embedder`] with `custom` for any custom similarity
    /// factors.
    ///
    /// If the embedder or the hook fails, the frame is rolled back and changes
    /// nothing.
    ///
    /// # Errors
    ///
    /// As [`Engine::update_with_embedder`], and [`Error::Custom`] if a custom factor
    /// fails.
    pub fn update_with_embedder_and_custom(
        &mut self,
        rows: &[f32],
        time: f64,
        camera: Option<CameraInput<'_>>,
        embedder: &mut dyn Embedder,
        custom: Option<&mut dyn CustomFactor>,
    ) -> Result<&Output, Error> {
        if let Some(frame) = self.load_with_embedder(rows, time, camera)? {
            frame.run_with_embedder_and_custom(embedder, custom)?;
        } else {
            self.out.clear();
        }
        Ok(&self.out)
    }

    /// Check the embeddings of a frame whose detections have been read, copy those of the
    /// kept detections into `det_vectors` and scale the copy to unit vectors. Changes
    /// nothing if they are refused. `rows` is the number of rows given, before any were
    /// dropped. A frame without detections needs `[0, D]` or no embeddings at all.
    fn read_embeddings(
        &mut self,
        input: Option<EmbeddingInput<'_>>,
        rows: usize,
    ) -> Result<(), Error> {
        if self.plan.memory.is_none() {
            self.selective.det_vectors.dim = 0;
            self.selective.det_vectors.present.clear();
            self.selective.det_vectors.values.clear();
            // Nothing reads them, so passing any is a mistake that is reported.
            return match input {
                Some(_) => Err(Error::EmbeddingsUnused),
                None => Ok(()),
            };
        }
        self.selective.det_vectors.dim = 0;
        let Some(input) = input else {
            return if rows == 0 {
                Ok(())
            } else {
                Err(Error::EmbeddingsMissing)
            };
        };
        let width = input.dim;
        if rows.checked_mul(width) != Some(input.values.len()) {
            return Err(Error::EmbeddingRows {
                rows,
                values: input.values.len(),
            });
        }
        if !(1..=MOST_WIDTH).contains(&width) {
            return Err(Error::EmbeddingWidth { value: width });
        }
        let stored = self.tracks.appearance().dim();
        if stored != 0 && width != stored {
            return Err(Error::EmbeddingWidthChanged {
                expected: stored,
                got: width,
            });
        }
        if rows == 0 {
            return Ok(());
        }
        // The rows are copied first, so the checks and the scaling work on the copy
        // alone: what is checked is what is stored. The copy is kept only if every check
        // passes.
        let det = &mut self.selective.det_vectors;
        det.values.clear();
        det.present.clear();
        for i in 0..self.dets.len() {
            let row = self.dets.source(i) as usize;
            det.values
                .extend_from_slice(&input.values[row * width..(row + 1) * width]);
        }
        // The common case is all finite, which a fold does without stopping early; only a
        // failure looks for the row.
        let finite = det.values.iter().fold(true, |ok, v| ok & v.is_finite());
        if !finite {
            for (i, values) in det.values.chunks_exact(width).enumerate() {
                if let Some(&value) = values.iter().find(|v| !v.is_finite()) {
                    return Err(Error::EmbeddingValue {
                        row: self.dets.source(i) as usize,
                        value,
                    });
                }
            }
        }
        for values in det.values.chunks_exact_mut(width) {
            det.present.push(normalize(values));
        }
        det.dim = width;
        Ok(())
    }

    fn begin(&mut self, time: f64, camera: Option<Affine>) {
        self.stats.frames += 1;
        self.stats.invalid_boxes += self.dets.dropped as u64;
        self.kept = None;
        if self.plan.memory.is_some() && self.selective.det_vectors.dim > 0 {
            self.tracks
                .set_appearance_width(self.selective.det_vectors.dim);
        }
        self.remove_expired(time);
        self.predict(time, camera);
        self.time = Some(time);
        self.split_detections();
    }

    fn finish(
        &mut self,
        time: f64,
        camera: Option<Affine>,
        custom: Option<&mut dyn CustomFactor>,
    ) -> Result<(), Error> {
        self.match_stages(time, custom)?;
        self.apply_matches(time, camera);
        self.remove_unseen(time);
        self.start_tracks(time);
        self.write_output(time);
        Ok(())
    }

    fn step(
        &mut self,
        time: f64,
        camera: Option<Affine>,
        custom: Option<&mut dyn CustomFactor>,
    ) -> Result<(), Error> {
        self.begin(time, camera);
        self.finish(time, camera, custom)
    }

    fn step_with_embedder(
        &mut self,
        time: f64,
        camera: Option<Affine>,
        embedder: &mut dyn Embedder,
        custom: Option<&mut dyn CustomFactor>,
    ) -> Result<(), Error> {
        self.begin(time, camera);
        self.embed_selected(time, embedder)?;
        self.finish(time, camera, custom)
    }

    /// Select the detections that need an embedding and call `embedder` for them once,
    /// filling `det_vectors`.
    #[allow(clippy::too_many_lines)]
    fn embed_selected(&mut self, time: f64, embedder: &mut dyn Embedder) -> Result<(), Error> {
        let Some(memory) = self.plan.memory else {
            return Err(Error::EmbeddingsUnused);
        };
        let (nd, nt) = (self.dets.len(), self.tracks.len());
        self.selective.det_overlaps.clear();
        self.selective.det_overlaps.resize(nd, 0);
        self.selective.det_first.clear();
        self.selective.det_first.resize(nd, 0);
        self.selective.track_overlaps.clear();
        self.selective.track_overlaps.resize(nt, 0);

        let oriented = self.plan.geometry == Geometry::Oriented;
        let (dx1, dy1, dx2, dy2) = if oriented {
            let b = &self.dets.oriented_boxes;
            (&b.x1, &b.y1, &b.x2, &b.y2)
        } else {
            let b = &self.dets.boxes;
            (&b.x1, &b.y1, &b.x2, &b.y2)
        };
        let (tx1, ty1, tx2, ty2) = if oriented {
            let b = self
                .oriented_boxes
                .as_deref()
                .expect("oriented engine has oriented boxes");
            (&b.x1, &b.y1, &b.x2, &b.y2)
        } else {
            (
                &self.boxes.x1,
                &self.boxes.y1,
                &self.boxes.x2,
                &self.boxes.y2,
            )
        };
        for t in 0..nt {
            let ax1 = tx1[t];
            let ay1 = ty1[t];
            let ax2 = tx2[t];
            let ay2 = ty2[t];
            for i in 0..nd {
                let width = ax2.min(dx2[i]) - ax1.max(dx1[i]);
                let height = ay2.min(dy2[i]) - ay1.max(dy1[i]);
                if width > 0.0 && height > 0.0 {
                    if self.selective.det_overlaps[i] == 0 {
                        self.selective.det_first[i] = t as u32;
                    }
                    self.selective.det_overlaps[i] += 1;
                    self.selective.track_overlaps[t] += 1;
                }
            }
        }

        let states = self.tracks.state();
        let appearance_stage_can_match = self.plan.stages.iter().any(|stage| {
            matches!(stage.measure, Measure::Appearance)
                && stage.dets & dets::STRONG != 0
                && states
                    .iter()
                    .any(|&state| stage.tracks & (1 << state as u8) != 0)
        });

        let track_states = self.tracks.state();
        let track_appearance = self.tracks.appearance();
        let last_embedded = self.tracks.last_embedded();
        let refresh_s = memory.refresh_s;
        self.selective.embedding_rows.clear();
        for i in 0..nd {
            if self.det_bits[i] != dets::STRONG {
                continue;
            }
            let overlaps = self.selective.det_overlaps[i];
            let need = if overlaps == 0 {
                self.dets.score[i] > self.new_track_for(self.dets.class_id[i])
                    || appearance_stage_can_match
            } else if overlaps == 1 {
                let t = self.selective.det_first[i] as usize;
                track_states[t] == TrackState::Lost
                    || self.selective.track_overlaps[t] >= 2
                    || track_appearance.row(t).is_none()
                    || time - last_embedded[t] > refresh_s
            } else {
                true
            };
            if need {
                self.selective.embedding_rows.push(i as u32);
            }
        }

        let k = self.selective.embedding_rows.len();
        if k == 0 {
            self.selective.det_vectors.dim = 0;
            self.selective.det_vectors.present.clear();
            self.selective.det_vectors.present.resize(nd, false);
            self.selective.det_vectors.values.clear();
            return Ok(());
        }
        self.selective.embedding_boxes.clear();
        if oriented {
            let b = &self.dets.oriented_boxes;
            for &i in &self.selective.embedding_rows {
                let i = i as usize;
                self.selective
                    .embedding_boxes
                    .push([b.x1[i], b.y1[i], b.x2[i], b.y2[i]]);
            }
        } else {
            let b = &self.dets.boxes;
            for &i in &self.selective.embedding_rows {
                let i = i as usize;
                self.selective
                    .embedding_boxes
                    .push([b.x1[i], b.y1[i], b.x2[i], b.y2[i]]);
            }
        }
        self.selective.embedding_values.clear();
        let width = embedder
            .embed(
                &self.selective.embedding_boxes,
                &mut self.selective.embedding_values,
            )
            .map_err(|message| Error::Embedder { message })?;
        if !(1..=MOST_WIDTH).contains(&width) {
            return Err(Error::EmbeddingWidth { value: width });
        }
        if k.checked_mul(width) != Some(self.selective.embedding_values.len()) {
            return Err(Error::EmbeddingRows {
                rows: k,
                values: self.selective.embedding_values.len(),
            });
        }
        let stored = self.tracks.appearance().dim();
        if stored != 0 && width != stored {
            return Err(Error::EmbeddingWidthChanged {
                expected: stored,
                got: width,
            });
        }
        let finite = self
            .selective
            .embedding_values
            .iter()
            .fold(true, |ok, v| ok & v.is_finite());
        if !finite {
            for (index, values) in self
                .selective
                .embedding_values
                .chunks_exact(width)
                .enumerate()
            {
                if let Some(&value) = values.iter().find(|v| !v.is_finite()) {
                    let detection = self.selective.embedding_rows[index] as usize;
                    return Err(Error::EmbeddingValue {
                        row: self.dets.source(detection) as usize,
                        value,
                    });
                }
            }
        }
        self.stats.embedder_calls += 1;
        self.stats.embedded_boxes += k as u64;
        self.tracks.set_appearance_width(width);
        let values = &self.selective.embedding_values;
        let det = &mut self.selective.det_vectors;
        det.dim = width;
        det.present.clear();
        det.present.resize(nd, false);
        det.values.clear();
        det.values.resize(nd * width, 0.0);
        for (index, &detection) in self.selective.embedding_rows.iter().enumerate() {
            let detection = detection as usize;
            let source = &values[index * width..(index + 1) * width];
            let target = &mut det.values[detection * width..(detection + 1) * width];
            target.copy_from_slice(source);
            det.present[detection] = normalize(target);
        }
        Ok(())
    }

    /// Move every track by the camera, then to `time`, and drop those that stopped
    /// being usable.
    fn predict(&mut self, time: f64, camera: Option<Affine>) {
        if let Some(motion) = camera {
            match self.plan.geometry {
                Geometry::AxisAligned => self.tracks.move_by(&motion),
                Geometry::Oriented => self.tracks.move_by_oriented(&motion),
            }
        }
        if let Some(previous) = self.time {
            // An enormous gap must not become infinite.
            let dt = ((time - previous) as f32).min(f32::MAX);
            self.last_dt = dt;
            if self.plan.freeze_lost_size && matches!(self.plan.motion, CompiledMotion::Kalman) {
                self.tracks.freeze_unseen_sizes(previous);
            }
            match self.plan.motion {
                CompiledMotion::Kalman => self.tracks.predict(dt, self.plan.noise),
                CompiledMotion::Average { .. } => self.tracks.advance(dt),
                CompiledMotion::Stationary => {}
            }
        }
        match self.plan.geometry {
            Geometry::AxisAligned => {
                self.tracks.write_boxes(&mut self.boxes);
                if self.time.is_some() && !all_usable(&self.tracks, &self.boxes) {
                    self.tracks.retain(usable);
                    self.tracks.write_boxes(&mut self.boxes);
                }
                if self.plan.last_seen {
                    self.tracks.write_last_boxes(&mut self.last_boxes);
                }
            }
            Geometry::Oriented => {
                let boxes = self
                    .oriented_boxes
                    .as_deref_mut()
                    .expect("oriented engine has oriented boxes");
                self.tracks.write_boxes_oriented(boxes);
                if self.time.is_some() && !all_usable_oriented(&self.tracks, boxes) {
                    self.tracks.retain(usable_oriented);
                    self.tracks.write_boxes_oriented(boxes);
                }
                if self.plan.last_seen {
                    self.tracks.write_last_boxes_oriented(
                        self.last_oriented_boxes
                            .as_deref_mut()
                            .expect("oriented engine has last boxes"),
                    );
                }
            }
        }
        self.tracks.det_index_mut().fill(-1);
    }

    fn split_detections(&mut self) {
        if self.plan.per_class.is_none() {
            let weak = self.plan.scores.weak;
            if self.plan.scaled {
                let objects = self.dets.score.iter().filter(|&&s| s > weak).count();
                self.tenfolds = (objects.max(1) as f64).log10();
            }
            let strong = self.strong();
            self.det_bits.clear();
            self.det_bits.extend(self.dets.score.iter().map(|&s| {
                if s > strong {
                    dets::STRONG
                } else if s > weak {
                    dets::WEAK
                } else {
                    0
                }
            }));
            let ignored: usize = self.det_bits.iter().map(|&b| usize::from(b == 0)).sum();
            self.stats.ignored_boxes += ignored as u64;
            return;
        }
        if self.plan.scaled {
            let mut objects = 0_usize;
            for i in 0..self.dets.score.len() {
                let weak = self.weak_for(self.dets.class_id[i]);
                if self.dets.score[i] > weak {
                    objects += 1;
                }
            }
            self.tenfolds = (objects.max(1) as f64).log10();
        }
        self.det_bits.clear();
        for i in 0..self.dets.score.len() {
            let class = self.dets.class_id[i];
            let score = self.dets.score[i];
            let strong = self.strong_for(class);
            let weak = self.weak_for(class);
            self.det_bits.push(if score > strong {
                dets::STRONG
            } else if score > weak {
                dets::WEAK
            } else {
                0
            });
        }
        let ignored: usize = self.det_bits.iter().map(|&b| usize::from(b == 0)).sum();
        self.stats.ignored_boxes += ignored as u64;
    }

    /// The strong level for this frame.
    fn strong(&self) -> f32 {
        let s = self.plan.scores;
        self.level(s.strong, s.strong_per_tenfold, s.weak, 1.0)
    }

    /// The weak level of `class_id` for this frame.
    fn weak_for(&self, class_id: i32) -> f32 {
        self.plan
            .class_override(class_id)
            .and_then(|entry| entry.weak)
            .unwrap_or(self.plan.scores.weak)
    }

    /// The strong level of `class_id` for this frame.
    fn strong_for(&self, class_id: i32) -> f32 {
        let s = self.plan.scores;
        let Some(entry) = self.plan.class_override(class_id) else {
            return self.strong();
        };
        let weak = entry.weak.unwrap_or(s.weak);
        let strong = entry.strong.unwrap_or(s.strong);
        self.level(strong, s.strong_per_tenfold, weak, 1.0)
    }

    /// The level above which this frame starts tracks.
    fn new_track(&self) -> f32 {
        let s = self.plan.scores;
        self.level(s.new_track, s.new_track_per_tenfold, self.strong(), 1.0)
    }

    /// The new-track level of `class_id` for this frame.
    fn new_track_for(&self, class_id: i32) -> f32 {
        let s = self.plan.scores;
        let Some(entry) = self.plan.class_override(class_id) else {
            return self.new_track();
        };
        let strong = self.strong_for(class_id);
        let base = entry.new_track.unwrap_or(s.new_track);
        self.level(base, s.new_track_per_tenfold, strong, 1.0)
    }

    /// Recompute the class-group keys of the detections and the tracks.
    fn fill_class_keys(&mut self) {
        let Some(groups) = self.plan.class_groups.as_ref() else {
            return;
        };
        self.track_keys.clear();
        self.track_keys
            .extend(self.tracks.class_id().iter().map(|&id| groups.key(id)));
        self.det_keys.clear();
        self.det_keys
            .extend(self.dets.class_id.iter().map(|&id| groups.key(id)));
    }

    /// Recompute only the class-group keys of the tracks.
    fn fill_track_keys(&mut self) {
        let Some(groups) = self.plan.class_groups.as_ref() else {
            return;
        };
        self.track_keys.clear();
        self.track_keys
            .extend(self.tracks.class_id().iter().map(|&id| groups.key(id)));
    }

    /// The minimum similarity of `stage` for this frame.
    fn minimum(&self, stage: &CompiledStage) -> f32 {
        let lowest = stage.lowest_minimum();
        self.level(stage.min_similarity, stage.per_tenfold, lowest, BELOW_ONE)
    }

    /// `base`, moved by `step` for every tenfold of objects and kept within
    /// `low..=high`. Without any step the plan has checked `base` already.
    fn level(&self, base: f32, step: f32, low: f32, high: f32) -> f32 {
        if !self.plan.scaled {
            return base;
        }
        (f64::from(base) + f64::from(step) * self.tenfolds).clamp(f64::from(low), f64::from(high))
            as f32
    }

    fn match_stages<'custom, 'object>(
        &mut self,
        time: f64,
        mut custom: Option<&'custom mut (dyn CustomFactor + 'object)>,
    ) -> Result<(), Error> {
        self.track_bits.clear();
        self.track_bits
            .extend(self.tracks.state().iter().map(|&s| 1 << s as u8));
        if self.tracks.away().iter().any(|&away| away != 0) {
            let per_class = self.plan.per_class.is_some();
            for row in 0..self.tracks.len() {
                if self.tracks.away()[row] == 0 || self.tracks.state()[row] != TrackState::Lost {
                    continue;
                }
                let max_unseen = if per_class {
                    self.plan.max_unseen_for(self.tracks.class_id()[row])
                } else {
                    self.plan.lifecycle.max_unseen_s
                };
                let within = time - self.tracks.last_seen()[row] <= max_unseen + TIME_MARGIN;
                self.track_bits[row] = states::REENTRY | if within { states::LOST } else { 0 };
            }
        }
        self.rows.clear();
        self.cols.clear();

        // Classes are only compared if some pair could differ.
        let check_class = self.plan.same_class
            && self.dets.class_id.first().is_some_and(|&first| {
                !(all_equal(&self.dets.class_id, first) && all_equal(self.tracks.class_id(), first))
            });
        if self.plan.class_groups.is_some() {
            self.fill_class_keys();
        }
        let oriented = self.plan.geometry == Geometry::Oriented;
        let sides = Sides {
            tracks: &self.tracks,
            geometry: self.plan.geometry,
            track_boxes: self.boxes.as_ref(),
            track_oriented: oriented.then(|| {
                self.oriented_boxes
                    .as_deref()
                    .expect("oriented engine has oriented boxes")
                    .as_ref()
            }),
            last_boxes: self.last_boxes.as_ref(),
            last_oriented: oriented.then(|| {
                self.last_oriented_boxes
                    .as_deref()
                    .expect("oriented engine has last boxes")
                    .as_ref()
            }),
            track_class: self.tracks.class_id(),
            track_class_keys: if self.plan.class_groups.is_some() {
                Some(self.track_keys.as_slice())
            } else {
                None
            },
            det_boxes: self.dets.boxes.as_ref(),
            det_oriented: oriented.then(|| self.dets.oriented_boxes.as_ref()),
            det_score: &self.dets.score,
            det_class: &self.dets.class_id,
            det_class_keys: if self.plan.class_groups.is_some() {
                Some(self.det_keys.as_slice())
            } else {
                None
            },
            check_class,
            track_vectors: self.tracks.appearance(),
            det_vectors: &self.selective.det_vectors,
            fade: &self.plan.fade,
            now: time,
            noise: self.plan.noise,
        };
        for (stage_index, stage) in self.plan.stages.iter().enumerate() {
            let min = self.minimum(stage);
            self.matcher.run(
                stage_index,
                stage,
                min,
                &sides,
                &mut self.track_bits,
                &mut self.det_bits,
                &mut self.rows,
                &mut self.cols,
                custom.as_deref_mut(),
            )?;
        }
        Ok(())
    }

    /// Correct the matched tracks and move every track to its new state.
    fn apply_matches(&mut self, time: f64, camera: Option<Affine>) {
        if matches!(self.plan.motion, CompiledMotion::Kalman) {
            self.fill_r_scale();
        }
        match self.plan.geometry {
            Geometry::AxisAligned => {
                let dets = self.dets.boxes.as_ref();
                if self.plan.replay {
                    // Before the correction and the new observation: it starts from the
                    // previous ones.
                    self.tracks
                        .rewind(&self.rows, dets, &self.cols, time, self.plan.noise);
                }
                if matches!(self.plan.motion, CompiledMotion::Kalman) {
                    self.tracks.correct(
                        &self.rows,
                        dets,
                        &self.cols,
                        &self.r_scale,
                        self.plan.noise,
                    );
                }
                self.tracks.observe(&self.rows, dets, &self.cols, time);
            }
            Geometry::Oriented => {
                let dets = self.dets.oriented_boxes.as_ref();
                if self.plan.replay {
                    self.tracks
                        .rewind(&self.rows, dets, &self.cols, time, self.plan.noise);
                }
                if matches!(self.plan.motion, CompiledMotion::Kalman) {
                    self.tracks.correct_oriented(
                        &self.rows,
                        dets,
                        &self.cols,
                        &self.r_scale,
                        self.plan.noise,
                    );
                }
                self.tracks
                    .observe_oriented(&self.rows, dets, &self.cols, time);
            }
        }
        match self.plan.motion {
            CompiledMotion::Kalman => {}
            CompiledMotion::Average { steps } => self.tracks.follow(&self.rows, steps),
            CompiledMotion::Stationary => self.tracks.follow(&self.rows, 0),
        }
        if let Some(memory) = self.plan.memory {
            self.remember(memory, time);
        }
        for (&row, &col) in self.rows.iter().zip(&self.cols) {
            let col = col as usize;
            self.tracks.set_match(
                row as usize,
                self.dets.score[col],
                self.dets.class_id[col],
                self.dets.source(col),
                time,
            );
        }
        let per_class = self.plan.per_class.is_some();
        let global_confirm_hits = self.plan.lifecycle.confirm_hits;
        for row in 0..self.tracks.len() {
            let matched = self.tracks.det_index()[row] >= 0;
            let confirm_hits = if per_class {
                self.plan.confirm_hits_for(self.tracks.class_id()[row])
            } else {
                global_confirm_hits
            };
            let state = match self.tracks.state()[row] {
                TrackState::Tentative if matched && self.tracks.hits()[row] < confirm_hits => {
                    TrackState::Tentative
                }
                _ if matched => TrackState::Confirmed,
                TrackState::Confirmed => TrackState::Lost,
                other => other,
            };
            self.tracks.state_mut()[row] = state;
        }
        self.tracks.remember();
        self.update_reentry(time, camera);
    }

    /// Fill `r_scale` for this frame's matches: 1.0, or scaled by each detection's
    /// score when the plan asks for it.
    fn fill_r_scale(&mut self) {
        if !self.plan.noise_by_score {
            self.r_scale.resize(self.rows.len(), 1.0);
            return;
        }
        let scale = self.plan.noise_score_scale;
        let floor = self.plan.noise_score_floor;
        self.r_scale.clear();
        for &col in &self.cols {
            let score = self.dets.score[col as usize];
            self.r_scale.push((scale * (1.0 - score)).max(floor));
        }
    }

    /// Update the camera pan speed and flag lost border tracks as away.
    fn update_reentry(&mut self, _time: f64, camera: Option<Affine>) {
        let Some(reentry) = self.plan.reentry else {
            return;
        };
        let dt = self.last_dt;
        let speed = if let Some(camera) = camera {
            self.pan_h.clear();
            for row in 0..self.tracks.len() {
                if self.tracks.det_index()[row] >= 0 {
                    let height = self.tracks.h().pos[row];
                    if height > 0.0 {
                        self.pan_h.push(height);
                    }
                }
            }
            if dt > 0.0 && !self.pan_h.is_empty() {
                let median = upper_median(&mut self.pan_h);
                let (dx, dy) = reentry.shift(&camera);
                dx.hypot(dy) / (median * dt)
            } else {
                0.0
            }
        } else {
            // The velocities of the tracks cannot replace the matrix: people who walk the
            // same way past a fixed camera look just like a pan.
            0.0
        };
        let dt = dt.min(1.0);
        let f = (-dt / reentry.tau_s).exp();
        self.pan = f * self.pan + (1.0 - f) * speed;
        let pan = self.pan;
        let oriented = self.plan.geometry == Geometry::Oriented;
        for row in 0..self.tracks.len() {
            if self.tracks.det_index()[row] >= 0 {
                self.tracks.away_mut()[row] = 0;
                continue;
            }
            if self.tracks.state()[row] != TrackState::Lost
                || self.tracks.away()[row] != 0
                || pan < reentry.min_pan
            {
                continue;
            }
            let cx = self.tracks.cx().pos[row];
            let cy = self.tracks.cy().pos[row];
            let w = self.tracks.w().pos[row];
            let h = self.tracks.h().pos[row];
            let bbox = if oriented {
                let angle = normalize_angle(
                    self.tracks
                        .angle()
                        .expect("oriented tracks have an angle")
                        .pos[row],
                );
                aabb_bounds(cx, cy, w, h, angle)
            } else {
                [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
            };
            if reentry.outside(bbox) {
                self.tracks.away_mut()[row] = 1;
            }
        }
    }

    /// Mix the embeddings of this frame's strong matches into the memories of their
    /// tracks. Weak detections never change a memory.
    fn remember(&mut self, memory: Memory, time: f64) {
        let strong = self.strong();
        let per_class = self.plan.per_class.is_some();
        for (&row, &col) in self.rows.iter().zip(&self.cols) {
            let col = col as usize;
            let score = self.dets.score[col];
            let strong = if per_class {
                self.strong_for(self.dets.class_id[col])
            } else {
                strong
            };
            if score <= strong || !self.selective.det_vectors.present[col] {
                continue;
            }
            let keep = memory.keep;
            let share = if memory.by_score {
                // At the strong level the old memory keeps all of its weight; at score
                // 1 it keeps `keep`. Above the strong level `1 - strong` is positive.
                keep + (1.0 - keep) * (1.0 - (score - strong) / (1.0 - strong))
            } else {
                keep
            };
            if self
                .tracks
                .mix_vector(row as usize, self.selective.det_vectors.row(col), share)
            {
                self.tracks.set_last_embedded(row as usize, time);
            }
        }
    }

    /// Remove unmatched tentative tracks and tracks unseen for too long.
    fn remove_unseen(&mut self, time: f64) {
        let plan = &self.plan;
        self.tracks.retain(|t, row| {
            t.det_index()[row] >= 0
                || (t.state()[row] == TrackState::Lost && {
                    let max = unseen_limit(plan, t, row);
                    max > 0.0 && time - t.last_seen()[row] <= max + TIME_MARGIN
                })
        });
    }

    /// Remove the tracks whose time ran out between the previous frame and this one, before
    /// anything can match them. Without this, the first frame after a gap would revive a
    /// track of any age, while empty frames during the gap would have removed it. At a
    /// steady frame rate this removes nothing: [`Self::remove_unseen`] comes first.
    fn remove_expired(&mut self, time: f64) {
        let Some(previous) = self.time else {
            return;
        };
        let plan = &self.plan;
        let expired = |t: &Tracks, row: usize| {
            let unseen = time - t.last_seen()[row];
            let max = unseen_limit(plan, t, row);
            if unseen <= max + TIME_MARGIN {
                return false;
            }
            let usual = usual_interval(t, row);
            if t.state()[row] == TrackState::Lost {
                // An empty frame one usual interval before this one would have removed it.
                // A lost track missed a frame, so an interval is at most the time since then.
                let lost = previous - t.last_seen()[row];
                let usual = usual.map_or(lost, |usual| usual.min(lost));
                return unseen - usual > max + TIME_MARGIN;
            }
            // It missed no frame, so only a stall of the stream ends it.
            usual.is_some_and(|usual| unseen > STALL_S && unseen > STALL_INTERVALS * usual)
        };
        if (0..self.tracks.len()).any(|row| expired(&self.tracks, row)) {
            self.tracks.retain(|t, row| !expired(t, row));
        }
    }

    fn start_tracks(&mut self, time: f64) {
        if self.plan.class_groups.is_some() {
            self.fill_track_keys();
        }
        if self.plan.track_aware {
            self.start_tracks_track_aware(time);
            return;
        }
        let per_class = self.plan.per_class.is_some();
        let above = self.new_track();
        let confirmed = self.plan.lifecycle.confirm_hits == 1;
        let mut none_lost = false;
        for i in 0..self.det_bits.len() {
            let bits = self.det_bits[i];
            let score = self.dets.score[i];
            let (threshold, confirmed) = if per_class {
                let class_id = self.dets.class_id[i];
                (
                    self.new_track_for(class_id),
                    self.plan.confirm_hits_for(class_id) == 1,
                )
            } else {
                (above, confirmed)
            };
            if bits != dets::STRONG || score <= threshold {
                continue;
            }
            self.start_one(i, time, confirmed, &mut none_lost);
        }
    }

    /// Track-Aware Initialization: candidates are considered from the highest score down,
    /// breaking ties by detection index, and one that overlaps a non-lost track is
    /// suppressed.
    fn start_tracks_track_aware(&mut self, time: f64) {
        let per_class = self.plan.per_class.is_some();
        let above = self.new_track();
        let max_iou = self.plan.lifecycle.new_track_max_iou;
        let confirmed = self.plan.lifecycle.confirm_hits == 1;
        self.start_candidates.clear();
        for i in 0..self.det_bits.len() {
            if self.det_bits[i] != dets::STRONG {
                continue;
            }
            let threshold = if per_class {
                self.new_track_for(self.dets.class_id[i])
            } else {
                above
            };
            if self.dets.score[i] > threshold {
                self.start_candidates.push(i as u32);
            }
        }
        let scores = &self.dets.score;
        self.start_candidates.sort_unstable_by(|&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then_with(|| a.cmp(&b))
        });
        let mut none_lost = false;
        let mut k = 0;
        while k < self.start_candidates.len() {
            let i = self.start_candidates[k] as usize;
            k += 1;
            let (max_iou, confirmed) = if per_class {
                let class_id = self.dets.class_id[i];
                (
                    self.plan.new_track_max_iou_for(class_id),
                    self.plan.confirm_hits_for(class_id) == 1,
                )
            } else {
                (max_iou, confirmed)
            };
            if self.overlaps_track(i, max_iou) {
                continue;
            }
            self.start_one(i, time, confirmed, &mut none_lost);
        }
    }

    /// Start a track from detection `i`, evicting the longest unseen lost track if full.
    fn start_one(&mut self, i: usize, time: f64, confirmed: bool, none_lost: &mut bool) {
        if self.tracks.len() == self.tracks.capacity() {
            // New tracks are never lost, so once none is left none appears.
            let oldest = (!*none_lost)
                .then(|| self.tracks.longest_unseen_lost())
                .flatten();
            let Some(oldest) = oldest else {
                *none_lost = true;
                self.stats.tracks_refused += 1;
                return;
            };
            self.tracks.remove(oldest);
            self.stats.tracks_evicted += 1;
            if self.plan.class_groups.is_some() {
                self.fill_track_keys();
            }
        }
        let row = match self.plan.geometry {
            Geometry::AxisAligned => {
                let b = &self.dets.boxes;
                self.tracks
                    .add(
                        [b.x1[i], b.y1[i], b.x2[i], b.y2[i]],
                        self.dets.score[i],
                        self.dets.class_id[i],
                        self.dets.source(i),
                        time,
                        self.plan.noise,
                    )
                    .expect("there is a free row")
            }
            Geometry::Oriented => {
                let b = &self.dets.oriented_boxes;
                self.tracks
                    .add_oriented(
                        [b.cx[i], b.cy[i], b.w[i], b.h[i], b.angle[i]],
                        self.dets.score[i],
                        self.dets.class_id[i],
                        self.dets.source(i),
                        time,
                        self.plan.noise,
                    )
                    .expect("there is a free row")
            }
        };
        // A new track takes the embedding of its detection.
        if self.selective.det_vectors.dim > 0 && self.selective.det_vectors.present[i] {
            self.tracks
                .set_vector(row, self.selective.det_vectors.row(i));
            self.tracks.set_last_embedded(row, time);
        }
        if confirmed {
            self.tracks.state_mut()[row] = TrackState::Confirmed;
        }
        if let Some(groups) = self.plan.class_groups.as_ref() {
            self.track_keys.push(groups.key(self.dets.class_id[i]));
        }
        self.stats.tracks_started += 1;
    }

    /// Whether detection `i` overlaps any non-lost track more than `max_iou`, using
    /// the track box after this frame's corrections.
    fn overlaps_track(&self, i: usize, max_iou: f32) -> bool {
        let det_class = self.dets.class_id[i];
        let grouped = self.plan.class_groups.is_some();
        let det_key = if grouped { self.det_keys[i] } else { 0 };
        let t = &self.tracks;
        let oriented = self.plan.geometry == Geometry::Oriented;
        let det_box_oriented = if oriented {
            let b = &self.dets.oriented_boxes;
            [b.cx[i], b.cy[i], b.w[i], b.h[i], b.angle[i]]
        } else {
            [0.0; 5]
        };
        let det_box = if oriented {
            [0.0; 4]
        } else {
            let b = &self.dets.boxes;
            [b.x1[i], b.y1[i], b.x2[i], b.y2[i]]
        };
        for row in 0..t.len() {
            if t.state()[row] == TrackState::Lost {
                continue;
            }
            if self.plan.same_class {
                let same = if grouped {
                    self.track_keys[row] == det_key
                } else {
                    t.class_id()[row] == det_class
                };
                if !same {
                    continue;
                }
            }
            let cx = t.cx().pos[row];
            let cy = t.cy().pos[row];
            let w = t.w().pos[row];
            let h = t.h().pos[row];
            let overlap = if oriented {
                let angle = t.angle().expect("oriented tracks have an angle").pos[row];
                oriented_iou([cx, cy, w, h, angle], det_box_oriented)
            } else {
                let track_box = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h];
                iou(track_box, det_box)
            };
            if overlap > max_iou {
                return true;
            }
        }
        false
    }

    fn write_output(&mut self, time: f64) {
        let t = &self.tracks;
        let wanted = states::CONFIRMED | self.options.include;
        self.shown.clear();
        self.shown.extend(
            (0..t.len() as u32).filter(|&i| wanted & (1 << t.state()[i as usize] as u8) != 0),
        );
        let shown = self.shown.iter().map(|&i| i as usize);

        let out = &mut self.out;
        out.clear();
        out.ids.extend(shown.clone().map(|i| t.id()[i]));
        let (cx, cy) = (&t.cx().pos, &t.cy().pos);
        let (w, h) = (&t.w().pos, &t.h().pos);
        match self.plan.geometry {
            Geometry::AxisAligned => {
                out.boxes.extend(shown.clone().map(|i| {
                    let (x1, x2) = edges(cx[i], w[i]);
                    let (y1, y2) = edges(cy[i], h[i]);
                    [x1, y1, x2, y2]
                }));
            }
            Geometry::Oriented => {
                let angle = &t.angle().expect("oriented tracks have an angle").pos;
                out.oriented_boxes.extend(
                    shown
                        .clone()
                        .map(|i| [cx[i], cy[i], w[i], h[i], normalize_angle(angle[i])]),
                );
            }
        }
        out.scores.extend(shown.clone().map(|i| t.score()[i]));
        out.class_ids.extend(shown.clone().map(|i| t.class_id()[i]));
        out.det_index
            .extend(shown.clone().map(|i| t.det_index()[i]));
        out.states.extend(shown.clone().map(|i| t.state()[i] as u8));
        out.age_s
            .extend(shown.clone().map(|i| (time - t.start_time()[i]) as f32));
        out.unseen_s
            .extend(shown.map(|i| (time - t.last_seen()[i]) as f32));
    }
}

/// Seconds the track in `row` may stay unseen once it is lost.
fn unseen_limit(plan: &Plan, t: &Tracks, row: usize) -> f64 {
    if t.away()[row] != 0 {
        return plan.reentry.map_or(0.0, |reentry| reentry.unseen_s);
    }
    let class = t.class_id()[row];
    match plan.edge {
        Some(edge) if edge.near(t.observation(row, 0).bbox) => plan.edge_unseen_for(class),
        _ => plan.max_unseen_for(class),
    }
}

/// Mean seconds between the matches of a track. None with one match.
fn usual_interval(t: &Tracks, row: usize) -> Option<f64> {
    let hits = t.hits()[row];
    (hits > 1).then(|| (t.last_seen()[row] - t.start_time()[row]) / f64::from(hits - 1))
}

/// The upper middle value of `values`, which is reordered.
fn upper_median(values: &mut [f32]) -> f32 {
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f32::total_cmp).1
}

/// Intersection over union of two boxes, 0 when they do not overlap.
fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let width = a[2].min(b[2]) - a[0].max(b[0]);
    let height = a[3].min(b[3]) - a[1].max(b[1]);
    if width <= 0.0 || height <= 0.0 {
        return 0.0;
    }
    let intersection = width * height;
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    intersection / (area_a + area_b - intersection)
}

/// Both edges of one side of a box, the second always above the first. Far from
/// the origin a narrow box can be thinner than the spacing of `f32`.
fn edges(center: f32, size: f32) -> (f32, f32) {
    let (low, high) = (center - 0.5 * size, center + 0.5 * size);
    // This adds one or two steps of `f32`. It would not at `low == 0`, but there
    // the smallest size of a track is far above the spacing.
    let next = low + low.abs() * f32::EPSILON;
    (low, if high > low { high } else { next })
}

// `&` rather than `&&` here and below, so that the loops vectorise.
#[allow(clippy::needless_bitwise_bool)]
fn all_equal(values: &[i32], to: i32) -> bool {
    values.iter().fold(true, |all, &v| all & (v == to))
}

/// Whether every track is [`usable`], tested a whole array at a time.
#[allow(clippy::needless_bitwise_bool)]
fn all_usable(tracks: &Tracks, boxes: &Boxes) -> bool {
    let within =
        |values: &[f32], limit: f32| values.iter().fold(true, |all, &v| all & (v.abs() <= limit));
    // A position or size that is not finite shows in the box.
    [&boxes.x1, &boxes.y1, &boxes.x2, &boxes.y2]
        .iter()
        .all(|edge| within(edge, LARGEST_COORDINATE))
        && [tracks.cx(), tracks.cy(), tracks.w(), tracks.h()]
            .iter()
            .all(|c| {
                [&c.vel, &c.p_pp, &c.p_pv, &c.p_vv]
                    .iter()
                    .all(|v| within(v, f32::MAX))
            })
}

/// Whether every oriented track is usable, tested a whole array at a time.
#[allow(clippy::needless_bitwise_bool)]
fn all_usable_oriented(tracks: &Tracks, boxes: &OrientedBoxes) -> bool {
    let within =
        |values: &[f32], limit: f32| values.iter().fold(true, |all, &v| all & (v.abs() <= limit));
    let coords = [
        tracks.cx(),
        tracks.cy(),
        tracks.w(),
        tracks.h(),
        tracks.angle().expect("oriented tracks have an angle"),
    ];
    [&boxes.x1, &boxes.y1, &boxes.x2, &boxes.y2]
        .iter()
        .all(|edge| within(edge, LARGEST_COORDINATE))
        && coords.iter().all(|c| {
            [&c.pos, &c.vel, &c.p_pp, &c.p_pv, &c.p_vv]
                .iter()
                .all(|v| within(v, f32::MAX))
        })
}

/// An oriented predicted track is kept only if its filter is finite and its box is
/// within the range that detections may have.
fn usable_oriented(t: &Tracks, row: usize) -> bool {
    let coords = [
        t.cx(),
        t.cy(),
        t.w(),
        t.h(),
        t.angle().expect("oriented tracks have an angle"),
    ];
    let finite = coords.iter().all(|c| {
        [&c.pos, &c.vel, &c.p_pp, &c.p_pv, &c.p_vv]
            .iter()
            .all(|v| v[row].is_finite())
    });
    let [cx, cy, w, h] = [t.cx(), t.cy(), t.w(), t.h()].map(|c| c.pos[row]);
    let angle = normalize_angle(t.angle().expect("oriented tracks have an angle").pos[row]);
    let bounds = aabb_bounds(cx, cy, w, h, angle);
    let near = |edge: f32| edge.abs() <= LARGEST_COORDINATE;
    finite && bounds.iter().all(|&edge| near(edge))
}

/// A predicted track is kept only if its filter is finite and its box is within
/// the range that detections may have.
fn usable(t: &Tracks, row: usize) -> bool {
    let coords = [t.cx(), t.cy(), t.w(), t.h()];
    let finite = coords.iter().all(|c| {
        [&c.vel, &c.p_pp, &c.p_pv, &c.p_vv]
            .iter()
            .all(|v| v[row].is_finite())
    });
    let near = |center: f32, size: f32| {
        [center - 0.5 * size, center + 0.5 * size]
            .iter()
            .all(|edge| edge.abs() <= LARGEST_COORDINATE)
    };
    let [cx, cy, w, h] = coords.map(|c| c.pos[row]);
    finite && near(cx, w) && near(cy, h)
}
