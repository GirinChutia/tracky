//! The frame loop and the life cycle of tracks.

use tracky_core::boxes::Boxes;
use tracky_core::tracks::{TrackState, Tracks};

use crate::error::Error;
use crate::input::{Detections, LARGEST_COORDINATE};
use crate::plan::{Plan, dets, states};
use crate::stage::{Matcher, Sides};

/// Absorbs the rounding of frame times in `f64`, in seconds.
const TIME_MARGIN: f64 = 1e-6;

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
}

/// The tracks reported for one frame, one entry per field, in id order.
#[derive(Debug, Default)]
pub struct Output {
    /// Track ids, from 1.
    pub ids: Vec<i64>,
    /// Filtered boxes `[x1, y1, x2, y2]` in pixels.
    pub boxes: Vec<[f32; 4]>,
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
        self.scores.clear();
        self.class_ids.clear();
        self.det_index.clear();
        self.states.clear();
        self.age_s.clear();
        self.unseen_s.clear();
    }
}

/// One tracker: a plan, its tracks and its buffers.
pub struct Engine {
    plan: Plan,
    options: Options,
    tracks: Tracks,
    /// Time of the latest tracked frame.
    time: Option<f64>,
    stats: Stats,
    dets: Detections,
    matcher: Matcher,
    /// Predicted box of each track.
    boxes: Boxes,
    /// State bit of each track that no stage has matched yet, else 0.
    track_bits: Vec<u8>,
    /// Kind bit of each detection that is still unused, else 0.
    det_bits: Vec<u8>,
    rows: Vec<u32>,
    cols: Vec<u32>,
    r_scale: Vec<f32>,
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
}

impl<'a> Frame<'a> {
    /// Number of valid detections.
    #[must_use]
    pub fn detections(&self) -> usize {
        self.engine.dets.len()
    }

    /// Track the frame and return what it reports.
    #[allow(clippy::must_use_candidate)] // Tracking is the point.
    pub fn run(self) -> &'a Output {
        self.engine.step(self.time);
        &self.engine.out
    }
}

impl Engine {
    /// A new engine without tracks. Allocates room for `max_tracks`.
    ///
    /// # Errors
    ///
    /// [`Error::Include`] if `options.include` asks for other states.
    pub fn new(plan: Plan, options: Options) -> Result<Self, Error> {
        if options.include & !(states::TENTATIVE | states::LOST) != 0 {
            return Err(Error::Include {
                bits: options.include,
            });
        }
        let tracks = Tracks::new(plan.lifecycle.max_tracks);
        Ok(Self {
            plan,
            options,
            tracks,
            time: None,
            stats: Stats::default(),
            dets: Detections::default(),
            matcher: Matcher::default(),
            boxes: Boxes::default(),
            track_bits: Vec::new(),
            det_bits: Vec::new(),
            rows: Vec::new(),
            cols: Vec::new(),
            r_scale: Vec::new(),
            shown: Vec::new(),
            out: Output::default(),
        })
    }

    /// The live tracks.
    #[must_use]
    pub fn tracks(&self) -> &Tracks {
        &self.tracks
    }

    /// Counts since the engine was made.
    #[must_use]
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Remove all tracks and forget the time, for a new video. Ids and stats
    /// continue.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.time = None;
    }

    /// Check a frame and copy it in. `rows` holds
    /// `x1, y1, x2, y2, score, class_id` for each detection, and `time` is in
    /// seconds. `None` means the frame is skipped for its time; the skip is
    /// counted and nothing else changes.
    ///
    /// # Errors
    ///
    /// A rejected frame changes nothing. The time is checked before the
    /// detections.
    pub fn load(&mut self, rows: &[f32], time: f64) -> Result<Option<Frame<'_>>, Error> {
        if rows.len() % 6 != 0 {
            return Err(Error::Shape { values: rows.len() });
        }
        if !time.is_finite() {
            return Err(Error::TimeNotFinite { time });
        }
        if let Some(previous) = self.time.filter(|&previous| time <= previous) {
            if self.options.skip_bad_time {
                self.stats.skipped_frames += 1;
                return Ok(None);
            }
            return Err(Error::TimeNotAfter { time, previous });
        }
        self.dets.read(rows, self.options.drop_invalid)?;
        Ok(Some(Frame { engine: self, time }))
    }

    /// [`Engine::load`] and [`Frame::run`]. A skipped frame gives empty output.
    ///
    /// # Errors
    ///
    /// As [`Engine::load`].
    pub fn update(&mut self, rows: &[f32], time: f64) -> Result<&Output, Error> {
        if let Some(frame) = self.load(rows, time)? {
            frame.run();
        } else {
            self.out.clear();
        }
        Ok(&self.out)
    }

    fn step(&mut self, time: f64) {
        self.stats.frames += 1;
        self.stats.invalid_boxes += self.dets.dropped as u64;
        self.predict(time);
        self.time = Some(time);
        self.split_detections();
        self.match_stages();
        self.apply_matches(time);
        self.remove_unseen(time);
        self.start_tracks(time);
        self.write_output(time);
    }

    /// Move every track to `time` and drop those that stopped being usable.
    fn predict(&mut self, time: f64) {
        if let Some(previous) = self.time {
            // An enormous gap must not become infinite.
            let dt = ((time - previous) as f32).min(f32::MAX);
            self.tracks.predict(dt, self.plan.noise);
        }
        self.tracks.write_boxes(&mut self.boxes);
        if self.time.is_some() && !all_usable(&self.tracks, &self.boxes) {
            self.tracks.retain(usable);
            self.tracks.write_boxes(&mut self.boxes);
        }
        self.tracks.det_index_mut().fill(-1);
    }

    fn split_detections(&mut self) {
        let scores = self.plan.scores;
        self.det_bits.clear();
        self.det_bits.extend(self.dets.score.iter().map(|&s| {
            if s > scores.strong {
                dets::STRONG
            } else if s > scores.weak {
                dets::WEAK
            } else {
                0
            }
        }));
        let ignored: usize = self.det_bits.iter().map(|&b| usize::from(b == 0)).sum();
        self.stats.ignored_boxes += ignored as u64;
    }

    fn match_stages(&mut self) {
        self.track_bits.clear();
        self.track_bits
            .extend(self.tracks.state().iter().map(|&s| 1 << s as u8));
        self.rows.clear();
        self.cols.clear();

        // Classes are only compared if some pair could differ.
        let check_class = self.plan.same_class
            && self.dets.class_id.first().is_some_and(|&first| {
                !(all_equal(&self.dets.class_id, first) && all_equal(self.tracks.class_id(), first))
            });
        let sides = Sides {
            track_boxes: self.boxes.as_ref(),
            track_class: self.tracks.class_id(),
            det_boxes: self.dets.boxes.as_ref(),
            det_score: &self.dets.score,
            det_class: &self.dets.class_id,
            check_class,
        };
        for stage in &self.plan.stages {
            self.matcher.run(
                stage,
                sides,
                &mut self.track_bits,
                &mut self.det_bits,
                &mut self.rows,
                &mut self.cols,
            );
        }
    }

    /// Correct the matched tracks and move every track to its new state.
    fn apply_matches(&mut self, time: f64) {
        self.r_scale.resize(self.rows.len(), 1.0);
        self.tracks.correct(
            &self.rows,
            self.dets.boxes.as_ref(),
            &self.cols,
            &self.r_scale,
            self.plan.noise,
        );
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
        let confirm_hits = self.plan.lifecycle.confirm_hits;
        for row in 0..self.tracks.len() {
            let matched = self.tracks.det_index()[row] >= 0;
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
    }

    /// Remove unmatched tentative tracks and tracks unseen for too long.
    fn remove_unseen(&mut self, time: f64) {
        let max = self.plan.lifecycle.max_unseen_s;
        self.tracks.retain(|t, row| {
            t.det_index()[row] >= 0
                || (t.state()[row] == TrackState::Lost
                    && max > 0.0
                    && time - t.last_seen()[row] <= max + TIME_MARGIN)
        });
    }

    fn start_tracks(&mut self, time: f64) {
        let above = self.plan.scores.new_track;
        let mut none_lost = false;
        for (i, &bits) in self.det_bits.iter().enumerate() {
            let score = self.dets.score[i];
            if bits != dets::STRONG || score <= above {
                continue;
            }
            if self.tracks.len() == self.tracks.capacity() {
                // New tracks are never lost, so once none is left none appears.
                let oldest = (!none_lost)
                    .then(|| self.tracks.longest_unseen_lost())
                    .flatten();
                let Some(oldest) = oldest else {
                    none_lost = true;
                    self.stats.tracks_refused += 1;
                    continue;
                };
                self.tracks.remove(oldest);
                self.stats.tracks_evicted += 1;
            }
            let b = &self.dets.boxes;
            let row = self
                .tracks
                .add(
                    [b.x1[i], b.y1[i], b.x2[i], b.y2[i]],
                    score,
                    self.dets.class_id[i],
                    self.dets.source(i),
                    time,
                    self.plan.noise,
                )
                .expect("there is a free row");
            if self.plan.lifecycle.confirm_hits == 1 {
                self.tracks.state_mut()[row] = TrackState::Confirmed;
            }
            self.stats.tracks_started += 1;
        }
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
        out.boxes.extend(shown.clone().map(|i| {
            let (x1, x2) = edges(cx[i], w[i]);
            let (y1, y2) = edges(cy[i], h[i]);
            [x1, y1, x2, y2]
        }));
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
