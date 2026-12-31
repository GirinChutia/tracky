//! The tracking engine of tracky.
//!
//! [`presets::tracky`] is the ready-made [`Spec`] of the default tracker.
//!
//! A [`Plan`] is built once from a [`Spec`]: it checks every value and resolves
//! what can be resolved before the first frame. An [`Engine`] owns a plan, the
//! tracks and all buffers, and runs one frame at a time:
//!
//! predict, split detections by score, match stage by stage, correct, apply the
//! life cycle, start new tracks, write the output.
//!
//! What a plan does not ask for costs nothing per frame: past observations are
//! only stored if something reads them, and levels only follow the number of
//! objects if they have a step.
//!
//! A frame is taken in two steps. [`Engine::load`] checks the input and copies
//! it into the engine; a rejected input changes nothing. [`Frame::run`] then
//! tracks it. Splitting them lets a caller release its hold on the input
//! before the work starts. [`Engine::update`] does both.
//!
//! After warm-up nothing allocates, unless a frame is larger than any before it.

mod camera;
mod custom;
mod engine;
mod error;
mod input;
mod plan;
mod pool;
pub mod presets;
mod stage;

pub use camera::CameraInput;
pub use custom::{CustomDetections, CustomDets, CustomFactor, CustomPairs, CustomTracks};
pub use engine::{Embedder, Engine, Frame, Options, Output, ReconfigurePlan, Stats};
pub use error::Error;
pub use input::EmbeddingInput;
pub use plan::{
    AppearanceBonus, AppearanceFloor, ClassOverride, Confidence, ConstantVelocity, Direction,
    Geometry, Lifecycle, Mahalanobis, Memory, Motion, Plan, ScoreLevels, Shape, Spec, Stage, Term,
    dets, states,
};
pub use pool::{StreamPool, Ticket};
pub use tracky_core::boxes::{BoxesRef, OrientedBoxesRef};
pub use tracky_core::state::{Reader, StateError, Writer};
