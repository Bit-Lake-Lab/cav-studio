//! The native training engine of CavStudio. See docs/ARCHITECTURE.md § Engine.
//!
//! Everything a run needs lives here: datasets and their versions
//! ([`data`]), the tokenizers ([`tokenizer`], with the v1 word vocabulary in
//! [`vocab`]), weights ([`model`]), the inner
//! steps a member takes in a round ([`train`]), the outer step of the control
//! ([`outer`]), evaluation ([`eval`]), inference ([`infer`]), the static
//! analysis of an architecture ([`analyze`]), the built-in templates
//! ([`templates`]), the shard file of the PyTorch worker ([`shard`]),
//! calibration ([`calib`]) and the inner learning-rate schedule
//! ([`schedule`]). Texts shown to people come in English or Spanish
//! ([`Lang`]).
//!
//! The engine runs on the CPU with `candle`. It is deterministic: the same
//! inputs give the same bits on the same machine and thread count.

pub mod aggregate;
pub mod analyze;
pub mod calib;
pub mod data;
pub mod eval;
pub mod infer;
pub mod lang;
pub mod model;
pub mod outer;
pub mod pretrained;
pub mod schedule;
pub mod shard;
pub mod templates;
pub mod tokenizer;
pub mod train;
pub mod vocab;

mod net;
mod plan;
mod rnd;
mod sgns;
mod tensors;

pub use cav_studio_proto as proto;
pub use lang::Lang;
pub use tokenizer::Tokenizer;

/// Errors of the engine.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The inputs cannot be used (bad spec, wrong dataset kind, shapes that
    /// do not match, a loss that diverged…). The message is meant for a user.
    #[error("{0}")]
    Invalid(String),
    /// `on_step` returned `false`.
    #[error("aborted")]
    Aborted,
    #[error("tensor error: {0}")]
    Tensor(#[from] candle_core::Error),
    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn invalid(msg: impl Into<String>) -> Error {
    Error::Invalid(msg.into())
}
