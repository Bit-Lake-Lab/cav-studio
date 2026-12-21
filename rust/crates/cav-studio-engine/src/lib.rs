//! The native training engine of CavStudio. See docs/ARCHITECTURE.md § Engine.
//!
//! Datasets and their versions ([`data`]), the vocabulary ([`vocab`]),
//! weights ([`model`]), the static analysis of an architecture
//! ([`analyze`]) and the built-in templates ([`templates`]).
//!
//! The engine runs on the CPU with `candle`. It is deterministic: the same
//! inputs give the same bits on the same machine and thread count.

pub mod analyze;
pub mod data;
pub mod model;
pub mod templates;
pub mod vocab;

mod rnd;
mod tensors;

pub use cav_studio_proto as proto;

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
