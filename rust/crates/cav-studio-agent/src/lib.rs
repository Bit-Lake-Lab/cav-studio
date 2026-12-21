//! CavStudio node agent: joins a control plane with an enrollment code,
//! measures itself, heartbeats, claims work units and trains them.
//! See docs/ARCHITECTURE.md § Agent.

pub mod agent;
pub mod client;
pub mod creds;
pub mod setup;
pub mod shard_export;
pub mod sys;
pub mod torch;
pub mod toy;
pub mod trainer;
pub mod trainer_real;
pub mod util;

pub use agent::{Agent, Exit, JoinOptions, join, leave, status};
pub use trainer::{Trainer, default_trainer, trainer_for};
