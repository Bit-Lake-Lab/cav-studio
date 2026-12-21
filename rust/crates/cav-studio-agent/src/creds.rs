//! The agent's credentials (`<data-dir>/credentials.json`, mode 0600).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Credentials {
    pub server: String,
    pub node_id: String,
    pub token: String,
    pub heartbeat_secs: u32,
    pub name: String,
}

pub fn path(data_dir: &Path) -> PathBuf {
    data_dir.join("credentials.json")
}

pub fn load(data_dir: &Path) -> anyhow::Result<Option<Credentials>> {
    match std::fs::read(path(data_dir)) {
        Ok(b) => Ok(Some(serde_json::from_slice(&b)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn save(data_dir: &Path, c: &Credentials) -> anyhow::Result<()> {
    crate::util::write_private(&path(data_dir), &serde_json::to_vec_pretty(c)?)?;
    Ok(())
}

pub fn delete(data_dir: &Path) {
    let _ = std::fs::remove_file(path(data_dir));
}
