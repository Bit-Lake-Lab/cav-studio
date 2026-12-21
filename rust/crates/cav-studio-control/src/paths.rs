//! Layout of the control's data dir.
//!
//! ```text
//! control.db                      SQLite store
//! admin.token                     admin bearer token (0600)
//! secret.key                      key of the token and code hashes (0600)
//! datasets/<vid>.jsonl            dataset version, agent wire format
//! datasets/<vid>.idx             offset of every 128th record (preview pages)
//! datasets/<vid>.categories.json  word → group (synthetic data)
//! runs/<id>/vocab.json            the run's vocabulary
//! runs/<id>/rounds/<r>.safetensors  global weights after round r (0 = initial)
//! runs/<id>/outer.safetensors     outer optimizer state after the last round
//! runs/<id>/work/<work>.safetensors  uploaded results of the open round
//! ```

use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Paths {
    pub root: PathBuf,
}

impl Paths {
    pub fn new(root: &Path) -> Paths {
        Paths {
            root: root.to_path_buf(),
        }
    }
    pub fn db(&self) -> PathBuf {
        self.root.join("control.db")
    }
    pub fn admin_token(&self) -> PathBuf {
        self.root.join("admin.token")
    }
    pub fn secret_key(&self) -> PathBuf {
        self.root.join("secret.key")
    }
    pub fn dataset(&self, vid: &str) -> PathBuf {
        self.root.join("datasets").join(format!("{vid}.jsonl"))
    }
    pub fn dataset_index(&self, vid: &str) -> PathBuf {
        self.root.join("datasets").join(format!("{vid}.idx"))
    }
    pub fn categories(&self, vid: &str) -> PathBuf {
        self.root
            .join("datasets")
            .join(format!("{vid}.categories.json"))
    }
    pub fn run_dir(&self, run: &str) -> PathBuf {
        self.root.join("runs").join(run)
    }
    pub fn vocab(&self, run: &str) -> PathBuf {
        self.run_dir(run).join("vocab.json")
    }
    pub fn checkpoint(&self, run: &str, round: u32) -> PathBuf {
        self.run_dir(run)
            .join("rounds")
            .join(format!("{round}.safetensors"))
    }
    pub fn outer(&self, run: &str) -> PathBuf {
        self.run_dir(run).join("outer.safetensors")
    }
    pub fn work_dir(&self, run: &str) -> PathBuf {
        self.run_dir(run).join("work")
    }
    pub fn work_result(&self, run: &str, work: &str) -> PathBuf {
        self.work_dir(run).join(format!("{work}.safetensors"))
    }
}
