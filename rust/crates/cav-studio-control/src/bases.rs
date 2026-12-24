//! Pretrained bases: models imported from a folder in Hugging Face format,
//! which runs can start from. They live in files only (`paths.rs`): a base is
//! there when its `base.json` is, which is written last.

use std::path::Path;
use std::sync::Arc;

use cav_studio_proto::{BaseSource, CreateBase, PretrainedBase};

use crate::api::MAX_RESULT_BYTES;
use crate::error::{ApiErr, ApiResult};
use crate::state::App;
use crate::util::{new_id, now_ms, write_atomic};

/// Ids are `ba_` and letters or digits: nothing else becomes a path.
fn valid_id(id: &str) -> bool {
    id.strip_prefix("ba_")
        .is_some_and(|r| !r.is_empty() && r.chars().all(|c| c.is_ascii_alphanumeric()))
}

pub fn get(app: &App, id: &str) -> ApiResult<PretrainedBase> {
    let missing = || ApiErr::not_found(format!("base {id}"));
    if !valid_id(id) {
        return Err(missing());
    }
    let bytes = std::fs::read(app.paths.base(id)).map_err(|_| missing())?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// Every base, in no order. One whose file cannot be read is left out.
pub fn all(app: &App) -> Vec<PretrainedBase> {
    let Ok(dir) = std::fs::read_dir(app.paths.bases_dir()) else {
        return Vec::new();
    };
    dir.filter_map(|e| get(app, e.ok()?.file_name().to_str()?).ok())
        .collect()
}

pub async fn create(app: &Arc<App>, req: CreateBase) -> ApiResult<PretrainedBase> {
    let name = req.name.trim().to_string();
    if name.is_empty() {
        return Err(ApiErr::invalid("the base needs a name"));
    }
    let app = app.clone();
    tokio::task::spawn_blocking(move || {
        let BaseSource::Path { path } = &req.source;
        let dir = Path::new(path);
        if !dir.is_absolute() || !dir.is_dir() {
            return Err(ApiErr::invalid(format!(
                "{path:?} is not the absolute path of a folder on the control's machine"
            )));
        }
        let m = app
            .engine
            .import_base(dir, &name)
            .map_err(|e| ApiErr::invalid(e.0))?;
        if m.weights.len() > MAX_RESULT_BYTES {
            return Err(ApiErr::invalid(format!(
                "the model takes {} MB; the largest that can be trained takes {} MB",
                m.weights.len() >> 20,
                MAX_RESULT_BYTES >> 20
            )));
        }
        let base = PretrainedBase {
            id: new_id("ba"),
            name,
            created_at: now_ms(),
            source: req.source,
            model_type: m.model_type,
            specs: m.specs,
            vocab_size: m.vocab_size,
            params: m.params,
            max_len: m.max_len,
            bytes: m.weights.len() as u64,
            labels: m.labels,
        };
        let write = || -> ApiResult<()> {
            write_atomic(&app.paths.base_weights(&base.id), &m.weights)?;
            write_atomic(&app.paths.base_vocab(&base.id), &m.vocab)?;
            write_atomic(&app.paths.base(&base.id), &serde_json::to_vec(&base)?)?;
            Ok(())
        };
        if let Err(e) = write() {
            let _ = std::fs::remove_dir_all(app.paths.base_dir(&base.id));
            return Err(e);
        }
        tracing::info!(base = %base.id, model_type = %base.model_type, params = base.params, "base imported");
        Ok(base)
    })
    .await?
}

/// Runs already started from it keep their own copy of what they need.
pub fn delete(app: &App, id: &str) -> ApiResult<()> {
    get(app, id)?;
    // First the file that makes it a base.
    std::fs::remove_file(app.paths.base(id))?;
    let _ = std::fs::remove_dir_all(app.paths.base_dir(id));
    Ok(())
}
