//! Datasets and their versions ("permutations").

use std::collections::BTreeMap;
use std::sync::Arc;

use cav_studio_proto::{
    CreateDataset, CreateVersion, Dataset, DatasetPreview, DatasetSource, DatasetVersion,
    PreviewRecord,
};

use crate::engine::Materialized;
use crate::error::{ApiErr, ApiResult};
use crate::state::{App, LoadedDataset};
use crate::util::{new_id, now_ms, write_atomic};

/// Held-out share of a dataset's first version.
pub const DEFAULT_HOLDOUT: f64 = 0.1;
/// Seed of the first version's held-out split when the source has none.
const DEFAULT_SPLIT_SEED: u64 = 0x5EED;
const MAX_SYNTHETIC_RECORDS: u32 = 2_000_000;

/// A dataset version's content, from the cache or the data dir.
pub fn load(app: &App, vid: &str) -> ApiResult<Arc<LoadedDataset>> {
    if let Some(d) = app
        .datasets
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(vid)
    {
        return Ok(d.clone());
    }
    let (_, kind) = app
        .lock()
        .store
        .find_version(vid)?
        .ok_or_else(|| ApiErr::not_found(format!("dataset version {vid}")))?;
    let jsonl = std::fs::read(app.paths.dataset(vid))?;
    let categories: BTreeMap<String, String> = match std::fs::read(app.paths.categories(vid)) {
        Ok(b) => serde_json::from_slice(&b)?,
        Err(_) => BTreeMap::new(),
    };
    let loaded = Arc::new(LoadedDataset {
        id: vid.to_string(),
        kind,
        jsonl,
        categories,
    });
    let mut cache = app.datasets.lock().unwrap_or_else(|p| p.into_inner());
    if cache.len() >= 16 {
        cache.clear();
    }
    cache.insert(vid.to_string(), loaded.clone());
    Ok(loaded)
}

fn save_blobs(app: &App, m: &Materialized) -> ApiResult<()> {
    let path = app.paths.dataset(&m.version_id);
    if !path.exists() {
        write_atomic(&path, &m.jsonl)?;
    }
    if !m.categories.is_empty() {
        write_atomic(
            &app.paths.categories(&m.version_id),
            &serde_json::to_vec(&m.categories)?,
        )?;
    }
    Ok(())
}

/// A dataset with its version summary (`versions` in creation order).
pub fn dataset_of(
    id: String,
    name: String,
    kind: cav_studio_proto::DatasetKind,
    created_at: i64,
    versions: &[DatasetVersion],
) -> Dataset {
    Dataset {
        id,
        name,
        kind,
        created_at,
        version_count: versions.len() as u32,
        latest: versions.last().cloned(),
        first: versions.first().cloned(),
    }
}

pub fn get(app: &App, id: &str) -> ApiResult<Dataset> {
    Ok(get_with_versions(app, id)?.0)
}

pub fn get_with_versions(app: &App, id: &str) -> ApiResult<(Dataset, Vec<DatasetVersion>)> {
    let g = app.lock();
    let (id, name, kind, created_at) = g
        .store
        .get_dataset(id)?
        .ok_or_else(|| ApiErr::not_found(format!("dataset {id}")))?;
    let versions = g.store.versions_of(&id)?;
    Ok((dataset_of(id, name, kind, created_at, &versions), versions))
}

pub fn list(app: &App) -> ApiResult<Vec<Dataset>> {
    let g = app.lock();
    let mut out = Vec::new();
    for (id, name, kind, created_at) in g.store.list_datasets()? {
        let versions = g.store.versions_of(&id)?;
        out.push(dataset_of(id, name, kind, created_at, &versions));
    }
    Ok(out)
}

pub async fn create(app: &Arc<App>, req: CreateDataset) -> ApiResult<Dataset> {
    let name = req.name.trim().to_string();
    if name.is_empty() {
        return Err(ApiErr::invalid("the dataset needs a name"));
    }
    let seed = match &req.source {
        DatasetSource::Synthetic { records, seed, .. } => {
            if *records == 0 || *records > MAX_SYNTHETIC_RECORDS {
                return Err(ApiErr::invalid(format!(
                    "records must be between 1 and {MAX_SYNTHETIC_RECORDS}"
                )));
            }
            *seed
        }
        _ => DEFAULT_SPLIT_SEED,
    };
    let engine = app.engine.clone();
    let (kind, source) = (req.kind, req.source.clone());
    let m = tokio::task::spawn_blocking(move || {
        engine.dataset_from_source(kind, &source, DEFAULT_HOLDOUT, seed)
    })
    .await?
    .map_err(|e| ApiErr::invalid(e.0))?;
    save_blobs(app, &m)?;
    let now = now_ms();
    let id = new_id("ds");
    let version = DatasetVersion {
        id: m.version_id.clone(),
        dataset_id: id.clone(),
        parent: None,
        label: "v1".into(),
        ops: vec![],
        stats: m.stats.clone(),
        holdout_fraction: DEFAULT_HOLDOUT,
        has_categories: !m.categories.is_empty(),
        created_at: now,
    };
    app.lock().store.transaction(|s| {
        s.insert_dataset(&id, &name, req.kind, now)?;
        s.insert_version(&version)
    })?;
    tracing::info!(dataset = %id, version = %version.id, records = version.stats.records, "dataset created");
    Ok(dataset_of(
        id,
        name,
        req.kind,
        now,
        std::slice::from_ref(&version),
    ))
}

pub async fn create_version(
    app: &Arc<App>,
    id: &str,
    req: CreateVersion,
) -> ApiResult<DatasetVersion> {
    let (ds, versions) = get_with_versions(app, id)?;
    let parent = versions
        .iter()
        .find(|v| v.id == req.from)
        .cloned()
        .ok_or_else(|| ApiErr::not_found(format!("version {} of dataset {id}", req.from)))?;
    let base = load(app, &parent.id)?;
    let engine = app.engine.clone();
    let ops = req.ops.clone();
    let m = tokio::task::spawn_blocking(move || engine.dataset_apply(&base.view(), &ops))
        .await?
        .map_err(|e| ApiErr::invalid(e.0))?;
    if let Some(existing) = versions.iter().find(|v| v.id == m.version_id) {
        return Ok(existing.clone());
    }
    save_blobs(app, &m)?;
    let holdout_fraction = req
        .ops
        .iter()
        .rev()
        .find_map(|op| match op {
            cav_studio_proto::DatasetOp::Holdout { fraction, .. } => Some(*fraction),
            _ => None,
        })
        .unwrap_or(parent.holdout_fraction);
    let label = req
        .label
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .unwrap_or_else(|| format!("v{}", versions.len() + 1));
    let version = DatasetVersion {
        id: m.version_id.clone(),
        dataset_id: ds.id.clone(),
        parent: Some(parent.id.clone()),
        label,
        ops: req.ops,
        stats: m.stats.clone(),
        holdout_fraction,
        has_categories: !m.categories.is_empty(),
        created_at: now_ms(),
    };
    app.lock().store.insert_version(&version)?;
    Ok(version)
}

pub fn preview(app: &App, id: &str, vid: &str, limit: u32) -> ApiResult<DatasetPreview> {
    let (_, versions) = get_with_versions(app, id)?;
    if !versions.iter().any(|v| v.id == vid) {
        return Err(ApiErr::not_found(format!("version {vid} of dataset {id}")));
    }
    let data = load(app, vid)?;
    let text = std::str::from_utf8(&data.jsonl).map_err(|e| ApiErr::internal(e.to_string()))?;
    let mut records = Vec::new();
    for (index, line) in text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(limit.clamp(1, 1000) as usize)
        .enumerate()
    {
        let v: serde_json::Value = serde_json::from_str(line)?;
        records.push(PreviewRecord {
            index: index as u64,
            record: v.get("r").cloned().unwrap_or(serde_json::Value::Null),
            holdout: v.get("h").and_then(|h| h.as_bool()).unwrap_or(false),
        });
    }
    let categories = data
        .categories
        .iter()
        .take(50)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Ok(DatasetPreview {
        version: vid.to_string(),
        records,
        next_cursor: None,
        total: None,
        categories,
    })
}

pub fn delete(app: &App, id: &str) -> ApiResult<()> {
    let (_, versions) = get_with_versions(app, id)?;
    let mut g = app.lock();
    // Finished runs still evaluate and answer inference on their data.
    let referenced = g
        .runs
        .values()
        .any(|r| versions.iter().any(|v| v.id == r.run.dataset_version));
    if referenced {
        return Err(ApiErr::conflict(
            "a run uses this dataset; delete the run first",
        ));
    }
    g.store.transaction(|s| s.delete_dataset(id))?;
    for v in &versions {
        if g.store.version_refs(&v.id)? == 0 {
            let _ = std::fs::remove_file(app.paths.dataset(&v.id));
            let _ = std::fs::remove_file(app.paths.categories(&v.id));
            app.datasets
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&v.id);
        }
    }
    Ok(())
}
