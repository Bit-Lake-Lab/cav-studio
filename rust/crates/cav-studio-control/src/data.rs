//! Datasets and their versions ("permutations"), `path` sources and the
//! paged preview of a version's records.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use cav_studio_proto::{
    CreateDataset, CreateVersion, Dataset, DatasetPreview, DatasetSource, DatasetVersion,
    PreviewRecord, SourceFile,
};
use serde_json::{Value, json};

use crate::engine::Materialized;
use crate::error::{ApiErr, ApiResult};
use crate::state::{App, Counts, LoadedDataset};
use crate::store;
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
    let (_, _, kind) = app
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
    let index = app.paths.dataset_index(&m.version_id);
    if !index.exists() {
        write_atomic(&index, &build_index(&m.jsonl[..])?)?;
    }
    if !m.categories.is_empty() {
        write_atomic(
            &app.paths.categories(&m.version_id),
            &serde_json::to_vec(&m.categories)?,
        )?;
    }
    Ok(())
}

pub fn get(app: &App, id: &str) -> ApiResult<Dataset> {
    let conn = app.read();
    let row =
        store::get_dataset(&conn, id)?.ok_or_else(|| ApiErr::not_found(format!("dataset {id}")))?;
    crate::lists::dataset_of(&conn, row)
}

pub fn get_version(app: &App, id: &str, vid: &str) -> ApiResult<DatasetVersion> {
    store::get_version(&app.read(), id, vid)?
        .ok_or_else(|| ApiErr::not_found(format!("version {vid} of dataset {id}")))
}

// ───────────────────────────── path sources ─────────────────────────────

const PATH_EXTENSIONS: &[&str] = &["txt", "md", "jsonl"];

fn readable(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| PATH_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

fn hidden(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with('.'))
}

/// Text files under `dir`, recursively (symlinked directories are not
/// followed; hidden files and directories are skipped).
fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = entry.path();
        if hidden(&path) {
            continue;
        }
        let ft = entry
            .file_type()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if ft.is_dir() {
            walk(&path, out)?;
        } else if (ft.is_file() || (ft.is_symlink() && path.is_file())) && readable(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn size_text(bytes: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    const MIB: f64 = (1u64 << 20) as f64;
    if bytes as f64 >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.1} MiB", bytes as f64 / MIB)
    }
}

/// The `.txt`, `.md` and `.jsonl` files of a file or directory on this
/// machine, sorted by path, at most `cap` bytes in all.
pub fn read_path(path: &str, cap: u64) -> Result<Vec<SourceFile>, String> {
    let path = path.trim();
    if path.is_empty() {
        return Err("the path is empty".into());
    }
    let root = PathBuf::from(path);
    let meta = std::fs::metadata(&root).map_err(|e| format!("{path}: {e}"))?;
    let mut files = Vec::new();
    if meta.is_file() {
        if !readable(&root) {
            return Err(format!(
                "{path}: only .txt, .md and .jsonl files can be read"
            ));
        }
        files.push(root.clone());
    } else {
        walk(&root, &mut files)?;
        files.sort();
        if files.is_empty() {
            return Err(format!("no .txt, .md or .jsonl files under {path}"));
        }
    }
    let mut total = 0u64;
    for f in &files {
        total += std::fs::metadata(f)
            .map_err(|e| format!("{}: {e}", f.display()))?
            .len();
        if total > cap {
            return Err(format!(
                "the files under {path} hold more than {} (the limit of a path source, --max-path-bytes)",
                size_text(cap)
            ));
        }
    }
    let base = if meta.is_file() {
        root.parent().map(Path::to_path_buf).unwrap_or_default()
    } else {
        root.clone()
    };
    files
        .iter()
        .map(|f| {
            let name = f
                .strip_prefix(&base)
                .unwrap_or(f)
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = std::fs::read(f).map_err(|e| format!("{name}: {e}"))?;
            let text = String::from_utf8(bytes).map_err(|_| format!("{name} is not UTF-8 text"))?;
            Ok(SourceFile { name, text })
        })
        .collect()
}

// ───────────────────────────── create ─────────────────────────────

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
    let kind = req.kind;
    let source = req.source;
    let cap = app.cfg.max_path_bytes;
    let m = tokio::task::spawn_blocking(move || -> Result<Materialized, String> {
        let source = match source {
            DatasetSource::Path { path, split } => DatasetSource::Files {
                files: read_path(&path, cap)?,
                split,
            },
            other => other,
        };
        engine
            .dataset_from_source(kind, &source, DEFAULT_HOLDOUT, seed)
            .map_err(|e| e.0)
    })
    .await?
    .map_err(ApiErr::invalid)?;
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
        holdout_fraction: held_out_share(&m.stats),
        has_categories: !m.categories.is_empty(),
        created_at: now,
    };
    {
        let mut g = app.lock();
        g.store.transaction(|s| {
            s.insert_dataset(&id, &name, kind, now)?;
            s.insert_version(&version)
        })?;
        g.activity(
            &app.events,
            "dataset_created",
            None,
            None,
            json!({"dataset_id": id, "dataset_name": name, "kind": kind,
                   "version_id": version.id, "records": version.stats.records}),
        );
    }
    Counts::add(&app.counts.datasets);
    tracing::info!(dataset = %id, version = %version.id, records = version.stats.records, "dataset created");
    Ok(Dataset {
        id,
        name,
        kind,
        created_at: now,
        version_count: 1,
        latest: Some(version.clone()),
        first: Some(version),
    })
}

/// The share of a first version that is held out: the default, or what the
/// source's own marks and groups made of it.
fn held_out_share(s: &cav_studio_proto::DatasetStats) -> f64 {
    let drawn = (s.records as f64 * DEFAULT_HOLDOUT).round().max(1.0) as u64;
    if s.holdout_records == drawn || s.records == 0 {
        DEFAULT_HOLDOUT
    } else {
        s.holdout_records as f64 / s.records as f64
    }
}

pub async fn create_version(
    app: &Arc<App>,
    id: &str,
    req: CreateVersion,
) -> ApiResult<DatasetVersion> {
    let (row, parent) = {
        let conn = app.read();
        let row = store::get_dataset(&conn, id)?
            .ok_or_else(|| ApiErr::not_found(format!("dataset {id}")))?;
        let parent = store::get_version(&conn, id, &req.from)?
            .ok_or_else(|| ApiErr::not_found(format!("version {} of dataset {id}", req.from)))?;
        (row, parent)
    };
    let base = load(app, &parent.id)?;
    let engine = app.engine.clone();
    let ops = req.ops.clone();
    let m = tokio::task::spawn_blocking(move || engine.dataset_apply(&base.view(), &ops))
        .await?
        .map_err(|e| ApiErr::invalid(e.0))?;
    if let Some(existing) = store::get_version(&app.read(), id, &m.version_id)? {
        return Ok(existing);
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
        .unwrap_or_else(|| format!("v{}", row.version_count + 1));
    let version = DatasetVersion {
        id: m.version_id.clone(),
        dataset_id: row.id.clone(),
        parent: Some(parent.id.clone()),
        label,
        ops: req.ops,
        stats: m.stats.clone(),
        holdout_fraction,
        has_categories: !m.categories.is_empty(),
        created_at: now_ms(),
    };
    let g = app.lock();
    g.store.insert_version(&version)?;
    g.activity(
        &app.events,
        "version_created",
        None,
        None,
        json!({"dataset_id": row.id, "dataset_name": row.name, "version_id": version.id,
               "label": version.label, "parent": parent.id, "records": version.stats.records}),
    );
    Ok(version)
}

pub fn delete(app: &App, id: &str) -> ApiResult<()> {
    let mut g = app.lock();
    if g.store.get_dataset(id)?.is_none() {
        return Err(ApiErr::not_found(format!("dataset {id}")));
    }
    // Finished runs still evaluate and answer inference on their data.
    if g.store.dataset_in_use(id)? {
        return Err(ApiErr::conflict(
            "a run uses this dataset; delete the run first",
        ));
    }
    let versions = g.store.version_ids_of(id)?;
    g.store.transaction(|s| s.delete_dataset(id))?;
    for v in &versions {
        if g.store.version_refs(v)? == 0 {
            let _ = std::fs::remove_file(app.paths.dataset(v));
            let _ = std::fs::remove_file(app.paths.dataset_index(v));
            let _ = std::fs::remove_file(app.paths.categories(v));
            app.datasets
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(v);
        }
    }
    drop(g);
    Counts::sub(&app.counts.datasets);
    Ok(())
}

// ───────────────────────────── preview ─────────────────────────────

/// Records between two entries of a version's offset index.
pub const INDEX_STRIDE: u64 = 128;
const INDEX_MAGIC: &[u8; 8] = b"CAVIDX01";
const INDEX_HEADER: u64 = 24;
/// Lines a preview reads per request at most, and bytes.
pub const PREVIEW_SCAN_LINES: usize = 20_000;
pub const PREVIEW_SCAN_BYTES: usize = 64 << 20;
pub const PREVIEW_DEFAULT_LIMIT: usize = 20;
pub const PREVIEW_MAX_LIMIT: usize = 500;

fn record_line(line: &[u8]) -> bool {
    line.iter().any(|b| !b.is_ascii_whitespace())
}

/// The offset index of a JSONL version: a header (magic, stride, record
/// count) and the byte offset of every [`INDEX_STRIDE`]th record, so a page
/// at any position is one seek away.
pub fn build_index(reader: impl Read) -> std::io::Result<Vec<u8>> {
    let mut r = BufReader::with_capacity(1 << 20, reader);
    let mut offsets: Vec<u64> = Vec::new();
    let mut records = 0u64;
    let mut pos = 0u64;
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = r.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        if record_line(&line) {
            if records.is_multiple_of(INDEX_STRIDE) {
                offsets.push(pos);
            }
            records += 1;
        }
        pos += n as u64;
    }
    let mut out = Vec::with_capacity(INDEX_HEADER as usize + offsets.len() * 8);
    out.extend_from_slice(INDEX_MAGIC);
    out.extend_from_slice(&(INDEX_STRIDE as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&records.to_le_bytes());
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    Ok(out)
}

struct IndexFile {
    file: std::fs::File,
    stride: u64,
    records: u64,
}

impl IndexFile {
    fn open(path: &Path) -> std::io::Result<IndexFile> {
        let mut file = std::fs::File::open(path)?;
        let mut head = [0u8; INDEX_HEADER as usize];
        file.read_exact(&mut head)?;
        if &head[..8] != INDEX_MAGIC {
            return Err(std::io::Error::other("not a dataset index"));
        }
        let stride = u32::from_le_bytes(head[8..12].try_into().expect("4 bytes")) as u64;
        let records = u64::from_le_bytes(head[16..24].try_into().expect("8 bytes"));
        Ok(IndexFile {
            file,
            stride: stride.max(1),
            records,
        })
    }

    /// Byte offset of the indexed record at or before `pos`, and its position.
    fn seek_point(&mut self, pos: u64) -> std::io::Result<(u64, u64)> {
        let slot = pos / self.stride;
        self.file.seek(SeekFrom::Start(INDEX_HEADER + slot * 8))?;
        let mut b = [0u8; 8];
        self.file.read_exact(&mut b)?;
        Ok((u64::from_le_bytes(b), slot * self.stride))
    }
}

/// The version's index, built from its JSONL when missing (versions written
/// by the v1 control have none).
fn open_index(app: &App, vid: &str) -> ApiResult<IndexFile> {
    let path = app.paths.dataset_index(vid);
    if let Ok(i) = IndexFile::open(&path) {
        return Ok(i);
    }
    let file = std::fs::File::open(app.paths.dataset(vid))
        .map_err(|_| ApiErr::not_found(format!("the records of version {vid} are missing")))?;
    write_atomic(&path, &build_index(file)?)?;
    Ok(IndexFile::open(&path)?)
}

fn encode_position(pos: u64) -> String {
    URL_SAFE_NO_PAD.encode(json!({ "p": pos }).to_string())
}

fn decode_position(cursor: &str) -> ApiResult<u64> {
    URL_SAFE_NO_PAD
        .decode(cursor.trim().trim_end_matches('='))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| v.get("p").and_then(Value::as_u64))
        .ok_or_else(|| ApiErr::invalid("invalid cursor"))
}

/// The text of a record's string fields, lowercased (for `q`).
fn record_text(v: &Value, out: &mut String) {
    match v {
        Value::String(s) => {
            out.push_str(&s.to_lowercase());
            out.push('\n');
        }
        Value::Array(a) => a.iter().for_each(|x| record_text(x, out)),
        Value::Object(o) => o.values().for_each(|x| record_text(x, out)),
        _ => {}
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    All,
    Train,
    Holdout,
}

pub struct PreviewQuery {
    pub split: Split,
    pub q: Option<String>,
    pub cursor: Option<String>,
    pub limit: usize,
}

impl PreviewQuery {
    pub fn parse(p: &crate::page::ListParams) -> ApiResult<PreviewQuery> {
        let split = match p.get("split") {
            None | Some("all") => Split::All,
            Some("train") => Split::Train,
            Some("holdout") => Split::Holdout,
            Some(_) => return Err(ApiErr::invalid("split must be all, train or holdout")),
        };
        let limit = match p.get("limit") {
            None => PREVIEW_DEFAULT_LIMIT,
            Some(_) => p.limit.min(PREVIEW_MAX_LIMIT),
        };
        Ok(PreviewQuery {
            split,
            q: p.q.clone(),
            cursor: p.get("cursor").map(String::from),
            limit,
        })
    }
}

/// A page of a version's records from the record position of the cursor.
/// Reads at most [`PREVIEW_SCAN_LINES`] lines: a search answers a short
/// page with a cursor to continue from.
pub fn preview(app: &App, id: &str, vid: &str, pq: &PreviewQuery) -> ApiResult<DatasetPreview> {
    let version = get_version(app, id, vid)?;
    let start = pq
        .cursor
        .as_deref()
        .map(decode_position)
        .transpose()?
        .unwrap_or(0);
    let mut index = open_index(app, vid)?;
    let mut records = Vec::new();
    let mut next = None;
    if start < index.records {
        let (offset, mut pos) = index.seek_point(start)?;
        let mut file = std::fs::File::open(app.paths.dataset(vid))?;
        file.seek(SeekFrom::Start(offset))?;
        let mut r = BufReader::with_capacity(256 << 10, file);
        let mut line = Vec::new();
        let (mut lines, mut bytes) = (0usize, 0usize);
        loop {
            line.clear();
            let n = r.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            if !record_line(&line) {
                continue;
            }
            if pos < start {
                pos += 1;
                continue;
            }
            if records.len() == pq.limit
                || lines >= PREVIEW_SCAN_LINES
                || bytes >= PREVIEW_SCAN_BYTES
            {
                next = Some(encode_position(pos));
                break;
            }
            lines += 1;
            bytes += n;
            let v: Value = serde_json::from_slice(&line)
                .map_err(|e| ApiErr::internal(format!("record {pos} of {vid}: {e}")))?;
            let holdout = v.get("h").and_then(Value::as_bool).unwrap_or(false);
            let record = v.get("r").cloned().unwrap_or(Value::Null);
            let keep = match pq.split {
                Split::All => true,
                Split::Train => !holdout,
                Split::Holdout => holdout,
            } && pq.q.as_ref().is_none_or(|q| {
                let mut t = String::new();
                record_text(&record, &mut t);
                t.contains(q.as_str())
            });
            if keep {
                records.push(PreviewRecord {
                    index: pos,
                    record,
                    holdout,
                });
            }
            pos += 1;
        }
    }
    let total = if pq.q.is_some() {
        None
    } else {
        Some(match pq.split {
            Split::All => version.stats.records,
            Split::Train => version.stats.train_records,
            Split::Holdout => version.stats.holdout_records,
        })
    };
    let categories = if version.has_categories {
        std::fs::read(app.paths.categories(vid))
            .ok()
            .and_then(|b| serde_json::from_slice::<BTreeMap<String, String>>(&b).ok())
            .unwrap_or_default()
            .into_iter()
            .take(50)
            .collect()
    } else {
        BTreeMap::new()
    };
    Ok(DatasetPreview {
        version: vid.to_string(),
        records,
        next_cursor: next,
        total,
        categories,
    })
}

/// Writes records as the agent JSONL (`{"r": record, "h": holdout}` per line).
pub fn write_records(w: &mut impl Write, records: &[(Value, bool)]) -> std::io::Result<()> {
    for (r, h) in records {
        writeln!(w, "{}", json!({"r": r, "h": h}))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_index_points_at_every_stride() {
        let mut jsonl = Vec::new();
        let records: Vec<(Value, bool)> = (0..300)
            .map(|i| (json!({"text": format!("line {i}")}), i % 10 == 0))
            .collect();
        write_records(&mut jsonl, &records).unwrap();
        jsonl.extend_from_slice(b"\n  \n");
        let idx = build_index(&jsonl[..]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.idx");
        std::fs::write(&p, &idx).unwrap();
        let mut f = IndexFile::open(&p).unwrap();
        assert_eq!(f.records, 300);
        let (off, at) = f.seek_point(130).unwrap();
        assert_eq!(at, 128);
        let line = jsonl[off as usize..].split(|b| *b == b'\n').next().unwrap();
        let v: Value = serde_json::from_slice(line).unwrap();
        assert_eq!(v["r"]["text"], "line 128");
    }

    #[test]
    fn path_sources_read_text_files_sorted_and_capped() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("b/c")).unwrap();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join("b/c/z.md"), "# z\n").unwrap();
        std::fs::write(root.join("a.txt"), "one\ntwo\n").unwrap();
        std::fs::write(root.join("b/r.jsonl"), "{\"text\":\"x\"}\n").unwrap();
        std::fs::write(root.join("b/skip.csv"), "a,b\n").unwrap();
        std::fs::write(root.join(".git/x.txt"), "hidden\n").unwrap();
        let files = read_path(root.to_str().unwrap(), 1 << 20).unwrap();
        let names: Vec<&str> = files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec!["a.txt", "b/c/z.md", "b/r.jsonl"]);
        let one = read_path(root.join("a.txt").to_str().unwrap(), 1 << 20).unwrap();
        assert_eq!(one[0].name, "a.txt");
        assert_eq!(one[0].text, "one\ntwo\n");
        let err = read_path(root.to_str().unwrap(), 10).unwrap_err();
        assert!(err.contains("--max-path-bytes"), "{err}");
        assert!(read_path(root.join("nope").to_str().unwrap(), 1 << 20).is_err());
        assert!(read_path(root.join("b/skip.csv").to_str().unwrap(), 1 << 20).is_err());
        std::fs::write(root.join("bad.txt"), [0xff, 0xfe]).unwrap();
        let err = read_path(root.to_str().unwrap(), 1 << 20).unwrap_err();
        assert!(err.contains("bad.txt is not UTF-8"), "{err}");
        let empty = tempfile::tempdir().unwrap();
        assert!(
            read_path(empty.path().to_str().unwrap(), 1 << 20)
                .unwrap_err()
                .contains("no .txt")
        );
    }
}
