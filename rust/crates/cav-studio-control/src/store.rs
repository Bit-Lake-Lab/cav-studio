//! The control's SQLite store (`<data-dir>/control.db`).
//!
//! Records are kept as JSON of the proto types in one column, with the
//! columns needed for lookups, filters and sorts beside them. Blobs
//! (datasets, vocabularies, weights) live in files; see [`crate::paths`].
//!
//! Schema history (`PRAGMA user_version`): 0 is the v1 control's store, 2 adds
//! the list columns and indexes, run and round members, checkpoint scores,
//! metric series with their rollups, and the activity feed. [`Store::open`]
//! migrates a v1 store once, in one transaction, backfilling the new columns
//! from the JSON already there.
//!
//! [`Store`] holds the write connection (used under the control's lock);
//! lists and charts read through a second connection ([`open_reader`]) so
//! they never wait for the coordinator, nor it for them (WAL).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use cav_studio_proto::{
    ActivityItem, Architecture, Checkpoint, DatasetKind, DatasetVersion, EngineKind, EvalReport,
    MetricPoint, Node, RoundRecord, Run,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

pub type StoreResult<T> = rusqlite::Result<T>;

pub const SCHEMA_VERSION: i64 = 2;

/// Score of a checkpoint without an evaluation (sorts last with `-score`).
pub const NO_SCORE: f64 = -1e300;

/// The v1 schema, kept as it was: a fresh store is created with it and then
/// migrated like an old one, so both end up the same.
pub const SCHEMA_V1: &str = r#"
CREATE TABLE IF NOT EXISTS enroll_codes (
    hash TEXT PRIMARY KEY,
    prefix TEXT NOT NULL,
    labels TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    max_uses INTEGER NOT NULL,
    uses INTEGER NOT NULL,
    used_by TEXT NOT NULL,
    last_used_at INTEGER,
    revoked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    revoked INTEGER NOT NULL DEFAULT 0,
    draining INTEGER NOT NULL DEFAULT 0,
    json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS architectures (
    id TEXT PRIMARY KEY,
    created_at INTEGER NOT NULL,
    json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_versions (
    dataset_id TEXT NOT NULL,
    id TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    json TEXT NOT NULL,
    PRIMARY KEY (dataset_id, id)
);
CREATE INDEX IF NOT EXISTS dataset_versions_id ON dataset_versions(id);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at INTEGER NOT NULL,
    json TEXT NOT NULL,
    extra TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS rounds (
    run_id TEXT NOT NULL,
    round INTEGER NOT NULL,
    json TEXT NOT NULL,
    PRIMARY KEY (run_id, round)
);
CREATE TABLE IF NOT EXISTS checkpoints (
    run_id TEXT NOT NULL,
    round INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    bytes INTEGER NOT NULL,
    eval TEXT,
    PRIMARY KEY (run_id, round)
);
CREATE TABLE IF NOT EXISTS metrics (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    node_id TEXT,
    round INTEGER NOT NULL,
    step INTEGER NOT NULL,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    t INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS metrics_run_seq ON metrics(run_id, seq);
"#;

/// Columns added by schema 2: (table, column, declaration).
const V2_COLUMNS: &[(&str, &str, &str)] = &[
    ("architectures", "name", "TEXT NOT NULL DEFAULT ''"),
    ("architectures", "task", "TEXT NOT NULL DEFAULT ''"),
    (
        "architectures",
        "source_kind",
        "TEXT NOT NULL DEFAULT 'user'",
    ),
    ("architectures", "params", "INTEGER NOT NULL DEFAULT 0"),
    ("datasets", "version_count", "INTEGER NOT NULL DEFAULT 0"),
    ("datasets", "first_vid", "TEXT"),
    ("datasets", "latest_vid", "TEXT"),
    ("dataset_versions", "label", "TEXT NOT NULL DEFAULT ''"),
    ("runs", "name", "TEXT NOT NULL DEFAULT ''"),
    ("runs", "state", "TEXT NOT NULL DEFAULT ''"),
    ("runs", "task", "TEXT NOT NULL DEFAULT ''"),
    ("runs", "dataset_version", "TEXT NOT NULL DEFAULT ''"),
    ("runs", "dataset_id", "TEXT NOT NULL DEFAULT ''"),
    ("runs", "architecture_id", "TEXT NOT NULL DEFAULT ''"),
    ("runs", "updated_at", "INTEGER NOT NULL DEFAULT 0"),
    ("runs", "search", "TEXT NOT NULL DEFAULT ''"),
    ("rounds", "outcomes", "TEXT NOT NULL DEFAULT ''"),
    ("checkpoints", "score", "REAL NOT NULL DEFAULT -1e300"),
    ("metrics", "series_id", "INTEGER"),
];

/// Tables of schema 2 and the backfill of a v1 store (no-ops on a fresh one).
const V2_MIGRATION: &str = r#"
UPDATE architectures SET
    name = COALESCE(json_extract(json, '$.name'), ''),
    task = COALESCE(json_extract(json, '$.spec.task'), ''),
    source_kind = CASE
        WHEN instr(COALESCE(json_extract(json, '$.source'), 'user'), ':') > 0
        THEN substr(json_extract(json, '$.source'), 1, instr(json_extract(json, '$.source'), ':') - 1)
        ELSE COALESCE(json_extract(json, '$.source'), 'user') END,
    params = COALESCE(json_extract(json, '$.params'), 0);

UPDATE datasets SET
    version_count = (SELECT COUNT(*) FROM dataset_versions v WHERE v.dataset_id = datasets.id),
    first_vid = (SELECT v.id FROM dataset_versions v WHERE v.dataset_id = datasets.id
                 ORDER BY v.created_at, v.rowid LIMIT 1),
    latest_vid = (SELECT v.id FROM dataset_versions v WHERE v.dataset_id = datasets.id
                  ORDER BY v.created_at DESC, v.rowid DESC LIMIT 1);

UPDATE dataset_versions SET label = COALESCE(json_extract(json, '$.label'), '');

UPDATE runs SET
    name = COALESCE(json_extract(json, '$.name'), ''),
    state = COALESCE(json_extract(json, '$.state'), ''),
    task = COALESCE(json_extract(json, '$.architecture.task'), ''),
    dataset_version = COALESCE(json_extract(json, '$.dataset_version'), ''),
    architecture_id = COALESCE(json_extract(json, '$.architecture_id'), ''),
    updated_at = COALESCE(json_extract(json, '$.finished_at'), json_extract(json, '$.started_at'), created_at),
    search = COALESCE(json_extract(json, '$.name'), '') || char(10) || id || char(10) ||
             COALESCE(json_extract(json, '$.hypothesis'), '') || char(10) || COALESCE(json_extract(json, '$.error'), '');
UPDATE runs SET dataset_id = COALESCE(
    (SELECT v.dataset_id FROM dataset_versions v WHERE v.id = runs.dataset_version
     ORDER BY v.created_at LIMIT 1), '');

CREATE TABLE IF NOT EXISTS run_members (
    node_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (node_id, run_id)
) WITHOUT ROWID;
INSERT OR IGNORE INTO run_members (node_id, run_id, created_at)
    SELECT json_extract(m.value, '$.node_id'), r.id, r.created_at
    FROM runs r, json_each(r.json, '$.members') m
    WHERE json_extract(m.value, '$.node_id') IS NOT NULL;

CREATE TABLE IF NOT EXISTS round_members (
    run_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    round INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    PRIMARY KEY (run_id, node_id, round)
) WITHOUT ROWID;
UPDATE rounds SET outcomes = ',' || COALESCE((SELECT group_concat(DISTINCT json_extract(m.value, '$.outcome'))
    FROM json_each(rounds.json, '$.members') m), '') || ',';
INSERT OR IGNORE INTO round_members (run_id, node_id, round, outcome)
    SELECT r.run_id, json_extract(m.value, '$.node_id'), r.round,
           COALESCE(json_extract(m.value, '$.outcome'), '')
    FROM rounds r, json_each(r.json, '$.members') m
    WHERE json_extract(m.value, '$.node_id') IS NOT NULL;

UPDATE checkpoints SET score = COALESCE(
    json_extract(eval, '$.neighbor_accuracy'), json_extract(eval, '$.accuracy'),
    -json_extract(eval, '$.holdout_loss'), -1e300)
WHERE eval IS NOT NULL;

CREATE TABLE IF NOT EXISTS series (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    name TEXT NOT NULL,
    node_key TEXT NOT NULL,
    points INTEGER NOT NULL DEFAULT 0,
    last_seq INTEGER NOT NULL DEFAULT 0,
    min_step INTEGER,
    max_step INTEGER,
    UNIQUE (run_id, name, node_key)
);
CREATE TABLE IF NOT EXISTS rollups (
    series_id INTEGER NOT NULL,
    level INTEGER NOT NULL,
    bucket INTEGER NOT NULL,
    count INTEGER NOT NULL,
    sum REAL NOT NULL,
    min REAL NOT NULL,
    max REAL NOT NULL,
    last_step INTEGER NOT NULL,
    last_seq INTEGER NOT NULL,
    PRIMARY KEY (series_id, level, bucket)
) WITHOUT ROWID;
INSERT OR IGNORE INTO series (run_id, name, node_key, points, last_seq, min_step, max_step)
    SELECT run_id, name, COALESCE(node_id, ''), COUNT(*), MAX(seq), MIN(step), MAX(step)
    FROM metrics GROUP BY run_id, name, COALESCE(node_id, '');
UPDATE metrics SET series_id = (SELECT s.id FROM series s WHERE s.run_id = metrics.run_id
    AND s.name = metrics.name AND s.node_key = COALESCE(metrics.node_id, ''))
WHERE series_id IS NULL;
INSERT OR REPLACE INTO rollups (series_id, level, bucket, count, sum, min, max, last_step, last_seq)
    SELECT series_id, 1, step / 64, COUNT(*), SUM(value), MIN(value), MAX(value), MAX(step), MAX(seq)
    FROM metrics WHERE series_id IS NOT NULL GROUP BY series_id, step / 64;
INSERT OR REPLACE INTO rollups (series_id, level, bucket, count, sum, min, max, last_step, last_seq)
    SELECT series_id, 2, step / 4096, COUNT(*), SUM(value), MIN(value), MAX(value), MAX(step), MAX(seq)
    FROM metrics WHERE series_id IS NOT NULL GROUP BY series_id, step / 4096;
INSERT OR REPLACE INTO rollups (series_id, level, bucket, count, sum, min, max, last_step, last_seq)
    SELECT series_id, 3, step / 262144, COUNT(*), SUM(value), MIN(value), MAX(value), MAX(step), MAX(seq)
    FROM metrics WHERE series_id IS NOT NULL GROUP BY series_id, step / 262144;

CREATE TABLE IF NOT EXISTS activity (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    t INTEGER NOT NULL,
    kind TEXT NOT NULL,
    run_id TEXT,
    node_id TEXT,
    run_name TEXT,
    node_name TEXT,
    data TEXT NOT NULL
);
"#;

/// Every index the lists, filters and charts use (idempotent).
const INDEXES: &str = r#"
CREATE INDEX IF NOT EXISTS enroll_codes_created ON enroll_codes(created_at);
CREATE INDEX IF NOT EXISTS architectures_created ON architectures(created_at, id);
CREATE INDEX IF NOT EXISTS architectures_name ON architectures(lower(name), id);
CREATE INDEX IF NOT EXISTS architectures_params ON architectures(params, id);
CREATE INDEX IF NOT EXISTS architectures_task ON architectures(task, created_at, id);
CREATE INDEX IF NOT EXISTS architectures_source ON architectures(source_kind, created_at, id);
CREATE INDEX IF NOT EXISTS datasets_created ON datasets(created_at, id);
CREATE INDEX IF NOT EXISTS datasets_name ON datasets(lower(name), id);
CREATE INDEX IF NOT EXISTS datasets_kind ON datasets(kind, created_at, id);
CREATE INDEX IF NOT EXISTS dataset_versions_created ON dataset_versions(dataset_id, created_at, id);
CREATE INDEX IF NOT EXISTS dataset_versions_label ON dataset_versions(dataset_id, lower(label));
CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at, id);
CREATE INDEX IF NOT EXISTS runs_name ON runs(lower(name), id);
CREATE INDEX IF NOT EXISTS runs_updated ON runs(updated_at, id);
CREATE INDEX IF NOT EXISTS runs_state ON runs(state, created_at, id);
CREATE INDEX IF NOT EXISTS runs_task ON runs(task, created_at, id);
CREATE INDEX IF NOT EXISTS runs_dataset ON runs(dataset_id, created_at, id);
CREATE INDEX IF NOT EXISTS runs_version ON runs(dataset_version, created_at, id);
CREATE INDEX IF NOT EXISTS runs_architecture ON runs(architecture_id, created_at, id);
CREATE INDEX IF NOT EXISTS run_members_created ON run_members(node_id, created_at, run_id);
CREATE INDEX IF NOT EXISTS run_members_run ON run_members(run_id);
CREATE INDEX IF NOT EXISTS checkpoints_score ON checkpoints(run_id, score, round);
CREATE INDEX IF NOT EXISTS metrics_series_step ON metrics(series_id, step, seq);
CREATE INDEX IF NOT EXISTS activity_run ON activity(run_id, seq);
CREATE INDEX IF NOT EXISTS activity_node ON activity(node_id, seq);
CREATE INDEX IF NOT EXISTS activity_kind ON activity(kind, seq);
"#;

/// Rollup levels of metric series: level `l` sums buckets of `64^l` steps.
pub const ROLLUP_LEVELS: [(i64, u64); 3] = [(1, 64), (2, 4096), (3, 262_144)];

#[derive(Debug, Clone)]
pub struct CodeRow {
    pub hash: String,
    pub prefix: String,
    pub labels: Vec<String>,
    pub created_at: i64,
    pub expires_at: i64,
    pub max_uses: u32,
    pub uses: u32,
    pub used_by: Vec<String>,
    pub last_used_at: Option<i64>,
    pub revoked: bool,
}

#[derive(Debug, Clone)]
pub struct NodeRow {
    pub node: Node,
    pub token_hash: String,
    pub revoked: bool,
    pub draining: bool,
}

/// A dataset row with its version counters.
#[derive(Debug, Clone)]
pub struct DatasetRow {
    pub id: String,
    pub name: String,
    pub kind: DatasetKind,
    pub created_at: i64,
    pub version_count: u32,
    pub first_vid: Option<String>,
    pub latest_vid: Option<String>,
}

/// What the control keeps about a run beside the proto `Run`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunExtra {
    pub kind: DatasetKind,
    pub vocab_id: String,
    pub num_labels: Option<u32>,
    /// Weights signature every result must match.
    pub signature: String,
    /// Retried rounds in a row in which every member failed.
    #[serde(default)]
    pub failed_attempts: u32,
    /// Members are picked when the run starts (every free online node).
    #[serde(default)]
    pub auto: bool,
    #[serde(default)]
    pub max_nodes: Option<u32>,
    /// The dataset the version was taken from (`None` for v1 runs).
    #[serde(default)]
    pub dataset_id: Option<String>,
    /// Engines that can train the run's spec (`Analysis.trainable_with`);
    /// `None` (v1 runs) puts no limit.
    #[serde(default)]
    pub trainable_with: Option<Vec<EngineKind>>,
}

pub struct Store {
    conn: Connection,
    /// (run, name, node key) → series id.
    series_ids: RefCell<HashMap<(String, String, String), i64>>,
}

pub(crate) fn json<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).expect("proto types serialize")
}

pub(crate) fn from_json<T: for<'de> Deserialize<'de>>(s: &str) -> StoreResult<T> {
    serde_json::from_str(s).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(e))
    })
}

/// An enum as the text SQL columns hold (`text`, `running`, `done`…).
pub(crate) fn enum_text<T: Serialize>(v: &T) -> String {
    serde_json::to_value(v)
        .ok()
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_default()
}

fn has_column(conn: &Connection, table: &str, column: &str) -> StoreResult<bool> {
    let mut st = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let names: Vec<String> = st
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<StoreResult<_>>()?;
    Ok(names.iter().any(|n| n == column))
}

fn migrate(conn: &Connection) -> StoreResult<()> {
    let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
    if version >= SCHEMA_VERSION {
        if version > SCHEMA_VERSION {
            tracing::warn!(
                version,
                "control.db was written by a newer control; opening it anyway"
            );
        }
        return Ok(());
    }
    let started = std::time::Instant::now();
    conn.execute_batch("BEGIN IMMEDIATE")?;
    let res = (|| {
        for (table, column, decl) in V2_COLUMNS {
            if !has_column(conn, table, column)? {
                conn.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} {decl}"))?;
            }
        }
        conn.execute_batch(V2_MIGRATION)?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)
    })();
    match res {
        Ok(()) => conn.execute_batch("COMMIT")?,
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK");
            return Err(e);
        }
    }
    tracing::info!(
        from = version,
        to = SCHEMA_VERSION,
        ms = started.elapsed().as_millis() as u64,
        "store schema up to date"
    );
    Ok(())
}

/// A second connection to the store for reads (lists, charts, exports).
pub fn open_reader(path: &Path) -> StoreResult<Connection> {
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.pragma_update(None, "query_only", "ON")?;
    Ok(conn)
}

/// Rollup aggregate of some points of one series.
#[derive(Debug, Clone, Copy)]
struct Agg {
    count: i64,
    sum: f64,
    min: f64,
    max: f64,
    last_step: i64,
    last_seq: i64,
}

impl Agg {
    fn new(step: i64, value: f64, seq: i64) -> Agg {
        Agg {
            count: 1,
            sum: value,
            min: value,
            max: value,
            last_step: step,
            last_seq: seq,
        }
    }
    fn add(&mut self, step: i64, value: f64, seq: i64) {
        self.count += 1;
        self.sum += value;
        self.min = self.min.min(value);
        self.max = self.max.max(value);
        self.last_step = self.last_step.max(step);
        self.last_seq = self.last_seq.max(seq);
    }
}

/// What a batch adds to one series row.
#[derive(Debug, Clone, Copy)]
struct SeriesAdd {
    points: i64,
    last_seq: i64,
    min_step: i64,
    max_step: i64,
}

impl Store {
    pub fn open(path: &Path) -> StoreResult<Store> {
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(SCHEMA_V1)?;
        migrate(&conn)?;
        conn.execute_batch(INDEXES)?;
        Ok(Store {
            conn,
            series_ids: RefCell::new(HashMap::new()),
        })
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn transaction<T>(&mut self, f: impl FnOnce(&Store) -> StoreResult<T>) -> StoreResult<T> {
        self.conn.execute_batch("BEGIN")?;
        match f(self) {
            Ok(v) => {
                self.conn.execute_batch("COMMIT")?;
                Ok(v)
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                // Series rows created in the transaction are gone.
                self.series_ids.borrow_mut().clear();
                Err(e)
            }
        }
    }

    // ── enrollment codes ──

    pub fn insert_code(&self, c: &CodeRow) -> StoreResult<()> {
        self.conn.execute(
            "INSERT INTO enroll_codes (hash, prefix, labels, created_at, expires_at, max_uses, uses, used_by, last_used_at, revoked)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                c.hash,
                c.prefix,
                json(&c.labels),
                c.created_at,
                c.expires_at,
                c.max_uses,
                c.uses,
                json(&c.used_by),
                c.last_used_at,
                c.revoked
            ],
        )?;
        Ok(())
    }

    /// A [`CodeRow`] from [`Store::CODE_COLS`] starting at column `at`.
    pub fn code_row(r: &rusqlite::Row, at: usize) -> rusqlite::Result<CodeRow> {
        let labels: String = r.get(at + 2)?;
        let used_by: String = r.get(at + 7)?;
        Ok(CodeRow {
            hash: r.get(at)?,
            prefix: r.get(at + 1)?,
            labels: from_json(&labels)?,
            created_at: r.get(at + 3)?,
            expires_at: r.get(at + 4)?,
            max_uses: r.get(at + 5)?,
            uses: r.get(at + 6)?,
            used_by: from_json(&used_by)?,
            last_used_at: r.get(at + 8)?,
            revoked: r.get(at + 9)?,
        })
    }

    pub const CODE_COLS: &str = "hash, prefix, labels, created_at, expires_at, max_uses, uses, used_by, last_used_at, revoked";

    pub fn code_by_hash(&self, hash: &str) -> StoreResult<Option<CodeRow>> {
        self.conn
            .query_row(
                &format!(
                    "SELECT {} FROM enroll_codes WHERE hash = ?1",
                    Self::CODE_COLS
                ),
                [hash],
                |r| Self::code_row(r, 0),
            )
            .optional()
    }

    pub fn record_code_use(&self, c: &CodeRow) -> StoreResult<()> {
        self.conn.execute(
            "UPDATE enroll_codes SET uses = ?2, used_by = ?3, last_used_at = ?4 WHERE hash = ?1",
            params![c.hash, c.uses, json(&c.used_by), c.last_used_at],
        )?;
        Ok(())
    }

    pub fn revoke_codes(&self, prefix: &str) -> StoreResult<usize> {
        self.conn.execute(
            "UPDATE enroll_codes SET revoked = 1 WHERE prefix = ?1 AND revoked = 0",
            [prefix],
        )
    }

    // ── nodes ──

    pub fn upsert_node(&self, n: &NodeRow) -> StoreResult<()> {
        self.conn.execute(
            "INSERT INTO nodes (id, token_hash, revoked, draining, json) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(id) DO UPDATE SET token_hash = ?2, revoked = ?3, draining = ?4, json = ?5",
            params![n.node.id, n.token_hash, n.revoked, n.draining, json(&n.node)],
        )?;
        Ok(())
    }

    pub fn delete_node(&self, id: &str) -> StoreResult<()> {
        self.conn.execute("DELETE FROM nodes WHERE id = ?1", [id])?;
        Ok(())
    }

    /// Every node; a row that no longer parses is skipped with an error log.
    pub fn load_nodes(&self) -> StoreResult<Vec<NodeRow>> {
        let mut st = self
            .conn
            .prepare("SELECT id, json, token_hash, revoked, draining FROM nodes")?;
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, bool>(3)?,
                r.get::<_, bool>(4)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, j, token_hash, revoked, draining) = row?;
            match serde_json::from_str::<Node>(&j) {
                Ok(node) => out.push(NodeRow {
                    node,
                    token_hash,
                    revoked,
                    draining,
                }),
                Err(e) => tracing::error!(node = %id, "skipping a node that does not load: {e}"),
            }
        }
        Ok(out)
    }

    // ── architectures ──

    pub fn insert_architecture(&self, a: &Architecture) -> StoreResult<()> {
        let source_kind = a.source.split(':').next().unwrap_or("user");
        self.conn.execute(
            "INSERT INTO architectures (id, created_at, json, name, task, source_kind, params)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                a.id,
                a.created_at,
                json(a),
                a.name,
                enum_text(&a.spec.task),
                source_kind,
                a.params.unwrap_or(0) as i64
            ],
        )?;
        Ok(())
    }

    pub fn get_architecture(&self, id: &str) -> StoreResult<Option<Architecture>> {
        self.conn
            .query_row("SELECT json FROM architectures WHERE id = ?1", [id], |r| {
                from_json(&r.get::<_, String>(0)?)
            })
            .optional()
    }

    pub fn delete_architecture(&self, id: &str) -> StoreResult<bool> {
        Ok(self
            .conn
            .execute("DELETE FROM architectures WHERE id = ?1", [id])?
            > 0)
    }

    pub fn count_architectures(&self) -> StoreResult<u64> {
        count(&self.conn, "SELECT COUNT(*) FROM architectures", [])
    }

    /// Architectures saved without a parameter count (v1), at most 10 000.
    pub fn architectures_without_params(&self) -> StoreResult<Vec<Architecture>> {
        let mut st = self
            .conn
            .prepare("SELECT json FROM architectures WHERE params = 0 LIMIT 10000")?;
        let rows = st.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for j in rows {
            if let Ok(a) = serde_json::from_str::<Architecture>(&j?) {
                out.push(a);
            }
        }
        Ok(out)
    }

    pub fn set_architecture_params(&self, a: &Architecture) -> StoreResult<()> {
        self.conn.execute(
            "UPDATE architectures SET params = ?2, json = ?3 WHERE id = ?1",
            params![a.id, a.params.unwrap_or(0) as i64, json(a)],
        )?;
        Ok(())
    }

    // ── datasets ──

    pub fn insert_dataset(
        &self,
        id: &str,
        name: &str,
        kind: DatasetKind,
        created_at: i64,
    ) -> StoreResult<()> {
        self.conn.execute(
            "INSERT INTO datasets (id, name, kind, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![id, name, json(&kind), created_at],
        )?;
        Ok(())
    }

    /// Inserts a version and updates its dataset's counters.
    pub fn insert_version(&self, v: &DatasetVersion) -> StoreResult<()> {
        self.conn.execute(
            "INSERT INTO dataset_versions (dataset_id, id, created_at, json, label) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![v.dataset_id, v.id, v.created_at, json(v), v.label],
        )?;
        self.conn.execute(
            "UPDATE datasets SET version_count = version_count + 1, latest_vid = ?2,
                 first_vid = COALESCE(first_vid, ?2) WHERE id = ?1",
            params![v.dataset_id, v.id],
        )?;
        Ok(())
    }

    /// A [`DatasetRow`] from [`Store::DATASET_COLS`] starting at column `at`.
    pub fn dataset_row(r: &rusqlite::Row, at: usize) -> rusqlite::Result<DatasetRow> {
        let kind: String = r.get(at + 2)?;
        Ok(DatasetRow {
            id: r.get(at)?,
            name: r.get(at + 1)?,
            kind: from_json(&kind)?,
            created_at: r.get(at + 3)?,
            version_count: r.get(at + 4)?,
            first_vid: r.get(at + 5)?,
            latest_vid: r.get(at + 6)?,
        })
    }

    pub const DATASET_COLS: &str =
        "id, name, kind, created_at, version_count, first_vid, latest_vid";

    pub fn get_dataset(&self, id: &str) -> StoreResult<Option<DatasetRow>> {
        get_dataset(&self.conn, id)
    }

    pub fn get_version(&self, dataset_id: &str, vid: &str) -> StoreResult<Option<DatasetVersion>> {
        get_version(&self.conn, dataset_id, vid)
    }

    /// A version by id, with its dataset id and kind. Content-addressed ids
    /// may be shared by two datasets; the first one is answered.
    pub fn find_version(
        &self,
        vid: &str,
    ) -> StoreResult<Option<(DatasetVersion, String, DatasetKind)>> {
        self.conn
            .query_row(
                "SELECT v.json, d.id, d.kind FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id
                 WHERE v.id = ?1 ORDER BY v.created_at LIMIT 1",
                [vid],
                |r| {
                    let v: String = r.get(0)?;
                    let k: String = r.get(2)?;
                    Ok((from_json(&v)?, r.get(1)?, from_json(&k)?))
                },
            )
            .optional()
    }

    pub fn version_refs(&self, vid: &str) -> StoreResult<u32> {
        self.conn.query_row(
            "SELECT COUNT(*) FROM dataset_versions WHERE id = ?1",
            [vid],
            |r| r.get(0),
        )
    }

    pub fn version_ids_of(&self, dataset_id: &str) -> StoreResult<Vec<String>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT id FROM dataset_versions WHERE dataset_id = ?1")?;
        st.query_map([dataset_id], |r| r.get(0))?.collect()
    }

    /// Whether a run trains on one of the dataset's versions.
    pub fn dataset_in_use(&self, dataset_id: &str) -> StoreResult<bool> {
        self.conn
            .query_row(
                "SELECT 1 FROM runs WHERE dataset_id = ?1 OR (dataset_id = '' AND dataset_version IN
                 (SELECT id FROM dataset_versions WHERE dataset_id = ?1)) LIMIT 1",
                [dataset_id],
                |_| Ok(()),
            )
            .optional()
            .map(|o| o.is_some())
    }

    pub fn delete_dataset(&self, id: &str) -> StoreResult<()> {
        self.conn
            .execute("DELETE FROM dataset_versions WHERE dataset_id = ?1", [id])?;
        self.conn
            .execute("DELETE FROM datasets WHERE id = ?1", [id])?;
        Ok(())
    }

    // ── runs ──

    pub fn save_run(&self, run: &Run, extra: &RunExtra, now: i64) -> StoreResult<()> {
        let search = format!(
            "{}\n{}\n{}\n{}",
            run.name,
            run.id,
            run.hypothesis.as_deref().unwrap_or(""),
            run.error.as_deref().unwrap_or("")
        );
        self.conn.execute(
            "INSERT INTO runs (id, created_at, json, extra, name, state, task, dataset_version, dataset_id,
                               architecture_id, updated_at, search)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
             ON CONFLICT(id) DO UPDATE SET json = ?3, extra = ?4, name = ?5, state = ?6, task = ?7,
                 dataset_version = ?8, dataset_id = ?9, architecture_id = ?10, updated_at = ?11, search = ?12",
            params![
                run.id,
                run.created_at,
                json(run),
                json(extra),
                run.name,
                enum_text(&run.state),
                enum_text(&run.architecture.task),
                run.dataset_version,
                extra.dataset_id.as_deref().unwrap_or(""),
                run.architecture_id.as_deref().unwrap_or(""),
                now,
                search
            ],
        )?;
        let mut add = self.conn.prepare_cached(
            "INSERT OR IGNORE INTO run_members (node_id, run_id, created_at) VALUES (?1, ?2, ?3)",
        )?;
        for m in &run.members {
            add.execute(params![m.node_id, run.id, run.created_at])?;
        }
        // A queued run may drop a member that never trained: forget it.
        let stale: Vec<String> = {
            let mut existing = self
                .conn
                .prepare_cached("SELECT node_id FROM run_members WHERE run_id = ?1")?;
            existing
                .query_map([&run.id], |r| r.get::<_, String>(0))?
                .filter_map(Result::ok)
                .filter(|n| !run.members.iter().any(|m| &m.node_id == n))
                .collect()
        };
        for n in stale {
            self.conn.execute(
                "DELETE FROM run_members WHERE run_id = ?1 AND node_id = ?2",
                params![run.id, n],
            )?;
        }
        Ok(())
    }

    /// Runs not finished (queued, running, paused); a row that no longer
    /// parses is skipped with an error log.
    pub fn load_active_runs(&self) -> StoreResult<Vec<(Run, RunExtra)>> {
        let mut st = self.conn.prepare(
            "SELECT id, json, extra FROM runs WHERE state IN ('queued', 'running', 'paused')
             ORDER BY created_at",
        )?;
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, j, e) = row?;
            match (
                serde_json::from_str::<Run>(&j),
                serde_json::from_str::<RunExtra>(&e),
            ) {
                (Ok(run), Ok(extra)) => out.push((run, extra)),
                (Err(err), _) | (_, Err(err)) => {
                    tracing::error!(run = %id, "skipping a run that does not load: {err}")
                }
            }
        }
        Ok(out)
    }

    pub fn load_run(&self, id: &str) -> StoreResult<Option<(Run, RunExtra)>> {
        load_run(&self.conn, id)
    }

    pub fn count_runs(&self) -> StoreResult<u64> {
        count(&self.conn, "SELECT COUNT(*) FROM runs", [])
    }

    pub fn count_datasets(&self) -> StoreResult<u64> {
        count(&self.conn, "SELECT COUNT(*) FROM datasets", [])
    }

    pub fn delete_run(&self, id: &str) -> StoreResult<()> {
        self.conn.execute(
            "DELETE FROM rollups WHERE series_id IN (SELECT id FROM series WHERE run_id = ?1)",
            [id],
        )?;
        for table in [
            "metrics",
            "series",
            "rounds",
            "round_members",
            "checkpoints",
            "run_members",
        ] {
            self.conn
                .execute(&format!("DELETE FROM {table} WHERE run_id = ?1"), [id])?;
        }
        self.conn.execute("DELETE FROM runs WHERE id = ?1", [id])?;
        self.series_ids.borrow_mut().retain(|k, _| k.0 != id);
        Ok(())
    }

    // ── rounds and checkpoints ──

    pub fn insert_round(&self, run_id: &str, r: &RoundRecord) -> StoreResult<()> {
        let mut outcomes: Vec<String> = r.members.iter().map(|m| enum_text(&m.outcome)).collect();
        outcomes.sort();
        outcomes.dedup();
        self.conn.execute(
            "INSERT OR REPLACE INTO rounds (run_id, round, json, outcomes) VALUES (?1, ?2, ?3, ?4)",
            params![
                run_id,
                r.round,
                json(r),
                format!(",{},", outcomes.join(","))
            ],
        )?;
        let mut st = self.conn.prepare_cached(
            "INSERT OR REPLACE INTO round_members (run_id, node_id, round, outcome) VALUES (?1, ?2, ?3, ?4)",
        )?;
        for m in &r.members {
            st.execute(params![run_id, m.node_id, r.round, enum_text(&m.outcome)])?;
        }
        Ok(())
    }

    pub fn last_round(&self, run_id: &str) -> StoreResult<Option<RoundRecord>> {
        self.conn
            .query_row(
                "SELECT json FROM rounds WHERE run_id = ?1 ORDER BY round DESC LIMIT 1",
                [run_id],
                |r| from_json(&r.get::<_, String>(0)?),
            )
            .optional()
    }

    /// Every round of a run in order (tests and small tools only).
    pub fn list_rounds(&self, run_id: &str) -> StoreResult<Vec<RoundRecord>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT json FROM rounds WHERE run_id = ?1 ORDER BY round")?;
        st.query_map([run_id], |r| from_json(&r.get::<_, String>(0)?))?
            .collect()
    }

    pub fn insert_checkpoint(&self, run_id: &str, c: &Checkpoint, score: f64) -> StoreResult<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO checkpoints (run_id, round, created_at, bytes, eval, score) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                run_id,
                c.round,
                c.created_at,
                c.bytes as i64,
                c.eval.as_ref().map(json),
                score
            ],
        )?;
        Ok(())
    }

    pub fn has_checkpoint(&self, run_id: &str, round: u32) -> StoreResult<bool> {
        has_checkpoint(&self.conn, run_id, round)
    }

    pub fn latest_checkpoint(&self, run_id: &str) -> StoreResult<Option<u32>> {
        latest_checkpoint(&self.conn, run_id)
    }

    pub fn count_checkpoints(&self, run_id: &str) -> StoreResult<u64> {
        count_checkpoints(&self.conn, run_id)
    }

    /// Rounds of the checkpoints that are not a multiple of 5: the ones
    /// thinning may delete (few once thinning started).
    pub fn thinnable_checkpoints(&self, run_id: &str) -> StoreResult<Vec<u32>> {
        let mut st = self.conn.prepare_cached(
            "SELECT round FROM checkpoints WHERE run_id = ?1 AND round % 5 != 0 ORDER BY round",
        )?;
        st.query_map([run_id], |r| r.get(0))?.collect()
    }

    /// `(round, bytes)` of every checkpoint, oldest first.
    pub fn checkpoint_sizes(&self, run_id: &str) -> StoreResult<Vec<(u32, u64)>> {
        let mut st = self.conn.prepare_cached(
            "SELECT round, bytes FROM checkpoints WHERE run_id = ?1 ORDER BY round",
        )?;
        st.query_map([run_id], |r| {
            Ok((r.get(0)?, r.get::<_, i64>(1)?.max(0) as u64))
        })?
        .collect()
    }

    pub fn delete_checkpoint(&self, run_id: &str, round: u32) -> StoreResult<()> {
        self.conn.execute(
            "DELETE FROM checkpoints WHERE run_id = ?1 AND round = ?2",
            params![run_id, round],
        )?;
        Ok(())
    }

    // ── metrics ──

    fn series_id(&self, run: &str, name: &str, node: &str) -> StoreResult<i64> {
        let key = (run.to_string(), name.to_string(), node.to_string());
        if let Some(id) = self.series_ids.borrow().get(&key) {
            return Ok(*id);
        }
        self.conn
            .prepare_cached(
                "INSERT OR IGNORE INTO series (run_id, name, node_key) VALUES (?1, ?2, ?3)",
            )?
            .execute(params![run, name, node])?;
        let id: i64 = self
            .conn
            .prepare_cached(
                "SELECT id FROM series WHERE run_id = ?1 AND name = ?2 AND node_key = ?3",
            )?
            .query_row(params![run, name, node], |r| r.get(0))?;
        let mut cache = self.series_ids.borrow_mut();
        if cache.len() > 100_000 {
            cache.clear();
        }
        cache.insert(key, id);
        Ok(id)
    }

    /// Inserts the points, fills in their `seq` and updates their series and
    /// rollups. Call it inside a transaction.
    pub fn insert_metrics(&self, points: &mut [MetricPoint]) -> StoreResult<()> {
        if points.is_empty() {
            return Ok(());
        }
        let mut series: HashMap<i64, SeriesAdd> = HashMap::new();
        let mut rollups: HashMap<(i64, i64, i64), Agg> = HashMap::new();
        {
            let mut st = self.conn.prepare_cached(
                "INSERT INTO metrics (run_id, node_id, round, step, name, value, t, series_id)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )?;
            for p in points.iter_mut() {
                let sid = self.series_id(&p.run_id, &p.name, p.node_id.as_deref().unwrap_or(""))?;
                let step = p.step.min(i64::MAX as u64) as i64;
                st.execute(params![
                    p.run_id, p.node_id, p.round, step, p.name, p.value, p.t, sid
                ])?;
                let seq = self.conn.last_insert_rowid();
                p.seq = seq as u64;
                let s = series.entry(sid).or_insert(SeriesAdd {
                    points: 0,
                    last_seq: seq,
                    min_step: step,
                    max_step: step,
                });
                s.points += 1;
                s.last_seq = s.last_seq.max(seq);
                s.min_step = s.min_step.min(step);
                s.max_step = s.max_step.max(step);
                for (level, size) in ROLLUP_LEVELS {
                    rollups
                        .entry((sid, level, step / size as i64))
                        .and_modify(|a| a.add(step, p.value, seq))
                        .or_insert_with(|| Agg::new(step, p.value, seq));
                }
            }
        }
        let mut up = self.conn.prepare_cached(
            "UPDATE series SET points = points + ?2, last_seq = max(last_seq, ?3),
                 min_step = min(COALESCE(min_step, ?4), ?4), max_step = max(COALESCE(max_step, ?5), ?5)
             WHERE id = ?1",
        )?;
        for (sid, s) in &series {
            up.execute(params![sid, s.points, s.last_seq, s.min_step, s.max_step])?;
        }
        let mut ru = self.conn.prepare_cached(
            "INSERT INTO rollups (series_id, level, bucket, count, sum, min, max, last_step, last_seq)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(series_id, level, bucket) DO UPDATE SET
                 count = count + excluded.count, sum = sum + excluded.sum,
                 min = min(min, excluded.min), max = max(max, excluded.max),
                 last_step = max(last_step, excluded.last_step), last_seq = max(last_seq, excluded.last_seq)",
        )?;
        for ((sid, level, bucket), a) in &rollups {
            ru.execute(params![
                sid,
                level,
                bucket,
                a.count,
                a.sum,
                a.min,
                a.max,
                a.last_step,
                a.last_seq
            ])?;
        }
        Ok(())
    }

    // ── activity ──

    /// Inserts a line of the activity feed and fills in its `seq`.
    pub fn insert_activity(&self, item: &mut ActivityItem) -> StoreResult<()> {
        self.conn
            .prepare_cached(
                "INSERT INTO activity (t, kind, run_id, node_id, run_name, node_name, data)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?
            .execute(params![
                item.t,
                item.kind,
                item.run_id,
                item.node_id,
                item.run_name,
                item.node_name,
                item.data.to_string()
            ])?;
        item.seq = self.conn.last_insert_rowid() as u64;
        Ok(())
    }
}

// ── reads shared by the writer and the reader connection ──

pub fn get_dataset(conn: &Connection, id: &str) -> StoreResult<Option<DatasetRow>> {
    conn.query_row(
        &format!("SELECT {} FROM datasets WHERE id = ?1", Store::DATASET_COLS),
        [id],
        |r| Store::dataset_row(r, 0),
    )
    .optional()
}

pub fn get_version(
    conn: &Connection,
    dataset_id: &str,
    vid: &str,
) -> StoreResult<Option<DatasetVersion>> {
    conn.query_row(
        "SELECT json FROM dataset_versions WHERE dataset_id = ?1 AND id = ?2",
        [dataset_id, vid],
        |r| from_json(&r.get::<_, String>(0)?),
    )
    .optional()
}

pub fn has_checkpoint(conn: &Connection, run_id: &str, round: u32) -> StoreResult<bool> {
    conn.query_row(
        "SELECT 1 FROM checkpoints WHERE run_id = ?1 AND round = ?2",
        params![run_id, round],
        |_| Ok(()),
    )
    .optional()
    .map(|o| o.is_some())
}

pub fn latest_checkpoint(conn: &Connection, run_id: &str) -> StoreResult<Option<u32>> {
    conn.query_row(
        "SELECT MAX(round) FROM checkpoints WHERE run_id = ?1",
        [run_id],
        |r| r.get(0),
    )
}

pub fn count_checkpoints(conn: &Connection, run_id: &str) -> StoreResult<u64> {
    count(
        conn,
        "SELECT COUNT(*) FROM checkpoints WHERE run_id = ?1",
        [run_id],
    )
}

/// A `SELECT COUNT(*)`.
pub fn count(conn: &Connection, sql: &str, args: impl rusqlite::Params) -> StoreResult<u64> {
    conn.query_row(sql, args, |r| r.get::<_, i64>(0))
        .map(|n| n.max(0) as u64)
}

pub fn load_run(conn: &Connection, id: &str) -> StoreResult<Option<(Run, RunExtra)>> {
    conn.query_row("SELECT json, extra FROM runs WHERE id = ?1", [id], |r| {
        let j: String = r.get(0)?;
        let e: String = r.get(1)?;
        Ok((from_json(&j)?, from_json(&e)?))
    })
    .optional()
}

pub fn run_exists(conn: &Connection, id: &str) -> StoreResult<bool> {
    conn.query_row("SELECT 1 FROM runs WHERE id = ?1", [id], |_| Ok(()))
        .optional()
        .map(|o| o.is_some())
}

pub fn get_round(conn: &Connection, run_id: &str, round: u32) -> StoreResult<Option<RoundRecord>> {
    conn.query_row(
        "SELECT json FROM rounds WHERE run_id = ?1 AND round = ?2",
        params![run_id, round],
        |r| from_json(&r.get::<_, String>(0)?),
    )
    .optional()
}

/// A [`Checkpoint`] from `round, created_at, bytes, eval` starting at `at`.
pub fn checkpoint_row(r: &rusqlite::Row, at: usize) -> rusqlite::Result<Checkpoint> {
    let eval: Option<String> = r.get(at + 3)?;
    Ok(Checkpoint {
        round: r.get(at)?,
        created_at: r.get(at + 1)?,
        bytes: r.get::<_, i64>(at + 2)? as u64,
        eval: eval.map(|e| from_json::<EvalReport>(&e)).transpose()?,
    })
}

pub fn query_metrics(
    conn: &Connection,
    run_id: &str,
    since: u64,
    names: &[String],
    node: Option<&str>,
    limit: u32,
) -> StoreResult<Vec<MetricPoint>> {
    let mut sql = String::from(
        "SELECT seq, run_id, node_id, round, step, name, value, t FROM metrics WHERE run_id = ?1 AND seq > ?2",
    );
    let mut args: Vec<rusqlite::types::Value> = vec![
        run_id.to_string().into(),
        (since.min(i64::MAX as u64) as i64).into(),
    ];
    if let Some(n) = node {
        sql.push_str(&format!(" AND node_id = ?{}", args.len() + 1));
        args.push(n.to_string().into());
    }
    if !names.is_empty() {
        let marks: Vec<String> = (0..names.len())
            .map(|i| format!("?{}", args.len() + 1 + i))
            .collect();
        sql.push_str(&format!(" AND name IN ({})", marks.join(",")));
        args.extend(names.iter().map(|n| n.clone().into()));
    }
    sql.push_str(&format!(" ORDER BY seq LIMIT {limit}"));
    let mut st = conn.prepare(&sql)?;
    st.query_map(rusqlite::params_from_iter(args), |r| {
        Ok(MetricPoint {
            seq: r.get::<_, i64>(0)? as u64,
            run_id: r.get(1)?,
            node_id: r.get(2)?,
            round: r.get(3)?,
            step: r.get::<_, i64>(4)? as u64,
            name: r.get(5)?,
            value: r.get(6)?,
            t: r.get(7)?,
        })
    })?
    .collect()
}
