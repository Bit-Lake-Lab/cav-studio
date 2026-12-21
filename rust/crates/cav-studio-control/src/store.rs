//! The control's SQLite store (`<data-dir>/control.db`).
//!
//! Records are kept as JSON of the proto types in one column, with the
//! columns needed for lookups beside them. Blobs (datasets, vocabularies,
//! weights) live in files; see [`crate::paths`].

use std::path::Path;

use cav_studio_proto::{
    Architecture, Checkpoint, DatasetKind, DatasetVersion, EvalReport, MetricPoint, Node,
    RoundRecord, Run,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

pub type StoreResult<T> = rusqlite::Result<T>;

const SCHEMA: &str = r#"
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
}

pub struct Store {
    conn: Connection,
}

fn json<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).expect("proto types serialize")
}

fn from_json<T: for<'de> Deserialize<'de>>(s: &str) -> StoreResult<T> {
    serde_json::from_str(s).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(e))
    })
}

impl Store {
    pub fn open(path: &Path) -> StoreResult<Store> {
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(SCHEMA)?;
        Ok(Store { conn })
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

    fn code_row(r: &rusqlite::Row) -> rusqlite::Result<CodeRow> {
        let labels: String = r.get(2)?;
        let used_by: String = r.get(7)?;
        Ok(CodeRow {
            hash: r.get(0)?,
            prefix: r.get(1)?,
            labels: from_json(&labels)?,
            created_at: r.get(3)?,
            expires_at: r.get(4)?,
            max_uses: r.get(5)?,
            uses: r.get(6)?,
            used_by: from_json(&used_by)?,
            last_used_at: r.get(8)?,
            revoked: r.get(9)?,
        })
    }

    const CODE_COLS: &str = "hash, prefix, labels, created_at, expires_at, max_uses, uses, used_by, last_used_at, revoked";

    pub fn code_by_hash(&self, hash: &str) -> StoreResult<Option<CodeRow>> {
        self.conn
            .query_row(
                &format!(
                    "SELECT {} FROM enroll_codes WHERE hash = ?1",
                    Self::CODE_COLS
                ),
                [hash],
                Self::code_row,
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

    /// Codes not revoked that are still usable or were used or created after `since`.
    pub fn list_codes(&self, now: i64, since: i64) -> StoreResult<Vec<CodeRow>> {
        let mut st = self.conn.prepare_cached(&format!(
            "SELECT {} FROM enroll_codes WHERE revoked = 0 AND
             ((expires_at > ?1 AND uses < max_uses) OR created_at > ?2 OR last_used_at > ?2)
             ORDER BY created_at DESC",
            Self::CODE_COLS
        ))?;
        st.query_map(params![now, since], Self::code_row)?.collect()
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

    pub fn load_nodes(&self) -> StoreResult<Vec<NodeRow>> {
        let mut st = self
            .conn
            .prepare("SELECT json, token_hash, revoked, draining FROM nodes")?;
        st.query_map([], |r| {
            let j: String = r.get(0)?;
            Ok(NodeRow {
                node: from_json(&j)?,
                token_hash: r.get(1)?,
                revoked: r.get(2)?,
                draining: r.get(3)?,
            })
        })?
        .collect()
    }

    // ── architectures ──

    pub fn insert_architecture(&self, a: &Architecture) -> StoreResult<()> {
        self.conn.execute(
            "INSERT INTO architectures (id, created_at, json) VALUES (?1, ?2, ?3)",
            params![a.id, a.created_at, json(a)],
        )?;
        Ok(())
    }

    pub fn list_architectures(&self) -> StoreResult<Vec<Architecture>> {
        let mut st = self
            .conn
            .prepare("SELECT json FROM architectures ORDER BY created_at DESC")?;
        st.query_map([], |r| from_json(&r.get::<_, String>(0)?))?
            .collect()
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

    pub fn insert_version(&self, v: &DatasetVersion) -> StoreResult<()> {
        self.conn.execute(
            "INSERT INTO dataset_versions (dataset_id, id, created_at, json) VALUES (?1, ?2, ?3, ?4)",
            params![v.dataset_id, v.id, v.created_at, json(v)],
        )?;
        Ok(())
    }

    /// `(id, name, kind, created_at)` of every dataset, newest first.
    pub fn list_datasets(&self) -> StoreResult<Vec<(String, String, DatasetKind, i64)>> {
        let mut st = self
            .conn
            .prepare("SELECT id, name, kind, created_at FROM datasets ORDER BY created_at DESC")?;
        st.query_map([], |r| {
            let kind: String = r.get(2)?;
            Ok((r.get(0)?, r.get(1)?, from_json(&kind)?, r.get(3)?))
        })?
        .collect()
    }

    pub fn get_dataset(&self, id: &str) -> StoreResult<Option<(String, String, DatasetKind, i64)>> {
        self.conn
            .query_row(
                "SELECT id, name, kind, created_at FROM datasets WHERE id = ?1",
                [id],
                |r| {
                    let kind: String = r.get(2)?;
                    Ok((r.get(0)?, r.get(1)?, from_json(&kind)?, r.get(3)?))
                },
            )
            .optional()
    }

    pub fn versions_of(&self, dataset_id: &str) -> StoreResult<Vec<DatasetVersion>> {
        let mut st = self.conn.prepare_cached(
            "SELECT json FROM dataset_versions WHERE dataset_id = ?1 ORDER BY created_at, rowid",
        )?;
        st.query_map([dataset_id], |r| from_json(&r.get::<_, String>(0)?))?
            .collect()
    }

    /// A version by id, with the kind of its dataset. Content-addressed ids
    /// may be shared by two datasets; the first one is answered.
    pub fn find_version(&self, vid: &str) -> StoreResult<Option<(DatasetVersion, DatasetKind)>> {
        self.conn
            .query_row(
                "SELECT v.json, d.kind FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id
                 WHERE v.id = ?1 ORDER BY v.created_at LIMIT 1",
                [vid],
                |r| {
                    let v: String = r.get(0)?;
                    let k: String = r.get(1)?;
                    Ok((from_json(&v)?, from_json(&k)?))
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

    pub fn delete_dataset(&self, id: &str) -> StoreResult<()> {
        self.conn
            .execute("DELETE FROM dataset_versions WHERE dataset_id = ?1", [id])?;
        self.conn
            .execute("DELETE FROM datasets WHERE id = ?1", [id])?;
        Ok(())
    }

    // ── runs ──

    pub fn save_run(&self, run: &Run, extra: &RunExtra) -> StoreResult<()> {
        self.conn.execute(
            "INSERT INTO runs (id, created_at, json, extra) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(id) DO UPDATE SET json = ?3, extra = ?4",
            params![run.id, run.created_at, json(run), json(extra)],
        )?;
        Ok(())
    }

    pub fn load_runs(&self) -> StoreResult<Vec<(Run, RunExtra)>> {
        let mut st = self
            .conn
            .prepare("SELECT json, extra FROM runs ORDER BY created_at")?;
        st.query_map([], |r| {
            let j: String = r.get(0)?;
            let e: String = r.get(1)?;
            Ok((from_json(&j)?, from_json(&e)?))
        })?
        .collect()
    }

    pub fn delete_run(&self, id: &str) -> StoreResult<()> {
        for table in ["metrics", "rounds", "checkpoints"] {
            self.conn
                .execute(&format!("DELETE FROM {table} WHERE run_id = ?1"), [id])?;
        }
        self.conn.execute("DELETE FROM runs WHERE id = ?1", [id])?;
        Ok(())
    }

    // ── rounds and checkpoints ──

    pub fn insert_round(&self, run_id: &str, r: &RoundRecord) -> StoreResult<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO rounds (run_id, round, json) VALUES (?1, ?2, ?3)",
            params![run_id, r.round, json(r)],
        )?;
        Ok(())
    }

    pub fn list_rounds(&self, run_id: &str) -> StoreResult<Vec<RoundRecord>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT json FROM rounds WHERE run_id = ?1 ORDER BY round")?;
        st.query_map([run_id], |r| from_json(&r.get::<_, String>(0)?))?
            .collect()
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

    pub fn insert_checkpoint(&self, run_id: &str, c: &Checkpoint) -> StoreResult<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO checkpoints (run_id, round, created_at, bytes, eval) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![run_id, c.round, c.created_at, c.bytes as i64, c.eval.as_ref().map(json)],
        )?;
        Ok(())
    }

    pub fn list_checkpoints(&self, run_id: &str) -> StoreResult<Vec<Checkpoint>> {
        let mut st = self.conn.prepare_cached(
            "SELECT round, created_at, bytes, eval FROM checkpoints WHERE run_id = ?1 ORDER BY round",
        )?;
        st.query_map([run_id], |r| {
            let eval: Option<String> = r.get(3)?;
            Ok(Checkpoint {
                round: r.get(0)?,
                created_at: r.get(1)?,
                bytes: r.get::<_, i64>(2)? as u64,
                eval: eval.map(|e| from_json::<EvalReport>(&e)).transpose()?,
            })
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

    /// Inserts the points and fills in their `seq`.
    pub fn insert_metrics(&self, points: &mut [MetricPoint]) -> StoreResult<()> {
        let mut st = self.conn.prepare_cached(
            "INSERT INTO metrics (run_id, node_id, round, step, name, value, t) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )?;
        for p in points.iter_mut() {
            st.execute(params![
                p.run_id,
                p.node_id,
                p.round,
                p.step as i64,
                p.name,
                p.value,
                p.t
            ])?;
            p.seq = self.conn.last_insert_rowid() as u64;
        }
        Ok(())
    }

    pub fn query_metrics(
        &self,
        run_id: &str,
        since: u64,
        names: &[String],
        node: Option<&str>,
        limit: u32,
    ) -> StoreResult<Vec<MetricPoint>> {
        let mut sql = String::from(
            "SELECT seq, run_id, node_id, round, step, name, value, t FROM metrics WHERE run_id = ?1 AND seq > ?2",
        );
        let mut args: Vec<rusqlite::types::Value> =
            vec![run_id.to_string().into(), (since as i64).into()];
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
        let mut st = self.conn.prepare(&sql)?;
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
}
