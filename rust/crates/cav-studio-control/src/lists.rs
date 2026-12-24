//! The list endpoints of docs/API.md, each a [`Page`].
//!
//! Lists of the store read through the reader connection. A filter goes to
//! SQL only when an index has it as prefix of the sort (`task` with
//! `-created`…), so SQLite never walks a big table looking for rare rows;
//! the other filters and `q` are checked in Rust within the scan budget of
//! [`crate::page::scan`]. Nodes, labels and templates are small and live in
//! memory.

use std::collections::BTreeSet;

use cav_studio_proto::{
    ActivityItem, Architecture, Checkpoint, Dataset, DatasetVersion, EngineKind, EnrollCode, Node,
    Page, PretrainedBase, RoundRecord, Run, Template,
};
use rusqlite::Connection;
use rusqlite::types::Value as SqlValue;

use crate::engine::Lang;
use crate::engines;
use crate::error::{ApiErr, ApiResult};
use crate::page::{
    Key, ListParams, Order, Scanned, Sort, encode_cursor, page_in_memory, scan, text_matches,
};
use crate::state::{App, Counts};
use crate::store::{self, DatasetRow, Store, enum_text, from_json};

const TASKS: &[&str] = &[
    "embedding_sgns",
    "embedding_contrastive",
    "classifier",
    "causal_lm",
    "image_classifier",
    "image_diffusion",
    "speech_to_text",
];
const RUN_STATES: &[&str] = &[
    "queued",
    "running",
    "paused",
    "completed",
    "failed",
    "stopped",
];

fn page_of<T>(s: Scanned<T>, sort: &Sort, total: Option<u64>) -> Page<T> {
    Page {
        items: s.items,
        next_cursor: s.next.map(|a| encode_cursor(sort, &a)),
        total,
    }
}

/// Fixed order of a list without `?sort=`.
fn fixed(name: &str, desc: bool) -> Sort {
    Sort {
        name: name.to_string(),
        desc,
    }
}

/// `WHERE` clauses and their arguments.
#[derive(Default)]
struct Filter {
    clauses: Vec<String>,
    args: Vec<SqlValue>,
}

impl Filter {
    fn add(&mut self, clause: &str, args: impl IntoIterator<Item = SqlValue>) {
        self.clauses.push(clause.to_string());
        self.args.extend(args);
    }
    fn sql(&self, from: &str) -> String {
        if self.clauses.is_empty() {
            format!("FROM {from} WHERE 1 = 1")
        } else {
            format!("FROM {from} WHERE {}", self.clauses.join(" AND "))
        }
    }
}

fn text(s: &str) -> SqlValue {
    SqlValue::Text(s.to_string())
}

// ───────────────────────────── enrollment codes ─────────────────────────────

/// Used and expired codes stay listed this long when no `state` is asked.
const RECENT_MS: i64 = 24 * 3600 * 1000;

pub fn codes(app: &App, p: &ListParams) -> ApiResult<Page<EnrollCode>> {
    let states = p.list_of("state", &["active", "used", "expired"])?;
    let sort = fixed("created", true);
    let after = p.after(&sort)?;
    let now = crate::util::now_ms();
    let mut f = Filter::default();
    f.add("revoked = 0", []);
    if states.is_empty() {
        f.add(
            "((expires_at > ? AND uses < max_uses) OR created_at > ? OR last_used_at > ?)",
            [
                now.into(),
                (now - RECENT_MS).into(),
                (now - RECENT_MS).into(),
            ],
        );
    } else {
        let mut ors = Vec::new();
        let mut args = Vec::new();
        for s in &states {
            match s.as_str() {
                "active" => {
                    ors.push("(expires_at > ? AND uses < max_uses)");
                    args.push(now.into());
                }
                "used" => ors.push("(uses >= max_uses)"),
                _ => {
                    ors.push("(expires_at <= ? AND uses < max_uses)");
                    args.push(now.into());
                }
            }
        }
        f.add(&format!("({})", ors.join(" OR ")), args);
    }
    let from_where = f.sql("enroll_codes");
    let conn = app.read();
    // Codes expire: the table stays small, so counting it is cheap.
    let total = if p.q.is_none() {
        Some(store::count(
            &conn,
            &format!("SELECT COUNT(*) {from_where}"),
            rusqlite::params_from_iter(f.args.clone()),
        )?)
    } else {
        None
    };
    let order = Order {
        key: "created_at",
        id: "rowid",
        desc: true,
    };
    let scanned = scan(
        &conn,
        Store::CODE_COLS,
        &from_where,
        f.args,
        &order,
        after.as_ref(),
        p.limit,
        p.q.is_some(),
        |r| {
            let c = Store::code_row(r, 2)?;
            if let Some(q) = &p.q
                && !text_matches(q, &[&c.prefix, &c.labels.join(" "), &c.used_by.join(" ")])
            {
                return Ok(None);
            }
            Ok(Some(crate::nodes::code_view(&c, None)))
        },
    )?;
    Ok(page_of(scanned, &sort, total))
}

// ───────────────────────────── nodes and labels ─────────────────────────────

/// Best throughput of a node in GFLOPS (sort key `gflops`).
pub fn node_gflops(n: &Node) -> f64 {
    let mut best = n.calibration.as_ref().map(|c| c.cpu_gflops).unwrap_or(0.0);
    if let Some(t) = n.calibration.as_ref().and_then(|c| c.accelerator_tflops) {
        best = best.max(t * 1000.0);
    }
    for d in n.engines.iter().flat_map(|e| &e.devices) {
        if let Some(t) = d.tflops {
            best = best.max(t * 1000.0);
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

pub fn nodes(app: &App, p: &ListParams) -> ApiResult<Page<Node>> {
    let states = p.list_of(
        "state",
        &["online", "busy", "draining", "offline", "revoked"],
    )?;
    let labels = p.list("label");
    let wanted: Vec<EngineKind> = p
        .list_of("engine", &["native", "pytorch"])?
        .iter()
        .map(|e| {
            if e == "pytorch" {
                EngineKind::Pytorch
            } else {
                EngineKind::Native
            }
        })
        .collect();
    let accelerator = p.bool("accelerator")?;
    let container = p.bool("container")?;
    let sort = p.sort(&["name", "last_seen", "gflops", "enrolled"], "name")?;
    let after = p.after(&sort)?;
    let g = app.lock();
    let mut items = Vec::new();
    for id in g.nodes.keys() {
        let Some(n) = g.node_view(id) else { continue };
        if !states.is_empty() && !states.contains(&enum_text(&n.state)) {
            continue;
        }
        if !labels.is_empty() && !labels.iter().any(|l| n.labels.contains(l)) {
            continue;
        }
        if !wanted.is_empty() && !wanted.iter().any(|k| engines::has_engine(&n, *k)) {
            continue;
        }
        if accelerator.is_some_and(|a| engines::has_accelerator(&n) != a) {
            continue;
        }
        if container.is_some_and(|c| n.hardware.container != c) {
            continue;
        }
        if let Some(q) = &p.q
            && !text_matches(
                q,
                &[
                    &n.name,
                    &n.id,
                    &n.hardware.hostname,
                    &n.labels.join(" "),
                    &n.hardware.os,
                    &n.hardware.arch,
                ],
            )
        {
            continue;
        }
        let key = match sort.name.as_str() {
            "name" => Key::Text(n.name.to_lowercase()),
            "last_seen" => Key::Int(n.last_seen),
            "gflops" => Key::Real(node_gflops(&n)),
            _ => Key::Int(n.enrolled_at),
        };
        items.push((key, Key::Text(n.id.clone()), n));
    }
    Ok(page_in_memory(items, &sort, after.as_ref(), p.limit))
}

/// Labels of the nodes not revoked and of the codes still usable.
pub fn labels(app: &App, p: &ListParams) -> ApiResult<Page<String>> {
    let sort = fixed("name", false);
    let after = p.after(&sort)?;
    let mut set: BTreeSet<String> = {
        let g = app.lock();
        g.nodes
            .values()
            .filter(|n| !n.revoked)
            .flat_map(|n| n.node.labels.iter().cloned())
            .collect()
    };
    {
        let conn = app.read();
        let mut st = conn.prepare_cached(
            "SELECT labels FROM enroll_codes WHERE revoked = 0 AND expires_at > ?1 AND uses < max_uses",
        )?;
        let rows = st.query_map([crate::util::now_ms()], |r| r.get::<_, String>(0))?;
        for l in rows {
            let l: Vec<String> = from_json(&l?)?;
            set.extend(l);
        }
    }
    let items = set
        .into_iter()
        .filter(|l| p.q.as_ref().is_none_or(|q| text_matches(q, &[l])))
        .map(|l| (Key::Text(l.to_lowercase()), Key::Text(l.clone()), l))
        .collect();
    Ok(page_in_memory(items, &sort, after.as_ref(), p.limit))
}

// ───────────────────────────── templates ─────────────────────────────

pub fn templates(app: &App, p: &ListParams, lang: Lang) -> ApiResult<Page<Template>> {
    let families = p.list_of(
        "family",
        &[
            "embedding",
            "classifier",
            "llm",
            "moe",
            "ssm",
            "encoder",
            "vision",
            "audio",
            "diffusion",
        ],
    )?;
    let tasks = p.list_of("task", TASKS)?;
    let trainable = p.bool("trainable")?;
    let sort = p.sort(&["catalog", "params", "title"], "catalog")?;
    let after = p.after(&sort)?;
    let items = app
        .engine
        .templates(lang)
        .into_iter()
        .enumerate()
        .filter(|(_, t)| families.is_empty() || families.contains(&enum_text(&t.family)))
        .filter(|(_, t)| tasks.is_empty() || tasks.contains(&enum_text(&t.spec.task)))
        .filter(|(_, t)| trainable.is_none_or(|w| w == !t.trainable_with.is_empty()))
        .filter(|(_, t)| {
            p.q.as_ref().is_none_or(|q| {
                text_matches(q, &[&t.id, &t.title, &t.description, &t.tags.join(" ")])
            })
        })
        .map(|(i, t)| {
            let key = match sort.name.as_str() {
                "params" => Key::Int(t.params.min(i64::MAX as u64) as i64),
                "title" => Key::Text(t.title.to_lowercase()),
                _ => Key::Int(i as i64),
            };
            (key, Key::Text(t.id.clone()), t)
        })
        .collect();
    Ok(page_in_memory(items, &sort, after.as_ref(), p.limit))
}

// ───────────────────────────── pretrained bases ─────────────────────────────

/// `task` keeps the bases that can start that task.
pub fn bases(app: &App, p: &ListParams) -> ApiResult<Page<PretrainedBase>> {
    let tasks = p.list_of("task", TASKS)?;
    let sort = p.sort(&["created", "name", "params"], "-created")?;
    let after = p.after(&sort)?;
    let items = crate::bases::all(app)
        .into_iter()
        .filter(|b| tasks.is_empty() || b.specs.iter().any(|s| tasks.contains(&enum_text(&s.task))))
        .filter(|b| {
            p.q.as_ref()
                .is_none_or(|q| text_matches(q, &[&b.id, &b.name, &b.model_type]))
        })
        .map(|b| {
            let key = match sort.name.as_str() {
                "params" => Key::Int(b.params.min(i64::MAX as u64) as i64),
                "name" => Key::Text(b.name.to_lowercase()),
                _ => Key::Int(b.created_at),
            };
            (key, Key::Text(b.id.clone()), b)
        })
        .collect();
    Ok(page_in_memory(items, &sort, after.as_ref(), p.limit))
}

// ───────────────────────────── architectures ─────────────────────────────

pub fn architectures(app: &App, p: &ListParams) -> ApiResult<Page<Architecture>> {
    let tasks = p.list_of("task", TASKS)?;
    let sources = p.list_of("source", &["template", "user", "import", "fork"])?;
    let sort = p.sort(&["created", "name", "params"], "-created")?;
    let after = p.after(&sort)?;
    let key = match sort.name.as_str() {
        "created" => "created_at",
        "name" => "lower(name)",
        _ => "params",
    };
    let mut f = Filter::default();
    let mut rust_tasks = tasks.clone();
    let mut rust_sources = sources.clone();
    if sort.name == "created" && tasks.len() == 1 {
        f.add("task = ?", [text(&tasks[0])]);
        rust_tasks.clear();
    } else if sort.name == "created" && sources.len() == 1 {
        f.add("source_kind = ?", [text(&sources[0])]);
        rust_sources.clear();
    }
    let filtered = p.q.is_some() || !rust_tasks.is_empty() || !rust_sources.is_empty();
    let total = (p.q.is_none() && tasks.is_empty() && sources.is_empty())
        .then(|| Counts::get(&app.counts.architectures));
    let order = Order {
        key,
        id: "id",
        desc: sort.desc,
    };
    let conn = app.read();
    let scanned = scan(
        &conn,
        "json, task, source_kind, name, id",
        &f.sql("architectures"),
        f.args,
        &order,
        after.as_ref(),
        p.limit,
        filtered,
        |r| {
            let task: String = r.get(3)?;
            let source: String = r.get(4)?;
            if !rust_tasks.is_empty() && !rust_tasks.contains(&task) {
                return Ok(None);
            }
            if !rust_sources.is_empty() && !rust_sources.contains(&source) {
                return Ok(None);
            }
            if let Some(q) = &p.q {
                let name: String = r.get(5)?;
                let id: String = r.get(6)?;
                if !text_matches(q, &[&name, &id, &source]) {
                    return Ok(None);
                }
            }
            Ok(Some(from_json::<Architecture>(&r.get::<_, String>(2)?)?))
        },
    )?;
    Ok(page_of(scanned, &sort, total))
}

// ───────────────────────────── datasets ─────────────────────────────

/// A dataset with its first and latest versions.
pub fn dataset_of(conn: &Connection, row: DatasetRow) -> ApiResult<Dataset> {
    let version = |vid: &Option<String>| -> ApiResult<Option<DatasetVersion>> {
        Ok(match vid {
            Some(v) => store::get_version(conn, &row.id, v)?,
            None => None,
        })
    };
    let first = version(&row.first_vid)?;
    let latest = if row.latest_vid == row.first_vid {
        first.clone()
    } else {
        version(&row.latest_vid)?
    };
    Ok(Dataset {
        id: row.id,
        name: row.name,
        kind: row.kind,
        created_at: row.created_at,
        version_count: row.version_count,
        latest,
        first,
    })
}

pub fn datasets(app: &App, p: &ListParams) -> ApiResult<Page<Dataset>> {
    let kinds = p.list_of("kind", &["text", "pairs", "labeled"])?;
    let sort = p.sort(&["created", "name"], "-created")?;
    let after = p.after(&sort)?;
    let mut f = Filter::default();
    // `kind` holds the JSON of the enum (`"text"`).
    let mut rust_kinds: Vec<String> = kinds.iter().map(|k| format!("\"{k}\"")).collect();
    if sort.name == "created" && kinds.len() == 1 {
        f.add("kind = ?", [text(&rust_kinds[0])]);
        rust_kinds.clear();
    }
    let filtered = p.q.is_some() || !rust_kinds.is_empty();
    let total = (p.q.is_none() && kinds.is_empty()).then(|| Counts::get(&app.counts.datasets));
    let order = Order {
        key: if sort.name == "created" {
            "created_at"
        } else {
            "lower(name)"
        },
        id: "id",
        desc: sort.desc,
    };
    let conn = app.read();
    let scanned = scan(
        &conn,
        Store::DATASET_COLS,
        &f.sql("datasets"),
        f.args,
        &order,
        after.as_ref(),
        p.limit,
        filtered,
        |r| {
            let kind: String = r.get(4)?;
            if !rust_kinds.is_empty() && !rust_kinds.contains(&kind) {
                return Ok(None);
            }
            let row = Store::dataset_row(r, 2)?;
            if let Some(q) = &p.q
                && !text_matches(q, &[&row.name, &row.id])
            {
                return Ok(None);
            }
            Ok(Some(row))
        },
    )?;
    let items = scanned
        .items
        .into_iter()
        .map(|row| dataset_of(&conn, row))
        .collect::<ApiResult<Vec<_>>>()?;
    Ok(page_of(
        Scanned {
            items,
            next: scanned.next,
        },
        &sort,
        total,
    ))
}

pub fn versions(app: &App, dataset_id: &str, p: &ListParams) -> ApiResult<Page<DatasetVersion>> {
    let sort = p.sort(&["created"], "-created")?;
    let after = p.after(&sort)?;
    let conn = app.read();
    let row = store::get_dataset(&conn, dataset_id)?
        .ok_or_else(|| ApiErr::not_found(format!("dataset {dataset_id}")))?;
    let mut f = Filter::default();
    f.add("dataset_id = ?", [text(dataset_id)]);
    let order = Order {
        key: "created_at",
        id: "id",
        desc: sort.desc,
    };
    let scanned = scan(
        &conn,
        "json, label",
        &f.sql("dataset_versions"),
        f.args,
        &order,
        after.as_ref(),
        p.limit,
        p.q.is_some(),
        |r| {
            if let Some(q) = &p.q {
                let label: String = r.get(3)?;
                let id: String = r.get(1)?;
                if !text_matches(q, &[&label, &id]) {
                    return Ok(None);
                }
            }
            Ok(Some(from_json::<DatasetVersion>(&r.get::<_, String>(2)?)?))
        },
    )?;
    let total = p.q.is_none().then_some(row.version_count as u64);
    Ok(page_of(scanned, &sort, total))
}

// ───────────────────────────── runs ─────────────────────────────

pub fn runs(app: &App, p: &ListParams) -> ApiResult<Page<Run>> {
    let states = p.list_of("state", RUN_STATES)?;
    let tasks = p.list_of("task", TASKS)?;
    let datasets = p.list("dataset");
    let nodes = p.list("node");
    let archs = p.list("architecture");
    let sort = p.sort(&["created", "name", "updated"], "-created")?;
    let after = p.after(&sort)?;
    let mut f = Filter::default();
    let mut from = "runs r";
    let mut order = Order {
        key: match sort.name.as_str() {
            "created" => "r.created_at",
            "name" => "lower(r.name)",
            _ => "r.updated_at",
        },
        id: "r.id",
        desc: sort.desc,
    };
    // One equality filter may go to SQL when an index has it before the
    // creation time; the others are checked on the scanned rows.
    let (mut rust_states, mut rust_tasks, mut rust_datasets, mut rust_nodes, mut rust_archs) = (
        states.clone(),
        tasks.clone(),
        datasets.clone(),
        nodes.clone(),
        archs.clone(),
    );
    if sort.name == "created" {
        if nodes.len() == 1 {
            from = "run_members m JOIN runs r ON r.id = m.run_id";
            f.add("m.node_id = ?", [text(&nodes[0])]);
            order.key = "m.created_at";
            order.id = "m.run_id";
            rust_nodes.clear();
        } else if states.len() == 1 {
            f.add("r.state = ?", [text(&states[0])]);
            rust_states.clear();
        } else if datasets.len() == 1 {
            f.add("r.dataset_id = ?", [text(&datasets[0])]);
            rust_datasets.clear();
        } else if archs.len() == 1 {
            f.add("r.architecture_id = ?", [text(&archs[0])]);
            rust_archs.clear();
        } else if tasks.len() == 1 {
            f.add("r.task = ?", [text(&tasks[0])]);
            rust_tasks.clear();
        }
    }
    let filtered = p.q.is_some()
        || !rust_states.is_empty()
        || !rust_tasks.is_empty()
        || !rust_datasets.is_empty()
        || !rust_nodes.is_empty()
        || !rust_archs.is_empty();
    let unfiltered = p.q.is_none()
        && states.is_empty()
        && tasks.is_empty()
        && datasets.is_empty()
        && nodes.is_empty()
        && archs.is_empty();
    let total = unfiltered.then(|| Counts::get(&app.counts.runs));
    let node_marks: Vec<String> = rust_nodes
        .iter()
        .map(|n| format!("\"node_id\":{}", serde_json::Value::from(n.as_str())))
        .collect();
    let scanned = {
        let conn = app.read();
        scan(
            &conn,
            "r.json, r.state, r.task, r.dataset_id, r.architecture_id, r.search",
            &f.sql(from),
            f.args,
            &order,
            after.as_ref(),
            p.limit,
            filtered,
            |r| {
                let col = |i: usize| r.get::<_, String>(i);
                if !rust_states.is_empty() && !rust_states.contains(&col(3)?) {
                    return Ok(None);
                }
                if !rust_tasks.is_empty() && !rust_tasks.contains(&col(4)?) {
                    return Ok(None);
                }
                if !rust_datasets.is_empty() && !rust_datasets.contains(&col(5)?) {
                    return Ok(None);
                }
                if !rust_archs.is_empty() && !rust_archs.contains(&col(6)?) {
                    return Ok(None);
                }
                if let Some(q) = &p.q
                    && !text_matches(q, &[&col(7)?])
                {
                    return Ok(None);
                }
                let json = col(2)?;
                if !node_marks.is_empty() && !node_marks.iter().any(|m| json.contains(m.as_str())) {
                    return Ok(None);
                }
                Ok(Some(from_json::<Run>(&json)?))
            },
        )?
    };
    // The coordinator's copy is the freshest.
    let items = {
        let g = app.lock();
        scanned
            .items
            .into_iter()
            .map(|run| match g.runs.get(&run.id) {
                Some(rt) => rt.run.clone(),
                None => run,
            })
            .collect()
    };
    Ok(page_of(
        Scanned {
            items,
            next: scanned.next,
        },
        &sort,
        total,
    ))
}

/// Rounds completed by a run, or 404.
fn run_rounds(app: &App, run_id: &str) -> ApiResult<u32> {
    if let Some(r) = app.lock().runs.get(run_id) {
        return Ok(r.run.round);
    }
    store::load_run(&app.read(), run_id)?
        .map(|(r, _)| r.round)
        .ok_or_else(|| ApiErr::not_found(format!("run {run_id}")))
}

pub fn rounds(app: &App, run_id: &str, p: &ListParams) -> ApiResult<Page<RoundRecord>> {
    let completed = run_rounds(app, run_id)?;
    let node = p.get("node").map(String::from);
    let outcomes = p.list_of("outcome", &["done", "dropped", "failed", "timeout"])?;
    let sort = p.sort(&["round"], "-round")?;
    let after = p.after(&sort)?;
    let mut f = Filter::default();
    let (from, order, cols) = match &node {
        Some(n) => {
            f.add("m.run_id = ?", [text(run_id)]);
            f.add("m.node_id = ?", [text(n)]);
            (
                "round_members m JOIN rounds r ON r.run_id = m.run_id AND r.round = m.round",
                Order {
                    key: "m.round",
                    id: "m.round",
                    desc: sort.desc,
                },
                "r.json, ',' || m.outcome || ','",
            )
        }
        None => {
            f.add("r.run_id = ?", [text(run_id)]);
            (
                "rounds r",
                Order {
                    key: "r.round",
                    id: "r.round",
                    desc: sort.desc,
                },
                "r.json, r.outcomes",
            )
        }
    };
    let marks: Vec<String> = outcomes.iter().map(|o| format!(",{o},")).collect();
    let conn = app.read();
    let scanned = scan(
        &conn,
        cols,
        &f.sql(from),
        f.args,
        &order,
        after.as_ref(),
        p.limit,
        !marks.is_empty(),
        |r| {
            if !marks.is_empty() {
                let present: String = r.get(3)?;
                if !marks.iter().any(|m| present.contains(m.as_str())) {
                    return Ok(None);
                }
            }
            Ok(Some(from_json::<RoundRecord>(&r.get::<_, String>(2)?)?))
        },
    )?;
    let total = (node.is_none() && outcomes.is_empty()).then_some(completed as u64);
    Ok(page_of(scanned, &sort, total))
}

pub fn round(app: &App, run_id: &str, round: u32) -> ApiResult<RoundRecord> {
    run_rounds(app, run_id)?;
    store::get_round(&app.read(), run_id, round)?
        .ok_or_else(|| ApiErr::not_found(format!("round {round} of run {run_id}")))
}

pub fn checkpoints(app: &App, run_id: &str, p: &ListParams) -> ApiResult<Page<Checkpoint>> {
    run_rounds(app, run_id)?;
    let sort = p.sort(&["round", "score"], "-round")?;
    let after = p.after(&sort)?;
    let mut f = Filter::default();
    f.add("run_id = ?", [text(run_id)]);
    let order = Order {
        key: if sort.name == "score" {
            "score"
        } else {
            "round"
        },
        id: "round",
        desc: sort.desc,
    };
    let conn = app.read();
    let total = Some(store::count_checkpoints(&conn, run_id)?);
    let scanned = scan(
        &conn,
        "round, created_at, bytes, eval",
        &f.sql("checkpoints"),
        f.args,
        &order,
        after.as_ref(),
        p.limit,
        false,
        |r| Ok(Some(store::checkpoint_row(r, 2)?)),
    )?;
    Ok(page_of(scanned, &sort, total))
}

// ───────────────────────────── activity ─────────────────────────────

pub fn activity(app: &App, p: &ListParams) -> ApiResult<Page<ActivityItem>> {
    let runs = p.list("run");
    let nodes = p.list("node");
    let kinds = p.list("kind");
    let sort = fixed("seq", true);
    let after = p.after(&sort)?;
    let mut f = Filter::default();
    let (mut rust_runs, mut rust_nodes, mut rust_kinds) =
        (runs.clone(), nodes.clone(), kinds.clone());
    if runs.len() == 1 {
        f.add("run_id = ?", [text(&runs[0])]);
        rust_runs.clear();
    } else if nodes.len() == 1 {
        f.add("node_id = ?", [text(&nodes[0])]);
        rust_nodes.clear();
    } else if kinds.len() == 1 {
        f.add("kind = ?", [text(&kinds[0])]);
        rust_kinds.clear();
    }
    let filtered =
        p.q.is_some() || !rust_runs.is_empty() || !rust_nodes.is_empty() || !rust_kinds.is_empty();
    let order = Order {
        key: "seq",
        id: "seq",
        desc: true,
    };
    let conn = app.read();
    let scanned = scan(
        &conn,
        "seq, t, kind, run_id, node_id, run_name, node_name, data",
        &f.sql("activity"),
        f.args,
        &order,
        after.as_ref(),
        p.limit,
        filtered,
        |r| {
            let item = ActivityItem {
                seq: r.get::<_, i64>(2)? as u64,
                t: r.get(3)?,
                kind: r.get(4)?,
                run_id: r.get(5)?,
                node_id: r.get(6)?,
                run_name: r.get(7)?,
                node_name: r.get(8)?,
                data: serde_json::from_str(&r.get::<_, String>(9)?)
                    .unwrap_or(serde_json::Value::Null),
            };
            let has = |list: &[String], v: &Option<String>| {
                list.is_empty() || v.as_ref().is_some_and(|v| list.contains(v))
            };
            if !has(&rust_runs, &item.run_id)
                || !has(&rust_nodes, &item.node_id)
                || !(rust_kinds.is_empty() || rust_kinds.contains(&item.kind))
            {
                return Ok(None);
            }
            if let Some(q) = &p.q
                && !text_matches(
                    q,
                    &[
                        &item.kind,
                        item.run_name.as_deref().unwrap_or(""),
                        item.node_name.as_deref().unwrap_or(""),
                        item.run_id.as_deref().unwrap_or(""),
                        item.node_id.as_deref().unwrap_or(""),
                    ],
                )
            {
                return Ok(None);
            }
            Ok(Some(item))
        },
    )?;
    Ok(page_of(scanned, &sort, None))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use cav_studio_proto::*;

    use super::*;
    use crate::page::{After, SCANS, full_scans};
    use crate::toy::ToyEngine;
    use crate::{Config, nodes, runs};

    fn lp(pairs: &[(&str, &str)]) -> ListParams {
        let raw: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        ListParams::new(raw).unwrap()
    }

    /// Every list query of the store walks an index in its order: none reads
    /// a whole table or sorts one, whatever the filter, sort or cursor. This
    /// is what keeps the lists fast with millions of runs and rounds.
    #[tokio::test(flavor = "multi_thread")]
    async fn every_list_walks_an_index() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config::new(dir.path().join("control"), "127.0.0.1:0".parse().unwrap());
        let control = crate::start(cfg, Arc::new(ToyEngine)).await.unwrap();
        let app = &control.app;
        let ds = crate::data::create(
            app,
            CreateDataset {
                name: "d".into(),
                kind: DatasetKind::Text,
                source: DatasetSource::Synthetic {
                    generator: "semantic_toy".into(),
                    records: 20,
                    seed: 1,
                },
            },
        )
        .await
        .unwrap();
        let code = nodes::create_code(app, CreateEnrollCode::default()).unwrap();
        let _ = code;
        let run = runs::create(
            app,
            CreateRun {
                name: "r".into(),
                dataset_version: ds.first.as_ref().unwrap().id.clone(),
                architecture: ArchitectureRef::Template { id: "toy".into() },
                recipe: defaults::recipe(Task::EmbeddingSgns),
                nodes: NodeSelection {
                    ids: vec![],
                    auto: true,
                    max: None,
                },
                parent: None,
                hypothesis: None,
            },
            Lang::En,
        )
        .await
        .unwrap();
        SCANS.with(|s| s.borrow_mut().clear());
        let cursor = |sort: &str, key: Key, id: Key| {
            let sort =
                crate::page::parse_sort(Some(sort), &[sort.trim_start_matches('-')], sort).unwrap();
            encode_cursor(&sort, &After { key, id })
        };
        let t = Key::Int(1);
        let s = Key::Text("m".into());
        let id = Key::Text("x".into());
        let calls: Vec<Vec<(&str, String)>> = vec![
            vec![],
            vec![("sort", "name".into())],
            vec![
                ("sort", "-name".into()),
                ("cursor", cursor("-name", s.clone(), id.clone())),
            ],
            vec![("cursor", cursor("-created", t.clone(), id.clone()))],
        ];
        for c in &calls {
            let p: Vec<(&str, &str)> = c.iter().map(|(k, v)| (*k, v.as_str())).collect();
            let p = lp(&p);
            datasets(app, &p).unwrap();
            architectures(app, &p).unwrap();
            runs(app, &p).unwrap();
        }
        let n = Key::Int(5);
        for p in [
            lp(&[]),
            lp(&[("state", "active")]),
            lp(&[("state", "used,expired")]),
            lp(&[("cursor", &cursor("-created", t.clone(), n.clone()))]),
        ] {
            codes(app, &p).unwrap();
        }
        for p in [
            lp(&[("sort", "params")]),
            lp(&[
                ("sort", "-params"),
                ("cursor", &cursor("-params", n.clone(), id.clone())),
            ]),
            lp(&[("task", "causal_lm")]),
            lp(&[("source", "user")]),
            lp(&[("q", "x")]),
        ] {
            architectures(app, &p).unwrap();
        }
        for p in [lp(&[("kind", "text")]), lp(&[("q", "d")])] {
            datasets(app, &p).unwrap();
        }
        versions(app, &ds.id, &lp(&[])).unwrap();
        versions(
            app,
            &ds.id,
            &lp(&[("cursor", &cursor("-created", t.clone(), id.clone()))]),
        )
        .unwrap();
        for p in [
            lp(&[("sort", "-updated")]),
            lp(&[("state", "running")]),
            lp(&[("task", "causal_lm")]),
            lp(&[("dataset", &ds.id)]),
            lp(&[("architecture", "ar_x")]),
            lp(&[("node", "nd_x")]),
            lp(&[
                ("node", "nd_x"),
                ("cursor", &cursor("-created", t.clone(), id.clone())),
            ]),
            lp(&[("state", "running,queued"), ("q", "x")]),
        ] {
            runs(app, &p).unwrap();
        }
        for p in [
            lp(&[]),
            lp(&[("sort", "round")]),
            lp(&[("node", "nd_x")]),
            lp(&[("outcome", "failed")]),
            lp(&[("cursor", &cursor("-round", n.clone(), n.clone()))]),
            lp(&[
                ("node", "nd_x"),
                ("cursor", &cursor("-round", n.clone(), n.clone())),
            ]),
        ] {
            rounds(app, &run.id, &p).unwrap();
        }
        for p in [
            lp(&[]),
            lp(&[("sort", "-score")]),
            lp(&[
                ("sort", "-score"),
                ("cursor", &cursor("-score", Key::Real(0.5), n.clone())),
            ]),
        ] {
            checkpoints(app, &run.id, &p).unwrap();
        }
        for p in [
            lp(&[]),
            lp(&[("run", &run.id)]),
            lp(&[("node", "nd_x")]),
            lp(&[("kind", "run_created")]),
            lp(&[("run", &run.id), ("kind", "run_created")]),
            lp(&[("cursor", &cursor("-seq", n.clone(), n.clone()))]),
        ] {
            activity(app, &p).unwrap();
        }
        let scans = SCANS.with(|s| s.borrow().clone());
        assert!(scans.len() > 40, "{} scans", scans.len());
        let conn = app.read();
        let mut bad = Vec::new();
        for (sql, args) in &scans {
            let mut lines = full_scans(&conn, sql, args);
            // The feed walks its rowid (`seq`) from the end: no index needed.
            if sql.contains("FROM activity WHERE 1 = 1 ORDER BY seq DESC") {
                lines.retain(|l| l != "SCAN activity");
            }
            if !lines.is_empty() {
                bad.push(format!("{sql}\n  {}", lines.join("\n  ")));
            }
        }
        // Statements outside the lists that run per request or per round.
        let fixed: &[(&str, Vec<SqlValue>)] = &[
            ("SELECT node_id FROM run_members WHERE run_id = ?1", vec![text("r")]),
            (
                "SELECT 1 FROM runs WHERE dataset_id = ?1 OR (dataset_id = '' AND dataset_version IN
                 (SELECT id FROM dataset_versions WHERE dataset_id = ?1)) LIMIT 1",
                vec![text("d")],
            ),
            (
                "SELECT id FROM series WHERE run_id = ? AND points > 0 AND name IN (?) ORDER BY name, node_key LIMIT 200",
                vec![text("r"), text("train/loss")],
            ),
            (
                "SELECT bucket, count FROM rollups WHERE series_id = ?1 AND level = ?2 AND bucket BETWEEN ?3 AND ?4",
                vec![SqlValue::Integer(1), SqlValue::Integer(1), SqlValue::Integer(0), SqlValue::Integer(9)],
            ),
            (
                "SELECT step, value, seq FROM metrics WHERE series_id = ?1 AND step BETWEEN ?2 AND ?3 ORDER BY step, seq LIMIT ?4",
                vec![SqlValue::Integer(1), SqlValue::Integer(0), SqlValue::Integer(9), SqlValue::Integer(9)],
            ),
            (
                "SELECT seq FROM metrics WHERE run_id = ?1 AND seq > ?2 ORDER BY seq LIMIT 100",
                vec![text("r"), SqlValue::Integer(0)],
            ),
            (
                "SELECT round FROM checkpoints WHERE run_id = ?1 AND round % 5 != 0 ORDER BY round",
                vec![text("r")],
            ),
            (
                "SELECT round, bytes FROM checkpoints WHERE run_id = ?1 ORDER BY round",
                vec![text("r")],
            ),
            ("SELECT id FROM dataset_versions WHERE dataset_id = ?1", vec![text("d")]),
            ("DELETE FROM run_members WHERE run_id = ?1", vec![text("r")]),
            ("DELETE FROM round_members WHERE run_id = ?1", vec![text("r")]),
            ("DELETE FROM metrics WHERE run_id = ?1", vec![text("r")]),
            (
                "DELETE FROM rollups WHERE series_id IN (SELECT id FROM series WHERE run_id = ?1)",
                vec![text("r")],
            ),
        ];
        for (sql, args) in fixed {
            let lines = full_scans(&conn, sql, args);
            if !lines.is_empty() {
                bad.push(format!("{sql}\n  {}", lines.join("\n  ")));
            }
        }
        assert!(bad.is_empty(), "full scans or sorts:\n{}", bad.join("\n"));
    }
}
