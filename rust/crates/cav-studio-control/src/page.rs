//! Pages of lists (docs/API.md § "Lists: pages, search and filters").
//!
//! Every list is keyset-paginated: a page is ordered by `(sort key, id)` and
//! its cursor holds the last pair, so the next page starts strictly after it
//! whatever was inserted meanwhile, and costs the same at any depth. Cursors
//! are base64url of `{"s": sort, "k": key, "i": id}`; one made for another
//! sort is refused.
//!
//! Filters that an index serves go to SQL. The text search `q` (and the few
//! filters no index serves) is checked row by row in Rust while the rows
//! stream in sort order; such a scan stops after [`SCAN_BUDGET`] rows and
//! answers the position it reached as the cursor, so a request never reads a
//! whole large table. A page can therefore hold fewer than `limit` items
//! while `next_cursor` is set: the client keeps paging.

use std::cmp::Ordering;
use std::collections::HashMap;

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use cav_studio_proto::Page;
use rusqlite::types::{Value as SqlValue, ValueRef};
use rusqlite::{Connection, Row};
use serde_json::{Value, json};

use crate::error::{ApiErr, ApiResult};

pub const DEFAULT_LIMIT: usize = 50;
pub const MAX_LIMIT: usize = 500;
/// Rows a filtered scan reads per request at most.
pub const SCAN_BUDGET: usize = 20_000;

/// A sort key or an id, as SQL and the cursor hold it.
#[derive(Debug, Clone, PartialEq)]
pub enum Key {
    Int(i64),
    Real(f64),
    Text(String),
}

impl Key {
    fn rank(&self) -> u8 {
        match self {
            Key::Int(_) => 0,
            Key::Real(_) => 1,
            Key::Text(_) => 2,
        }
    }

    pub fn to_json(&self) -> Value {
        match self {
            Key::Int(i) => json!(i),
            Key::Real(f) => json!(f),
            Key::Text(s) => json!(s),
        }
    }

    pub fn from_json(v: &Value) -> Option<Key> {
        match v {
            Value::String(s) => Some(Key::Text(s.clone())),
            Value::Number(n) => match n.as_i64() {
                Some(i) if !n.is_f64() => Some(Key::Int(i)),
                _ => n.as_f64().map(Key::Real),
            },
            _ => None,
        }
    }

    pub fn from_sql(v: ValueRef<'_>) -> Key {
        match v {
            ValueRef::Integer(i) => Key::Int(i),
            ValueRef::Real(f) => Key::Real(f),
            ValueRef::Text(t) => Key::Text(String::from_utf8_lossy(t).into_owned()),
            ValueRef::Blob(b) => Key::Text(hex::encode(b)),
            ValueRef::Null => Key::Int(i64::MIN),
        }
    }
}

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Key::Int(a), Key::Int(b)) => a.cmp(b),
            (Key::Real(a), Key::Real(b)) => a.total_cmp(b),
            (Key::Int(a), Key::Real(b)) => (*a as f64).total_cmp(b),
            (Key::Real(a), Key::Int(b)) => a.total_cmp(&(*b as f64)),
            (Key::Text(a), Key::Text(b)) => a.cmp(b),
            (a, b) => a.rank().cmp(&b.rank()),
        }
    }
}

/// The position a page ends at: the last `(key, id)` it covered.
#[derive(Debug, Clone, PartialEq)]
pub struct After {
    pub key: Key,
    pub id: Key,
}

/// A sort as asked (`name`, `-created`…): its name and direction.
#[derive(Debug, Clone, PartialEq)]
pub struct Sort {
    pub name: String,
    pub desc: bool,
}

impl Sort {
    pub fn label(&self) -> String {
        if self.desc {
            format!("-{}", self.name)
        } else {
            self.name.clone()
        }
    }
}

/// `?sort=`: one of `allowed` (names without `-`), with an optional leading
/// `-`; `default` when absent (it may start with `-`).
pub fn parse_sort(asked: Option<&str>, allowed: &[&str], default: &str) -> ApiResult<Sort> {
    let s = asked
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default);
    let (desc, name) = match s.strip_prefix('-') {
        Some(n) => (true, n),
        None => (false, s),
    };
    if !allowed.contains(&name) {
        return Err(ApiErr::invalid(format!(
            "sort must be one of {} (a leading - reverses it)",
            allowed.join(", ")
        )));
    }
    Ok(Sort {
        name: name.to_string(),
        desc,
    })
}

pub fn encode_cursor(sort: &Sort, after: &After) -> String {
    let v = json!({"s": sort.label(), "k": after.key.to_json(), "i": after.id.to_json()});
    URL_SAFE_NO_PAD.encode(v.to_string())
}

pub fn decode_cursor(sort: &Sort, cursor: &str) -> ApiResult<After> {
    let bad = || ApiErr::invalid("invalid cursor");
    let bytes = URL_SAFE_NO_PAD
        .decode(cursor.trim().trim_end_matches('='))
        .map_err(|_| bad())?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|_| bad())?;
    if v.get("s").and_then(Value::as_str) != Some(sort.label().as_str()) {
        return Err(ApiErr::invalid(
            "the cursor belongs to another sort; start again without a cursor",
        ));
    }
    Ok(After {
        key: v.get("k").and_then(Key::from_json).ok_or_else(bad)?,
        id: v.get("i").and_then(Key::from_json).ok_or_else(bad)?,
    })
}

/// The query string of a list request.
#[derive(Debug, Clone, Default)]
pub struct ListParams {
    pub raw: HashMap<String, String>,
    pub limit: usize,
    /// Lowercased, trimmed; `None` when empty.
    pub q: Option<String>,
}

impl ListParams {
    pub fn new(raw: HashMap<String, String>) -> ApiResult<ListParams> {
        let limit = match raw.get("limit").map(|s| s.trim()).filter(|s| !s.is_empty()) {
            None => DEFAULT_LIMIT,
            Some(s) => s
                .parse::<usize>()
                .map_err(|_| ApiErr::invalid("limit must be a number"))?
                .clamp(1, MAX_LIMIT),
        };
        let q = raw
            .get("q")
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());
        Ok(ListParams { raw, limit, q })
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.raw
            .get(name)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
    }

    /// A comma-separated filter: its non-empty values (empty = no filter).
    pub fn list(&self, name: &str) -> Vec<String> {
        self.get(name)
            .map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// A comma-separated filter whose values must be among `allowed`.
    pub fn list_of(&self, name: &str, allowed: &[&str]) -> ApiResult<Vec<String>> {
        let values = self.list(name);
        for v in &values {
            if !allowed.contains(&v.as_str()) {
                return Err(ApiErr::invalid(format!(
                    "{name} must be among {}",
                    allowed.join(", ")
                )));
            }
        }
        Ok(values)
    }

    pub fn bool(&self, name: &str) -> ApiResult<Option<bool>> {
        match self.get(name) {
            None => Ok(None),
            Some("true" | "1" | "yes") => Ok(Some(true)),
            Some("false" | "0" | "no") => Ok(Some(false)),
            Some(_) => Err(ApiErr::invalid(format!("{name} must be true or false"))),
        }
    }

    pub fn sort(&self, allowed: &[&str], default: &str) -> ApiResult<Sort> {
        parse_sort(self.get("sort"), allowed, default)
    }

    pub fn after(&self, sort: &Sort) -> ApiResult<Option<After>> {
        self.get("cursor")
            .map(|c| decode_cursor(sort, c))
            .transpose()
    }
}

/// Whether any of `fields` contains `q` (already lowercased), ignoring case.
pub fn text_matches(q: &str, fields: &[&str]) -> bool {
    fields.iter().any(|f| f.to_lowercase().contains(q))
}

/// One page of an in-memory list. `items` are `(sort key, id, item)`; the
/// caller has already applied the filters.
pub fn page_in_memory<T>(
    mut items: Vec<(Key, Key, T)>,
    sort: &Sort,
    after: Option<&After>,
    limit: usize,
) -> Page<T> {
    let total = items.len() as u64;
    items.sort_by(|a, b| {
        let o = a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1));
        if sort.desc { o.reverse() } else { o }
    });
    let start = match after {
        None => 0,
        Some(a) => items.partition_point(|(k, id, _)| {
            let o = k.cmp(&a.key).then_with(|| id.cmp(&a.id));
            if sort.desc {
                o == Ordering::Greater || o == Ordering::Equal
            } else {
                o == Ordering::Less || o == Ordering::Equal
            }
        }),
    };
    let mut rest: Vec<(Key, Key, T)> = items.into_iter().skip(start).take(limit + 1).collect();
    let next_cursor = if rest.len() > limit {
        rest.truncate(limit);
        rest.last().map(|(k, id, _)| {
            encode_cursor(
                sort,
                &After {
                    key: k.clone(),
                    id: id.clone(),
                },
            )
        })
    } else {
        None
    };
    Page {
        items: rest.into_iter().map(|(_, _, t)| t).collect(),
        next_cursor,
        total: Some(total),
    }
}

/// How a SQL list is ordered: `key` and `id` are SQL expressions over the
/// rows of the query (`created_at`, `lower(name)`, `r.id`, `rowid`…).
#[derive(Debug, Clone)]
pub struct Order<'a> {
    pub key: &'a str,
    pub id: &'a str,
    pub desc: bool,
}

/// The rows of one page: `T`s and the position to continue from.
pub struct Scanned<T> {
    pub items: Vec<T>,
    pub next: Option<After>,
}

/// Keyset scan of `SELECT k, i, <cols> <from_where> ORDER BY k, i`.
///
/// `from_where` is `FROM … WHERE …` (the filters SQL serves, `?` arguments in
/// `args`). `accept` maps a row (columns 0 = key, 1 = id, then `cols`) to an
/// item or `None` when a Rust-side filter rejects it. With `filtered` the
/// scan reads at most [`SCAN_BUDGET`] rows and may stop short of `limit`.
#[allow(clippy::too_many_arguments)]
pub fn scan<T>(
    conn: &Connection,
    cols: &str,
    from_where: &str,
    mut args: Vec<SqlValue>,
    order: &Order<'_>,
    after: Option<&After>,
    limit: usize,
    filtered: bool,
    mut accept: impl FnMut(&Row<'_>) -> rusqlite::Result<Option<T>>,
) -> rusqlite::Result<Scanned<T>> {
    let (op, dir) = if order.desc {
        ("<", "DESC")
    } else {
        (">", "ASC")
    };
    let mut sql = format!(
        "SELECT {k} AS k_, {i} AS i_{sep}{cols} {from_where}",
        k = order.key,
        i = order.id,
        sep = if cols.is_empty() { "" } else { ", " },
    );
    if let Some(a) = after {
        sql.push_str(&format!(" AND ({}, {}) {op} (?, ?)", order.key, order.id));
        args.push(key_value(&a.key));
        args.push(key_value(&a.id));
    }
    let n = if filtered { SCAN_BUDGET } else { limit + 1 };
    sql.push_str(&format!(
        " ORDER BY {k} {dir}, {i} {dir} LIMIT {n}",
        k = order.key,
        i = order.id
    ));
    #[cfg(test)]
    SCANS.with(|s| s.borrow_mut().push((sql.clone(), args.clone())));
    let mut st = conn.prepare_cached(&sql)?;
    let mut rows = st.query(rusqlite::params_from_iter(args))?;
    let mut items = Vec::new();
    let mut scanned = 0usize;
    let mut last: Option<After> = None;
    let mut last_item: Option<After> = None;
    let mut more = false;
    while let Some(row) = rows.next()? {
        scanned += 1;
        let pos = After {
            key: Key::from_sql(row.get_ref(0)?),
            id: Key::from_sql(row.get_ref(1)?),
        };
        if let Some(item) = accept(row)? {
            if items.len() == limit {
                more = true;
                break;
            }
            items.push(item);
            last_item = Some(pos.clone());
        }
        last = Some(pos);
    }
    let next = if more {
        last_item
    } else if filtered && scanned == n {
        // The budget ran out: continue after the last row read.
        last
    } else {
        None
    };
    Ok(Scanned { items, next })
}

#[cfg(test)]
thread_local! {
    /// The statements [`scan`] ran on this thread, for query-plan tests.
    pub static SCANS: std::cell::RefCell<Vec<(String, Vec<SqlValue>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Lines of SQLite's plan for `sql` that would read a whole table or sort
/// it: a list must only walk an index in its order.
#[cfg(test)]
pub fn full_scans(conn: &Connection, sql: &str, args: &[SqlValue]) -> Vec<String> {
    let mut st = conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
    let details: Vec<String> = st
        .query_map(rusqlite::params_from_iter(args.iter()), |r| {
            r.get::<_, String>(3)
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    details
        .into_iter()
        .filter(|d| d.contains("TEMP B-TREE") || (d.starts_with("SCAN") && !d.contains(" USING ")))
        .collect()
}

fn key_value(k: &Key) -> SqlValue {
    match k {
        Key::Int(i) => SqlValue::Integer(*i),
        Key::Real(f) => SqlValue::Real(*f),
        Key::Text(s) => SqlValue::Text(s.clone()),
    }
}

/// `?, ?, ?` for `n` values.
pub fn marks(n: usize) -> String {
    vec!["?"; n].join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sort(s: &str) -> Sort {
        parse_sort(Some(s), &["name", "created"], "name").unwrap()
    }

    #[test]
    fn cursors_round_trip_and_are_tied_to_their_sort() {
        let s = sort("-created");
        let a = After {
            key: Key::Int(1_700_000_000_123),
            id: Key::Text("run_ab".into()),
        };
        let c = encode_cursor(&s, &a);
        assert!(!c.contains('='), "url-safe, no padding: {c}");
        assert_eq!(decode_cursor(&s, &c).unwrap(), a);
        assert!(decode_cursor(&sort("created"), &c).is_err());
        assert!(decode_cursor(&s, "not a cursor").is_err());
        let r = After {
            key: Key::Real(-1.5),
            id: Key::Int(3),
        };
        assert_eq!(decode_cursor(&s, &encode_cursor(&s, &r)).unwrap(), r);
        let whole = After {
            key: Key::Real(2.0),
            id: Key::Int(3),
        };
        assert_eq!(
            decode_cursor(&s, &encode_cursor(&s, &whole)).unwrap(),
            whole,
            "a whole float stays a float"
        );
    }

    #[test]
    fn sorts_are_checked() {
        assert_eq!(
            parse_sort(None, &["name"], "-name").unwrap(),
            Sort {
                name: "name".into(),
                desc: true
            }
        );
        assert!(parse_sort(Some("size"), &["name"], "name").is_err());
    }

    #[test]
    fn in_memory_pages_walk_every_item_once() {
        let items: Vec<(Key, Key, u32)> = (0..23u32)
            .map(|i| (Key::Int((i % 5) as i64), Key::Text(format!("id{i:02}")), i))
            .collect();
        for desc in [false, true] {
            let s = Sort {
                name: "x".into(),
                desc,
            };
            let mut seen = Vec::new();
            let mut after = None;
            loop {
                let p = page_in_memory(items.clone(), &s, after.as_ref(), 4);
                assert_eq!(p.total, Some(23));
                seen.extend(p.items);
                match p.next_cursor {
                    Some(c) => after = Some(decode_cursor(&s, &c).unwrap()),
                    None => break,
                }
            }
            let mut sorted = seen.clone();
            sorted.sort();
            assert_eq!(sorted, (0..23).collect::<Vec<_>>(), "desc={desc}");
            let keys: Vec<i64> = seen.iter().map(|i| (i % 5) as i64).collect();
            let mut expect = keys.clone();
            expect.sort();
            if desc {
                expect.reverse();
            }
            assert_eq!(keys, expect);
        }
    }

    #[test]
    fn sql_scans_are_stable_under_inserts_and_bounded_when_filtered() {
        let c = Connection::open_in_memory().unwrap();
        c.execute_batch("CREATE TABLE t (id TEXT PRIMARY KEY, created INTEGER, name TEXT)")
            .unwrap();
        for i in 0..30 {
            c.execute(
                "INSERT INTO t VALUES (?1, ?2, ?3)",
                rusqlite::params![format!("t{i:02}"), i / 3, format!("n{i}")],
            )
            .unwrap();
        }
        let order = Order {
            key: "created",
            id: "id",
            desc: true,
        };
        let page = |after: Option<&After>| {
            scan(
                &c,
                "id",
                "FROM t WHERE 1=1",
                vec![],
                &order,
                after,
                7,
                false,
                |r| Ok(Some(r.get::<_, String>(2)?)),
            )
            .unwrap()
        };
        let first = page(None);
        assert_eq!(first.items.len(), 7);
        // Rows inserted before the cursor's position do not shift the next pages.
        for i in 0..5 {
            c.execute("INSERT INTO t VALUES (?1, 100, 'new')", [format!("z{i}")])
                .unwrap();
        }
        let mut all = first.items.clone();
        let mut next = first.next;
        while let Some(a) = next {
            let p = page(Some(&a));
            all.extend(p.items);
            next = p.next;
        }
        let mut expect: Vec<String> = (0..30).map(|i| format!("t{i:02}")).collect();
        expect.sort_by(|a, b| b.cmp(a));
        assert_eq!(all, expect);

        // A Rust-side filter stops at the budget and continues from there.
        let filtered = scan(
            &c,
            "id",
            "FROM t WHERE 1=1",
            vec![],
            &order,
            None,
            5,
            true,
            |r| Ok(Some(r.get::<_, String>(2)?).filter(|id| id.ends_with('7'))),
        )
        .unwrap();
        assert_eq!(filtered.items, vec!["t27", "t17", "t07"]);
        assert!(filtered.next.is_none(), "fewer rows than the budget");
    }
}
