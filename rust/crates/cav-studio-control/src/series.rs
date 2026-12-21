//! `GET /v1/runs/{id}/series`: metric series with a bounded number of points.
//!
//! Every metric point is stored raw and summed into rollup buckets of 64,
//! 4 096 and 262 144 steps (count, sum, min, max, last step, last seq;
//! [`crate::store::Store::insert_metrics`]). A request for at most `M` points
//! over a step range picks the output bucket width `W ≈ span / M`, reads the
//! coarsest level whose buckets fit in `W` for the interior of the range and
//! finer levels (down to raw points) only at its two edges. It reads about
//! `span / level size ≤ 64 · M` rows plus at most `2 · 63` per level at the
//! edges, whatever the run's length; output buckets are exact.

use std::collections::BTreeMap;

use cav_studio_proto::{Series, SeriesPoint};
use rusqlite::{Connection, params};

use crate::store::{ROLLUP_LEVELS, StoreResult};

pub const DEFAULT_MAX_POINTS: usize = 600;
pub const MAX_POINTS: usize = 5000;
/// Series per answer at most.
pub const MAX_SERIES: usize = 200;

/// Which series of a run: `node=all` (per node), `run` (run-wide), one node,
/// or both kinds when absent.
#[derive(Debug, Clone, PartialEq)]
pub enum NodeSel {
    Any,
    AllNodes,
    Run,
    Node(String),
}

impl NodeSel {
    pub fn parse(s: Option<&str>) -> NodeSel {
        match s.map(str::trim).filter(|s| !s.is_empty()) {
            None => NodeSel::Any,
            Some("all") => NodeSel::AllNodes,
            Some("run") => NodeSel::Run,
            Some(id) => NodeSel::Node(id.to_string()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SeriesRow {
    pub id: i64,
    pub name: String,
    pub node_id: Option<String>,
    pub points: u64,
    pub last_seq: u64,
    pub min_step: i64,
    pub max_step: i64,
}

/// The series of a run matching `names` (all when empty) and `node`.
pub fn find(
    conn: &Connection,
    run: &str,
    names: &[String],
    node: &NodeSel,
) -> StoreResult<Vec<SeriesRow>> {
    let mut sql = String::from(
        "SELECT id, name, node_key, points, last_seq, COALESCE(min_step, 0), COALESCE(max_step, 0)
         FROM series WHERE run_id = ? AND points > 0",
    );
    let mut args: Vec<rusqlite::types::Value> = vec![run.to_string().into()];
    if !names.is_empty() {
        sql.push_str(&format!(
            " AND name IN ({})",
            crate::page::marks(names.len())
        ));
        args.extend(names.iter().map(|n| n.clone().into()));
    }
    match node {
        NodeSel::Any => {}
        NodeSel::AllNodes => sql.push_str(" AND node_key != ''"),
        NodeSel::Run => sql.push_str(" AND node_key = ''"),
        NodeSel::Node(id) => {
            sql.push_str(" AND node_key = ?");
            args.push(id.clone().into());
        }
    }
    sql.push_str(&format!(" ORDER BY name, node_key LIMIT {MAX_SERIES}"));
    let mut st = conn.prepare(&sql)?;
    st.query_map(rusqlite::params_from_iter(args), |r| {
        let node: String = r.get(2)?;
        Ok(SeriesRow {
            id: r.get(0)?,
            name: r.get(1)?,
            node_id: (!node.is_empty()).then_some(node),
            points: r.get::<_, i64>(3)? as u64,
            last_seq: r.get::<_, i64>(4)? as u64,
            min_step: r.get(5)?,
            max_step: r.get(6)?,
        })
    })?
    .collect()
}

/// Steps covered by one bucket of rollup level `level` (level 0 = raw points).
fn level_size(level: usize) -> i64 {
    if level == 0 {
        1
    } else {
        ROLLUP_LEVELS[level - 1].1 as i64
    }
}

#[derive(Debug, Clone, Copy)]
struct Bucket {
    count: u64,
    sum: f64,
    min: f64,
    max: f64,
    last_step: i64,
    last_seq: i64,
}

impl Bucket {
    fn merge(&mut self, o: &Bucket) {
        self.count += o.count;
        self.sum += o.sum;
        self.min = self.min.min(o.min);
        self.max = self.max.max(o.max);
        self.last_step = self.last_step.max(o.last_step);
        self.last_seq = self.last_seq.max(o.last_seq);
    }
}

/// Reads the points of steps `lo..=hi` at `level` and below and hands each
/// raw point or rollup bucket to `sink` with the first step it covers.
/// Whole buckets of `level` cover the interior; the edges recurse to finer
/// levels. Returns the rows read.
fn collect(
    conn: &Connection,
    series: i64,
    level: usize,
    lo: i64,
    hi: i64,
    sink: &mut dyn FnMut(i64, Bucket),
) -> StoreResult<u64> {
    if lo > hi {
        return Ok(0);
    }
    if level == 0 {
        let mut st = conn.prepare_cached(
            "SELECT step, value, seq FROM metrics WHERE series_id = ?1 AND step BETWEEN ?2 AND ?3",
        )?;
        let mut rows = st.query(params![series, lo, hi])?;
        let mut n = 0;
        while let Some(r) = rows.next()? {
            let (step, value, seq): (i64, f64, i64) = (r.get(0)?, r.get(1)?, r.get(2)?);
            sink(
                step,
                Bucket {
                    count: 1,
                    sum: value,
                    min: value,
                    max: value,
                    last_step: step,
                    last_seq: seq,
                },
            );
            n += 1;
        }
        return Ok(n);
    }
    let size = level_size(level);
    // Whole buckets of this level inside lo..=hi.
    let first = lo.div_euclid(size) + i64::from(lo.rem_euclid(size) != 0);
    let last = (hi + 1).div_euclid(size) - 1;
    if first > last {
        return collect(conn, series, level - 1, lo, hi, sink);
    }
    let mut n = collect(conn, series, level - 1, lo, first * size - 1, sink)?;
    let mut st = conn.prepare_cached(
        "SELECT bucket, count, sum, min, max, last_step, last_seq FROM rollups
         WHERE series_id = ?1 AND level = ?2 AND bucket BETWEEN ?3 AND ?4",
    )?;
    let mut rows = st.query(params![series, ROLLUP_LEVELS[level - 1].0, first, last])?;
    while let Some(r) = rows.next()? {
        let bucket: i64 = r.get(0)?;
        sink(
            bucket * size,
            Bucket {
                count: r.get::<_, i64>(1)? as u64,
                sum: r.get(2)?,
                min: r.get(3)?,
                max: r.get(4)?,
                last_step: r.get(5)?,
                last_seq: r.get(6)?,
            },
        );
        n += 1;
    }
    n += collect(conn, series, level - 1, (last + 1) * size, hi, sink)?;
    Ok(n)
}

/// Points of one series in `from..=to` (the whole series when absent), at
/// most `max_points`. Also answers the rows read, for tests.
pub fn points(
    conn: &Connection,
    row: &SeriesRow,
    from: Option<u64>,
    to: Option<u64>,
    max_points: usize,
) -> StoreResult<(Series, u64)> {
    let max_points = max_points.clamp(1, MAX_POINTS);
    let lo = from
        .map(|f| f.min(i64::MAX as u64) as i64)
        .unwrap_or(row.min_step)
        .max(row.min_step);
    let hi = to
        .map(|t| t.min(i64::MAX as u64) as i64)
        .unwrap_or(row.max_step)
        .min(row.max_step);
    let mut out = Series {
        name: row.name.clone(),
        node_id: row.node_id.clone(),
        points: vec![],
        total_points: 0,
        downsampled: false,
        last_seq: 0,
    };
    if row.points == 0 || lo > hi {
        return Ok((out, 0));
    }
    let mut read = 0u64;
    let whole = lo == row.min_step && hi == row.max_step;
    let total = if whole {
        row.points
    } else {
        let mut count = 0u64;
        read += collect(conn, row.id, ROLLUP_LEVELS.len(), lo, hi, &mut |_, b| {
            count += b.count
        })?;
        count
    };
    out.total_points = total;
    if total <= max_points as u64 {
        let mut st = conn.prepare_cached(
            "SELECT step, value, seq FROM metrics WHERE series_id = ?1 AND step BETWEEN ?2 AND ?3
             ORDER BY step, seq LIMIT ?4",
        )?;
        let mut rows = st.query(params![row.id, lo, hi, max_points as i64])?;
        while let Some(r) = rows.next()? {
            let (step, value, seq): (i64, f64, i64) = (r.get(0)?, r.get(1)?, r.get(2)?);
            out.points.push(SeriesPoint {
                step: step as u64,
                value,
                min: value,
                max: value,
            });
            out.last_seq = out.last_seq.max(seq as u64);
            read += 1;
        }
        return Ok((out, read));
    }
    // Downsample: buckets of `width` steps aligned on multiples of it, so
    // that at most `max_points` of them cover lo..=hi.
    let span = (hi - lo + 1) as u128;
    let want = if max_points >= 2 {
        span.div_ceil(max_points as u128 - 1)
    } else {
        span + 1
    }
    .max(1);
    let level = (0..=ROLLUP_LEVELS.len())
        .rev()
        .find(|&l| level_size(l) as u128 <= want)
        .unwrap_or(0);
    let size = level_size(level) as u128;
    let width = (want.div_ceil(size) * size).min(i64::MAX as u128) as i64;
    let mut buckets: BTreeMap<i64, Bucket> = BTreeMap::new();
    read += collect(conn, row.id, level, lo, hi, &mut |start, b| {
        buckets
            .entry(start.div_euclid(width))
            .and_modify(|x| x.merge(&b))
            .or_insert(b);
    })?;
    out.downsampled = true;
    for b in buckets.values() {
        out.points.push(SeriesPoint {
            step: b.last_step as u64,
            value: b.sum / b.count.max(1) as f64,
            min: b.min,
            max: b.max,
        });
        out.last_seq = out.last_seq.max(b.last_seq as u64);
    }
    Ok((out, read))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;
    use cav_studio_proto::MetricPoint;

    fn store_with(points: &[(u64, f64)], node: Option<&str>) -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(&dir.path().join("c.db")).unwrap();
        let mut batch: Vec<MetricPoint> = points
            .iter()
            .map(|&(step, value)| MetricPoint {
                seq: 0,
                run_id: "run_a".into(),
                node_id: node.map(String::from),
                round: 1,
                step,
                name: "train/loss".into(),
                value,
                t: 0,
            })
            .collect();
        for chunk in batch.chunks_mut(997) {
            store.transaction(|s| s.insert_metrics(chunk)).unwrap();
        }
        (dir, store)
    }

    fn row(store: &Store) -> SeriesRow {
        find(store.conn(), "run_a", &[], &NodeSel::Any)
            .unwrap()
            .remove(0)
    }

    #[test]
    fn short_series_are_raw() {
        let pts: Vec<(u64, f64)> = (1..=100).map(|s| (s, s as f64)).collect();
        let (_d, store) = store_with(&pts, Some("n1"));
        let r = row(&store);
        assert_eq!(r.points, 100);
        assert_eq!(r.node_id.as_deref(), Some("n1"));
        let (s, _) = points(store.conn(), &r, None, None, 600).unwrap();
        assert!(!s.downsampled);
        assert_eq!(s.points.len(), 100);
        assert_eq!(s.total_points, 100);
        assert_eq!(s.points[9].step, 10);
        assert_eq!(s.last_seq, r.last_seq);
        let (s, _) = points(store.conn(), &r, Some(20), Some(29), 600).unwrap();
        assert_eq!(s.total_points, 10);
        assert_eq!(s.points.first().unwrap().step, 20);
        assert_eq!(s.points.last().unwrap().step, 29);
    }

    /// Exact buckets computed from the raw points.
    fn reference(pts: &[(u64, f64)], lo: u64, hi: u64, width: u64) -> Vec<(u64, f64, f64, f64)> {
        let mut m: BTreeMap<u64, (u64, f64, f64, f64, u64)> = BTreeMap::new();
        for &(s, v) in pts.iter().filter(|(s, _)| *s >= lo && *s <= hi) {
            let e = m
                .entry(s / width)
                .or_insert((0, 0.0, f64::MAX, f64::MIN, 0));
            e.0 += 1;
            e.1 += v;
            e.2 = e.2.min(v);
            e.3 = e.3.max(v);
            e.4 = e.4.max(s);
        }
        m.values()
            .map(|(c, sum, min, max, last)| (*last, sum / *c as f64, *min, *max))
            .collect()
    }

    #[test]
    fn long_series_are_bucketed_exactly_with_a_bounded_scan() {
        let n = 300_000u64;
        let pts: Vec<(u64, f64)> = (1..=n)
            .map(|s| (s, ((s * 7919) % 1000) as f64 / 10.0))
            .collect();
        let (_d, store) = store_with(&pts, None);
        let r = row(&store);
        assert_eq!(r.points, n);
        for (lo, hi, max) in [
            (None, None, 600usize),
            (Some(1000), Some(250_000), 600),
            (Some(12_345), Some(54_321), 100),
            (Some(777), Some(1500), 50),
            (None, None, 1),
        ] {
            let (s, read) = points(store.conn(), &r, lo, hi, max).unwrap();
            assert!(s.downsampled);
            assert!(s.points.len() <= max, "{} > {max}", s.points.len());
            assert!(
                read <= 64 * max as u64 + 2 * 63 * 4,
                "read {read} rows for {max} points"
            );
            let (lo, hi) = (lo.unwrap_or(1), hi.unwrap_or(n));
            assert_eq!(s.total_points, hi - lo + 1);
            // Recompute the width the same way and compare bucket by bucket.
            let span = hi - lo + 1;
            let want = if max >= 2 {
                span.div_ceil(max as u64 - 1)
            } else {
                span + 1
            };
            let size = [262_144u64, 4096, 64, 1]
                .into_iter()
                .find(|&z| z <= want)
                .unwrap();
            let width = want.div_ceil(size) * size;
            let expect = reference(&pts, lo, hi, width);
            assert_eq!(s.points.len(), expect.len());
            for (p, e) in s.points.iter().zip(&expect) {
                assert_eq!(p.step, e.0);
                assert!((p.value - e.1).abs() < 1e-6, "{} vs {}", p.value, e.1);
                assert_eq!((p.min, p.max), (e.2, e.3));
            }
            assert!(s.last_seq > 0);
        }
    }

    #[test]
    fn series_are_found_by_node() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(&dir.path().join("c.db")).unwrap();
        let mk = |name: &str, node: Option<&str>| MetricPoint {
            seq: 0,
            run_id: "run_a".into(),
            node_id: node.map(String::from),
            round: 1,
            step: 1,
            name: name.into(),
            value: 1.0,
            t: 0,
        };
        let mut pts = vec![
            mk("train/loss", Some("a")),
            mk("train/loss", Some("b")),
            mk("eval/holdout_loss", None),
        ];
        store.transaction(|s| s.insert_metrics(&mut pts)).unwrap();
        let c = store.conn();
        assert_eq!(find(c, "run_a", &[], &NodeSel::Any).unwrap().len(), 3);
        assert_eq!(find(c, "run_a", &[], &NodeSel::AllNodes).unwrap().len(), 2);
        assert_eq!(find(c, "run_a", &[], &NodeSel::Run).unwrap().len(), 1);
        let b = find(
            c,
            "run_a",
            &["train/loss".into()],
            &NodeSel::Node("b".into()),
        )
        .unwrap();
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].node_id.as_deref(), Some("b"));
        assert!(pts.iter().all(|p| p.seq > 0));
    }
}
