//! HTTP routes of docs/API.md.

use std::collections::HashMap;
use std::convert::Infallible;
use std::time::Duration;

use axum::Router;
use axum::body::{Body as AxBody, Bytes};
use axum::extract::{DefaultBodyLimit, FromRequestParts, Path, Query, Request, State};
use axum::handler::Handler;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header, request::Parts};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use cav_studio_proto::{
    API_VERSION, AgentEngines, AnalyzeRequest, Calibration, CreateArchitecture, CreateBase,
    CreateDataset, CreateEnrollCode, CreateRun, CreateVersion, EnrollRequest, Heartbeat,
    InferRequest, MembershipChange, NodeState, Promote, RunState, SeriesSet, Status, UpdateNode,
    WorkFailure, WorkLeaseResponse, WorkMetrics, WorkResultMeta,
};
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use subtle::ConstantTimeEq;

use crate::coord::{self, Action};
use crate::engine::Lang;
use crate::error::{ApiErr, ApiResult, Body};
use crate::page::ListParams;
use crate::state::SharedApp;
use crate::{bases, data, lists, nodes, runs, series};

use axum::Json as J;

/// Largest result upload.
pub const MAX_RESULT_BYTES: usize = 4 << 30;
/// Largest admin request, but for dataset creation.
pub const MAX_ADMIN_BODY: usize = 16 << 20;
/// Largest `POST /v1/datasets` (datasets pasted as text, JSONL or files).
pub const MAX_DATASET_BODY: usize = 1 << 30;
pub const MAX_CALIBRATION_BLOB: u64 = 16 << 20;

pub fn router(app: SharedApp) -> Router {
    let admin = Router::new()
        .route("/v1/enroll-codes", get(list_codes).post(create_code))
        .route(
            "/v1/enroll-codes/{prefix}",
            axum::routing::delete(delete_code),
        )
        .route("/v1/nodes", get(list_nodes))
        .route(
            "/v1/nodes/{id}",
            get(get_node).patch(update_node).delete(delete_node),
        )
        .route("/v1/nodes/{id}/system", get(node_system))
        .route("/v1/labels", get(list_labels))
        .route("/v1/templates", get(list_templates))
        .route("/v1/templates/{id}", get(get_template))
        .route(
            "/v1/architectures",
            get(list_architectures).post(create_architecture),
        )
        .route("/v1/architectures/analyze", post(analyze))
        .route(
            "/v1/architectures/{id}",
            get(get_architecture).delete(delete_architecture),
        )
        .route("/v1/bases", get(list_bases).post(create_base))
        .route("/v1/bases/{id}", get(get_base).delete(delete_base))
        .route(
            "/v1/datasets",
            get(list_datasets).post(create_dataset.layer(DefaultBodyLimit::max(MAX_DATASET_BODY))),
        )
        .route("/v1/datasets/{id}", get(get_dataset).delete(delete_dataset))
        .route(
            "/v1/datasets/{id}/versions",
            get(list_versions).post(create_version),
        )
        .route("/v1/datasets/{id}/versions/{vid}", get(get_version))
        .route("/v1/datasets/{id}/versions/{vid}/preview", get(preview))
        .route("/v1/runs", get(list_runs).post(create_run))
        .route("/v1/runs/{id}", get(get_run).delete(delete_run))
        .route("/v1/runs/{id}/pause", post(pause_run))
        .route("/v1/runs/{id}/resume", post(resume_run))
        .route("/v1/runs/{id}/stop", post(stop_run))
        .route("/v1/runs/{id}/members", put(members))
        .route("/v1/runs/{id}/rounds", get(rounds))
        .route("/v1/runs/{id}/rounds/{round}", get(get_round))
        .route("/v1/runs/{id}/series", get(run_series))
        .route("/v1/runs/{id}/metrics", get(metrics))
        .route("/v1/runs/{id}/checkpoints", get(checkpoints))
        .route("/v1/runs/{id}/promote", post(promote))
        .route("/v1/runs/{id}/infer", post(infer))
        .route("/v1/runs/{id}/export", get(export))
        .route("/v1/activity", get(activity))
        .route("/v1/events", get(events))
        .layer(DefaultBodyLimit::max(MAX_ADMIN_BODY))
        .route_layer(middleware::from_fn_with_state(app.clone(), require_admin));
    let agent = Router::new()
        .route("/v1/agent/enroll", post(enroll))
        .route("/v1/agent/heartbeat", post(heartbeat))
        .route("/v1/agent/calibration", post(calibration))
        .route("/v1/agent/engines", post(agent_engines))
        .route("/v1/agent/calibration/blob", get(calibration_blob))
        .route("/v1/agent/claim", post(claim))
        .route("/v1/agent/leave", post(leave))
        .route("/v1/agent/datasets/{vid}", get(agent_dataset))
        .route("/v1/agent/runs/{run}/vocab", get(agent_vocab))
        .route("/v1/agent/runs/{run}/weights/{round}", get(agent_weights))
        .route("/v1/agent/work/{id}/metrics", post(work_metrics))
        .route("/v1/agent/work/{id}/lease", post(work_lease))
        .route(
            "/v1/agent/work/{id}/result",
            put(work_result).layer(DefaultBodyLimit::max(MAX_RESULT_BYTES)),
        )
        .route("/v1/agent/work/{id}/fail", post(work_fail));
    Router::new()
        .route("/v1/status", get(status))
        .merge(admin)
        .merge(agent)
        .fallback(|| async { ApiErr::not_found("no such route") })
        .with_state(app)
}

/// The language of `Accept-Language` (`es` or `en`, default `en`).
pub struct AcceptLang(pub Lang);

impl<S: Send + Sync> FromRequestParts<S> for AcceptLang {
    type Rejection = Infallible;
    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self, Infallible> {
        let header = parts
            .headers
            .get(header::ACCEPT_LANGUAGE)
            .and_then(|v| v.to_str().ok());
        Ok(AcceptLang(Lang::from_accept_language(header)))
    }
}

/// The query string of a list (`limit`, `cursor`, `q`, `sort`, filters).
pub struct List(pub ListParams);

impl<S: Send + Sync> FromRequestParts<S> for List {
    type Rejection = ApiErr;
    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, ApiErr> {
        let Query(raw) = Query::<HashMap<String, String>>::from_request_parts(parts, state)
            .await
            .map_err(|e| ApiErr::invalid(e.body_text()))?;
        Ok(List(ListParams::new(raw)?))
    }
}

fn bearer(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
        .map(str::trim)
}

async fn require_admin(State(app): State<SharedApp>, req: Request, next: Next) -> Response {
    let ok = bearer(req.headers())
        .is_some_and(|t| bool::from(t.as_bytes().ct_eq(app.admin_token.as_bytes())));
    if !ok {
        return ApiErr::unauthorized("admin token required").into_response();
    }
    next.run(req).await
}

/// An authenticated agent. Revoked nodes are refused with 403, except where
/// [`AnyNode`] is used (the heartbeat, which tells them to stop).
pub struct NodeAuth(pub String);
pub struct AnyNode(pub String);

impl FromRequestParts<SharedApp> for AnyNode {
    type Rejection = ApiErr;
    async fn from_request_parts(parts: &mut Parts, app: &SharedApp) -> Result<Self, ApiErr> {
        let token =
            bearer(&parts.headers).ok_or_else(|| ApiErr::unauthorized("node token required"))?;
        let (id, _) = nodes::authenticate(app, token)?;
        Ok(AnyNode(id))
    }
}

impl FromRequestParts<SharedApp> for NodeAuth {
    type Rejection = ApiErr;
    async fn from_request_parts(parts: &mut Parts, app: &SharedApp) -> Result<Self, ApiErr> {
        let token =
            bearer(&parts.headers).ok_or_else(|| ApiErr::unauthorized("node token required"))?;
        let (id, revoked) = nodes::authenticate(app, token)?;
        if revoked {
            return Err(ApiErr::forbidden("this node was revoked"));
        }
        Ok(NodeAuth(id))
    }
}

// ───────────────────────────── status ─────────────────────────────

async fn status(State(app): State<SharedApp>) -> J<Status> {
    let g = app.lock();
    let nodes_online = g
        .nodes
        .keys()
        .filter_map(|id| g.node_view(id))
        .filter(|n| {
            matches!(
                n.state,
                NodeState::Online | NodeState::Busy | NodeState::Draining
            )
        })
        .count() as u32;
    let runs_active = g
        .runs
        .values()
        .filter(|r| r.run.state == RunState::Running)
        .count() as u32;
    J(Status {
        api_version: API_VERSION.to_string(),
        control_version: env!("CARGO_PKG_VERSION").to_string(),
        started_at: app.started_at,
        server_urls: app.server_urls.clone(),
        nodes_online,
        runs_active,
    })
}

// ───────────────────────────── enrollment and nodes ─────────────────────────────

async fn create_code(
    State(app): State<SharedApp>,
    Body(req): Body<CreateEnrollCode>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(nodes::create_code(&app, req)?))
}

async fn list_codes(State(app): State<SharedApp>, List(p): List) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::codes(&app, &p)?))
}

async fn delete_code(
    State(app): State<SharedApp>,
    Path(prefix): Path<String>,
) -> ApiResult<StatusCode> {
    nodes::delete_code(&app, &prefix)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_nodes(State(app): State<SharedApp>, List(p): List) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::nodes(&app, &p)?))
}

async fn list_labels(State(app): State<SharedApp>, List(p): List) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::labels(&app, &p)?))
}

async fn get_node(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(nodes::get(&app, &id)?))
}

async fn update_node(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    Body(req): Body<UpdateNode>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(nodes::update(&app, &id, req)?))
}

async fn delete_node(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    coord::revoke_node(&app, &id)?;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct SinceQuery {
    since: Option<i64>,
}

async fn node_system(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    Query(q): Query<SinceQuery>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(nodes::system(&app, &id, q.since.unwrap_or(0))?))
}

// ───────────────────────────── pretrained bases ─────────────────────────────

async fn list_bases(State(app): State<SharedApp>, List(p): List) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::bases(&app, &p)?))
}

async fn create_base(
    State(app): State<SharedApp>,
    Body(req): Body<CreateBase>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(bases::create(&app, req).await?))
}

async fn get_base(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(bases::get(&app, &id)?))
}

async fn delete_base(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    bases::delete(&app, &id)?;
    Ok(StatusCode::NO_CONTENT)
}

// ───────────────────────────── architectures ─────────────────────────────

async fn list_templates(
    State(app): State<SharedApp>,
    AcceptLang(lang): AcceptLang,
    List(p): List,
) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::templates(&app, &p, lang)?))
}

async fn get_template(
    State(app): State<SharedApp>,
    AcceptLang(lang): AcceptLang,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    let t = app.engine.templates(lang).into_iter().find(|t| t.id == id);
    Ok(J(t.ok_or_else(|| {
        ApiErr::not_found(format!("template {id}"))
    })?))
}

async fn list_architectures(
    State(app): State<SharedApp>,
    List(p): List,
) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::architectures(&app, &p)?))
}

async fn create_architecture(
    State(app): State<SharedApp>,
    Body(req): Body<CreateArchitecture>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(runs::create_architecture(&app, req)?))
}

async fn get_architecture(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    let a = app.lock().store.get_architecture(&id)?;
    Ok(J(a.ok_or_else(|| {
        ApiErr::not_found(format!("architecture {id}"))
    })?))
}

async fn delete_architecture(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    runs::delete_architecture(&app, &id)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn analyze(
    State(app): State<SharedApp>,
    AcceptLang(lang): AcceptLang,
    Body(req): Body<AnalyzeRequest>,
) -> ApiResult<impl IntoResponse> {
    let engine = app.engine.clone();
    Ok(J(tokio::task::spawn_blocking(move || {
        engine.analyze(&req, lang)
    })
    .await?))
}

// ───────────────────────────── datasets ─────────────────────────────

async fn list_datasets(
    State(app): State<SharedApp>,
    List(p): List,
) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::datasets(&app, &p)?))
}

async fn create_dataset(
    State(app): State<SharedApp>,
    Body(req): Body<CreateDataset>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(data::create(&app, req).await?))
}

async fn get_dataset(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(data::get(&app, &id)?))
}

async fn delete_dataset(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    data::delete(&app, &id)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_versions(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    List(p): List,
) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::versions(&app, &id, &p)?))
}

async fn create_version(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    Body(req): Body<CreateVersion>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(data::create_version(&app, &id, req).await?))
}

async fn get_version(
    State(app): State<SharedApp>,
    Path((id, vid)): Path<(String, String)>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(data::get_version(&app, &id, &vid)?))
}

async fn preview(
    State(app): State<SharedApp>,
    Path((id, vid)): Path<(String, String)>,
    List(p): List,
) -> ApiResult<impl IntoResponse> {
    let pq = data::PreviewQuery::parse(&p)?;
    let page = tokio::task::spawn_blocking(move || data::preview(&app, &id, &vid, &pq)).await??;
    Ok(J(page))
}

// ───────────────────────────── runs ─────────────────────────────

async fn list_runs(State(app): State<SharedApp>, List(p): List) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::runs(&app, &p)?))
}

async fn create_run(
    State(app): State<SharedApp>,
    AcceptLang(lang): AcceptLang,
    Body(req): Body<CreateRun>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(runs::create(&app, req, lang).await?))
}

async fn get_run(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(runs::get(&app, &id)?))
}

async fn delete_run(State(app): State<SharedApp>, Path(id): Path<String>) -> ApiResult<StatusCode> {
    runs::delete(&app, &id)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn pause_run(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(coord::control_run(&app, &id, Action::Pause)?))
}

async fn resume_run(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(coord::control_run(&app, &id, Action::Resume)?))
}

async fn stop_run(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(coord::control_run(&app, &id, Action::Stop)?))
}

async fn members(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    Body(req): Body<MembershipChange>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(coord::change_members(&app, &id, req)?))
}

async fn rounds(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    List(p): List,
) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::rounds(&app, &id, &p)?))
}

async fn get_round(
    State(app): State<SharedApp>,
    Path((id, round)): Path<(String, u32)>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::round(&app, &id, round)?))
}

fn number<T: std::str::FromStr>(p: &ListParams, name: &str) -> ApiResult<Option<T>> {
    p.get(name)
        .map(|v| {
            v.parse::<T>()
                .map_err(|_| ApiErr::invalid(format!("{name} must be a number")))
        })
        .transpose()
}

async fn run_series(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    List(p): List,
) -> ApiResult<J<SeriesSet>> {
    let names = p.list("names");
    let node = series::NodeSel::parse(p.get("node"));
    let max_points = number::<usize>(&p, "max_points")?
        .unwrap_or(series::DEFAULT_MAX_POINTS)
        .clamp(1, series::MAX_POINTS);
    let from = number::<u64>(&p, "from_step")?;
    let to = number::<u64>(&p, "to_step")?;
    runs::get(&app, &id)?;
    let set = tokio::task::spawn_blocking(move || -> ApiResult<SeriesSet> {
        let conn = app.read();
        let rows = series::find(&conn, &id, &names, &node)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            out.push(series::points(&conn, row, from, to, max_points)?.0);
        }
        Ok(SeriesSet { series: out })
    })
    .await??;
    Ok(J(set))
}

#[derive(Deserialize)]
struct MetricsQuery {
    since: Option<u64>,
    names: Option<String>,
    node: Option<String>,
    limit: Option<u32>,
}

async fn metrics(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    Query(q): Query<MetricsQuery>,
) -> ApiResult<impl IntoResponse> {
    let names: Vec<String> = q
        .names
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    let node = q.node.as_deref().filter(|n| !n.is_empty());
    Ok(J(runs::metrics(
        &app,
        &id,
        q.since.unwrap_or(0),
        &names,
        node,
        q.limit.unwrap_or(runs::METRICS_PAGE),
    )?))
}

async fn checkpoints(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    List(p): List,
) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::checkpoints(&app, &id, &p)?))
}

async fn activity(State(app): State<SharedApp>, List(p): List) -> ApiResult<impl IntoResponse> {
    Ok(J(lists::activity(&app, &p)?))
}

async fn promote(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    Body(req): Body<Promote>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(runs::promote(&app, &id, req)?))
}

async fn infer(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    Body(req): Body<InferRequest>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(runs::infer(&app, &id, req).await?))
}

#[derive(Deserialize)]
struct RoundQuery {
    round: Option<u32>,
}

async fn export(
    State(app): State<SharedApp>,
    Path(id): Path<String>,
    Query(q): Query<RoundQuery>,
) -> ApiResult<Response> {
    let (round, bytes) = runs::export(&app, &id, q.round).await?;
    let disposition = format!("attachment; filename=\"{id}-round{round}.zip\"");
    Ok((
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/zip"),
            ),
            (
                header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&disposition)
                    .unwrap_or(HeaderValue::from_static("attachment")),
            ),
        ],
        bytes,
    )
        .into_response())
}

// ───────────────────────────── events ─────────────────────────────

async fn events(
    State(app): State<SharedApp>,
) -> Sse<impl Stream<Item = Result<SseEvent, Infallible>>> {
    let rx = app.events.subscribe();
    let mut shutdown = app.shutdown.subscribe();
    let stop = async move {
        let _ = shutdown.wait_for(|s| *s).await;
    };
    let stream = tokio_stream::wrappers::BroadcastStream::new(rx)
        .filter_map(|e| async move {
            let e = e.ok()?;
            let value = serde_json::to_value(&e).ok()?;
            let kind = value.get("type")?.as_str()?.to_string();
            Some(Ok(SseEvent::default().event(kind).data(value.to_string())))
        })
        .take_until(Box::pin(stop));
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

// ───────────────────────────── agent ─────────────────────────────

async fn enroll(
    State(app): State<SharedApp>,
    Body(req): Body<EnrollRequest>,
) -> ApiResult<impl IntoResponse> {
    Ok(J(nodes::enroll(&app, req).await?))
}

async fn heartbeat(
    State(app): State<SharedApp>,
    AnyNode(id): AnyNode,
    Body(hb): Body<Heartbeat>,
) -> impl IntoResponse {
    J(nodes::heartbeat(&app, &id, hb))
}

async fn calibration(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Body(c): Body<Calibration>,
) -> StatusCode {
    nodes::calibration(&app, &id, c);
    StatusCode::NO_CONTENT
}

async fn agent_engines(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Body(e): Body<AgentEngines>,
) -> StatusCode {
    nodes::set_engines(&app, &id, e);
    StatusCode::NO_CONTENT
}

#[derive(Deserialize)]
struct BytesQuery {
    bytes: Option<u64>,
}

async fn calibration_blob(NodeAuth(_): NodeAuth, Query(q): Query<BytesQuery>) -> impl IntoResponse {
    let n = q.bytes.unwrap_or(4 << 20).min(MAX_CALIBRATION_BLOB) as usize;
    // Incompressible bytes from a fast generator: the test measures the link.
    let mut state = crate::util::mix64(crate::util::now_ms() as u64);
    let mut buf = Vec::with_capacity(n + 8);
    while buf.len() < n {
        state = crate::util::mix64(state);
        buf.extend_from_slice(&state.to_le_bytes());
    }
    buf.truncate(n);
    ([(header::CONTENT_TYPE, "application/octet-stream")], buf)
}

async fn claim(State(app): State<SharedApp>, NodeAuth(id): NodeAuth) -> Response {
    match coord::claim(&app, &id) {
        Some(unit) => J(unit).into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    }
}

async fn leave(State(app): State<SharedApp>, NodeAuth(id): NodeAuth) -> ApiResult<StatusCode> {
    coord::revoke_node(&app, &id)?;
    Ok(StatusCode::NO_CONTENT)
}

/// Whether `node` may read a run's blobs: it is (or was asked to be) a member.
fn member_of(app: &SharedApp, node: &str, run: &str) -> bool {
    app.lock()
        .runs
        .get(run)
        .is_some_and(|r| r.run.members.iter().any(|m| m.node_id == node))
}

fn etag_matches(headers: &HeaderMap, etag: &str) -> bool {
    headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.split(',').any(|t| t.trim().trim_matches('"') == etag))
}

async fn file_response(
    path: std::path::PathBuf,
    etag: Option<&str>,
    headers: &HeaderMap,
    ctype: &'static str,
) -> ApiResult<Response> {
    if let Some(tag) = etag
        && etag_matches(headers, tag)
    {
        return Ok(StatusCode::NOT_MODIFIED.into_response());
    }
    let file = tokio::fs::File::open(&path)
        .await
        .map_err(|_| ApiErr::not_found("the blob is not available"))?;
    let len = file.metadata().await?.len();
    let body = AxBody::from_stream(tokio_util_stream(file));
    let mut resp = Response::new(body);
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(ctype));
    h.insert(header::CONTENT_LENGTH, HeaderValue::from(len));
    if let Some(tag) = etag
        && let Ok(v) = HeaderValue::from_str(&format!("\"{tag}\""))
    {
        h.insert(header::ETAG, v);
    }
    Ok(resp)
}

/// Streams a file in 256 KiB chunks.
fn tokio_util_stream(file: tokio::fs::File) -> impl Stream<Item = std::io::Result<Bytes>> {
    use tokio::io::AsyncReadExt;
    futures_util::stream::unfold(file, |mut f| async move {
        let mut buf = vec![0u8; 256 << 10];
        match f.read(&mut buf).await {
            Ok(0) => None,
            Ok(n) => {
                buf.truncate(n);
                Some((Ok(Bytes::from(buf)), f))
            }
            Err(e) => Some((Err(e), f)),
        }
    })
}

async fn agent_dataset(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Path(vid): Path<String>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    let allowed = app
        .lock()
        .runs
        .values()
        .any(|r| r.run.dataset_version == vid && r.run.members.iter().any(|m| m.node_id == id));
    if !allowed {
        return Err(ApiErr::not_found(format!("dataset version {vid}")));
    }
    file_response(
        app.paths.dataset(&vid),
        Some(&vid),
        &headers,
        "application/x-ndjson",
    )
    .await
}

async fn agent_vocab(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Path(run): Path<String>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    if !member_of(&app, &id, &run) {
        return Err(ApiErr::not_found(format!("run {run}")));
    }
    let tag = app.lock().runs.get(&run).map(|r| r.extra.vocab_id.clone());
    file_response(
        app.paths.vocab(&run),
        tag.as_deref(),
        &headers,
        "application/json",
    )
    .await
}

async fn agent_weights(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Path((run, round)): Path<(String, u32)>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    if !member_of(&app, &id, &run) {
        return Err(ApiErr::not_found(format!("run {run}")));
    }
    if round == 0 {
        return Err(ApiErr::invalid("rounds start at 1"));
    }
    file_response(
        app.paths.checkpoint(&run, round - 1),
        None,
        &headers,
        "application/octet-stream",
    )
    .await
}

async fn work_metrics(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Path(work): Path<String>,
    Body(wm): Body<WorkMetrics>,
) -> impl IntoResponse {
    J(WorkLeaseResponse {
        keep_going: coord::work_metrics(&app, &id, &work, wm),
    })
}

async fn work_lease(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Path(work): Path<String>,
) -> impl IntoResponse {
    J(WorkLeaseResponse {
        keep_going: coord::renew(&app, &id, &work),
    })
}

async fn work_result(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Path(work): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> ApiResult<StatusCode> {
    let meta: WorkResultMeta = headers
        .get("x-cav-result")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| serde_json::from_str(v).ok())
        .ok_or_else(|| ApiErr::invalid("missing or invalid X-Cav-Result header"))?;
    let (run_id, signature) = coord::result_target(&app, &id, &work)?;
    let engine = app.engine.clone();
    let path = app.paths.work_result(&run_id, &work);
    let bytes = body.len() as u64;
    let checked = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let sig = engine.weights_signature(&body).map_err(|e| e.0)?;
        if sig != signature {
            return Err("the result does not have the model's shapes".into());
        }
        crate::util::write_atomic(&path, &body).map_err(|e| e.to_string())
    })
    .await?;
    if let Err(e) = checked {
        coord::fail_unit(&app, &id, &work, &format!("rejected result: {e}"));
        return Err(ApiErr::invalid(e));
    }
    if let Err(e) = coord::accept_result(&app, &id, &work, meta, bytes) {
        let _ = std::fs::remove_file(app.paths.work_result(&run_id, &work));
        return Err(e);
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn work_fail(
    State(app): State<SharedApp>,
    NodeAuth(id): NodeAuth,
    Path(work): Path<String>,
    Body(f): Body<WorkFailure>,
) -> StatusCode {
    coord::fail_unit(&app, &id, &work, &f.error);
    StatusCode::NO_CONTENT
}
