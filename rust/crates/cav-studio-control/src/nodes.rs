//! Enrollment codes, node enrollment, tokens, heartbeats and node settings.

use std::collections::VecDeque;

use cav_studio_proto::{
    AgentCommand, AgentEngines, Calibration, CreateEnrollCode, EnrollCode, EnrollCodeCreated,
    EnrollRequest, EnrollResponse, Event, Heartbeat, HeartbeatResponse, Node, NodeState,
    SystemSample, UpdateNode,
};
use serde_json::json;

use crate::error::{ApiErr, ApiResult};
use crate::state::{App, NodeRt};
use crate::store::{CodeRow, NodeRow};
use crate::util::{format_code, hash_secret, new_code, new_id, new_token, normalize_code, now_ms};

pub const DEFAULT_CODE_TTL_SECS: u64 = 600;
pub const MAX_CODE_TTL_SECS: u64 = 7 * 24 * 3600;

fn masked(prefix: &str) -> String {
    format!("{prefix}-****")
}

pub(crate) fn code_view(c: &CodeRow, clear: Option<&str>) -> EnrollCode {
    EnrollCode {
        code: clear.map(format_code).unwrap_or_else(|| masked(&c.prefix)),
        labels: c.labels.clone(),
        created_at: c.created_at,
        expires_at: c.expires_at,
        max_uses: c.max_uses,
        uses: c.uses,
        used_by: c.used_by.clone(),
    }
}

pub fn create_code(app: &App, req: CreateEnrollCode) -> ApiResult<EnrollCodeCreated> {
    let ttl = req.ttl_secs.unwrap_or(DEFAULT_CODE_TTL_SECS);
    if ttl == 0 || ttl > MAX_CODE_TTL_SECS {
        return Err(ApiErr::invalid(format!(
            "ttl_secs must be between 1 and {MAX_CODE_TTL_SECS}"
        )));
    }
    let max_uses = req.max_uses.unwrap_or(1);
    if max_uses == 0 || max_uses > 10_000 {
        return Err(ApiErr::invalid("max_uses must be between 1 and 10000"));
    }
    let code = new_code();
    let now = now_ms();
    let row = CodeRow {
        hash: hash_secret(&app.key, &code),
        prefix: code[..4].to_string(),
        labels: clean_labels(req.labels),
        created_at: now,
        expires_at: now + ttl as i64 * 1000,
        max_uses,
        uses: 0,
        used_by: vec![],
        last_used_at: None,
        revoked: false,
    };
    app.lock().store.insert_code(&row)?;
    let shown = format_code(&code);
    let url = app
        .server_urls
        .first()
        .cloned()
        .unwrap_or_else(|| format!("http://{}", app.cfg.listen));
    Ok(EnrollCodeCreated {
        enroll: code_view(&row, Some(&code)),
        server_urls: app.server_urls.clone(),
        join_command: format!("cav-studio-agent join --server {url} --code {shown}"),
        docker_command: format!(
            "docker run -d -e CAV_STUDIO_SERVER={url} -e CAV_STUDIO_CODE={shown} cav-studio-agent"
        ),
    })
}

pub fn delete_code(app: &App, prefix: &str) -> ApiResult<()> {
    let prefix: String = prefix
        .chars()
        .filter(|c| *c != '-')
        .take(4)
        .collect::<String>()
        .to_uppercase();
    if app.lock().store.revoke_codes(&prefix)? == 0 {
        return Err(ApiErr::not_found(format!(
            "no active code starts with {prefix}"
        )));
    }
    Ok(())
}

fn clean_labels(labels: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = labels
        .into_iter()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    out.sort();
    out.dedup();
    out
}

pub async fn enroll(app: &App, req: EnrollRequest) -> ApiResult<EnrollResponse> {
    let Some(code) = normalize_code(&req.code) else {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        return Err(ApiErr::unauthorized("unknown enrollment code"));
    };
    match enroll_locked(app, &code, req) {
        Err(e) if e.code == "unauthorized" => {
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            Err(e)
        }
        other => other,
    }
}

fn enroll_locked(app: &App, code: &str, req: EnrollRequest) -> ApiResult<EnrollResponse> {
    let hash = hash_secret(&app.key, code);
    let now = now_ms();
    let mut g = app.lock();
    let Some(mut row) = g.store.code_by_hash(&hash)?.filter(|c| !c.revoked) else {
        return Err(ApiErr::unauthorized("unknown enrollment code"));
    };
    if row.expires_at <= now {
        return Err(ApiErr::gone("the enrollment code expired"));
    }
    if row.uses >= row.max_uses {
        return Err(ApiErr::conflict("the enrollment code was already used"));
    }
    let id = new_id("nd");
    let token = new_token();
    let token_hash = hash_secret(&app.key, &token);
    let mut labels = row.labels.clone();
    labels.extend(req.labels.iter().cloned());
    let name = Some(req.name.trim().to_string())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| req.hardware.hostname.clone());
    let cpu_gflops = req.calibration.as_ref().map(|c| c.cpu_gflops);
    let node = Node {
        id: id.clone(),
        name,
        labels: clean_labels(labels),
        state: NodeState::Online,
        hardware: req.hardware,
        calibration: req.calibration,
        agent_version: req.agent_version,
        enrolled_at: now,
        last_seen: now,
        system: None,
        work: None,
        engines: crate::engines::normalized(req.engines, cpu_gflops),
    };
    row.uses += 1;
    row.used_by.push(id.clone());
    row.last_used_at = Some(now);
    let node_row = NodeRow {
        node: node.clone(),
        token_hash: token_hash.clone(),
        revoked: false,
        draining: false,
    };
    g.store.transaction(|s| {
        s.upsert_node(&node_row)?;
        s.record_code_use(&row)
    })?;
    g.tokens.insert(token_hash.clone(), id.clone());
    g.nodes.insert(
        id.clone(),
        NodeRt {
            node,
            token_hash,
            revoked: false,
            draining: false,
            offline: false,
            commands: vec![],
            samples: VecDeque::new(),
        },
    );
    g.emit_node(&app.events, &id);
    app.events.send(Event::EnrollCodeUsed {
        code: masked(&row.prefix),
        node_id: id.clone(),
    });
    let engines: Vec<_> = g.nodes[&id].node.engines.iter().map(|e| e.kind).collect();
    g.activity(
        &app.events,
        "node_enrolled",
        None,
        Some(&id),
        json!({"code": masked(&row.prefix), "engines": engines}),
    );
    tracing::info!(node = %id, "node enrolled");
    drop(g);
    app.wake.notify_one();
    Ok(EnrollResponse {
        node_id: id,
        token,
        heartbeat_secs: app.cfg.heartbeat_secs,
    })
}

/// The node of a bearer token, and whether it is revoked. Any call from an
/// agent counts as a sign of life.
pub fn authenticate(app: &App, token: &str) -> ApiResult<(String, bool)> {
    let hash = hash_secret(&app.key, token);
    let now = now_ms();
    let mut g = app.lock();
    let id = g
        .tokens
        .get(&hash)
        .cloned()
        .ok_or_else(|| ApiErr::unauthorized("unknown node token"))?;
    let rt = g
        .nodes
        .get_mut(&id)
        .ok_or_else(|| ApiErr::unauthorized("unknown node token"))?;
    let revoked = rt.revoked;
    rt.node.last_seen = now;
    if rt.offline && !revoked {
        rt.offline = false;
        tracing::info!(node = %id, "node back online");
        g.emit_node(&app.events, &id);
        g.activity(
            &app.events,
            "node_state",
            None,
            Some(&id),
            json!({"state": "online", "from": "offline"}),
        );
        app.wake.notify_one();
    }
    Ok((id, revoked))
}

fn persist(g: &crate::state::Inner, id: &str) {
    if let Some(rt) = g.nodes.get(id) {
        let row = NodeRow {
            node: rt.node.clone(),
            token_hash: rt.token_hash.clone(),
            revoked: rt.revoked,
            draining: rt.draining,
        };
        if let Err(e) = g.store.upsert_node(&row) {
            tracing::error!(node = id, "saving node: {e}");
        }
    }
}

pub fn heartbeat(app: &App, id: &str, hb: Heartbeat) -> HeartbeatResponse {
    let mut g = app.lock();
    let live_work = g.node_work(id).map(|w| w.work_id);
    let Some(rt) = g.nodes.get_mut(id) else {
        return HeartbeatResponse {
            commands: vec![AgentCommand::Revoked],
        };
    };
    if rt.revoked {
        return HeartbeatResponse {
            commands: vec![AgentCommand::Revoked],
        };
    }
    rt.node.system = Some(hb.system.clone());
    rt.samples.push_back(hb.system);
    while rt.samples.len() > 1000 {
        rt.samples.pop_front();
    }
    let mut commands = std::mem::take(&mut rt.commands);
    if let Some(w) = hb.work_id
        && live_work.as_deref() != Some(w.as_str())
        && !commands
            .iter()
            .any(|c| matches!(c, AgentCommand::Abort { work_id } if *work_id == w))
    {
        commands.push(AgentCommand::Abort { work_id: w });
    }
    if rt.draining && !commands.iter().any(|c| matches!(c, AgentCommand::Drain)) {
        // Repeated so an agent that restarted keeps draining.
        commands.push(AgentCommand::Drain);
    }
    persist(&g, id);
    g.emit_node(&app.events, id);
    HeartbeatResponse { commands }
}

pub fn calibration(app: &App, id: &str, c: Calibration) {
    let mut g = app.lock();
    if let Some(rt) = g.nodes.get_mut(id) {
        rt.node.calibration = Some(c);
    }
    persist(&g, id);
    g.emit_node(&app.events, id);
}

/// `POST /v1/agent/engines`: the agent's engines changed (PyTorch installed,
/// a GPU added); the calibration may come with them.
pub fn set_engines(app: &App, id: &str, req: AgentEngines) {
    let mut g = app.lock();
    if let Some(rt) = g.nodes.get_mut(id) {
        if let Some(c) = req.calibration {
            rt.node.calibration = Some(c);
        }
        let cpu = rt.node.calibration.as_ref().map(|c| c.cpu_gflops);
        rt.node.engines = crate::engines::normalized(req.engines, cpu);
        tracing::info!(node = id, engines = ?rt.node.engines.iter().map(|e| e.kind).collect::<Vec<_>>(), "node engines changed");
    }
    persist(&g, id);
    g.emit_node(&app.events, id);
    drop(g);
    app.wake.notify_one();
}

pub fn get(app: &App, id: &str) -> ApiResult<Node> {
    app.lock()
        .node_view(id)
        .ok_or_else(|| ApiErr::not_found(format!("node {id}")))
}

pub fn update(app: &App, id: &str, req: UpdateNode) -> ApiResult<Node> {
    let mut g = app.lock();
    let rt = g
        .nodes
        .get_mut(id)
        .ok_or_else(|| ApiErr::not_found(format!("node {id}")))?;
    if rt.revoked {
        return Err(ApiErr::conflict("the node is revoked"));
    }
    if let Some(name) = req.name.map(|n| n.trim().to_string()) {
        if name.is_empty() {
            return Err(ApiErr::invalid("the name cannot be empty"));
        }
        rt.node.name = name;
    }
    if let Some(labels) = req.labels {
        rt.node.labels = clean_labels(labels);
    }
    let mut drained = None;
    if let Some(drain) = req.drain
        && drain != rt.draining
    {
        rt.draining = drain;
        rt.commands
            .retain(|c| !matches!(c, AgentCommand::Drain | AgentCommand::Undrain));
        rt.commands.push(if drain {
            AgentCommand::Drain
        } else {
            AgentCommand::Undrain
        });
        drained = Some(drain);
    }
    persist(&g, id);
    if let Some(d) = drained {
        let (state, from) = if d {
            ("draining", "online")
        } else {
            ("online", "draining")
        };
        g.activity(
            &app.events,
            "node_state",
            None,
            Some(id),
            json!({"state": state, "from": from}),
        );
    }
    g.emit_node(&app.events, id);
    let node = g.node_view(id).expect("exists");
    drop(g);
    app.wake.notify_one();
    Ok(node)
}

pub fn system(app: &App, id: &str, since: i64) -> ApiResult<Vec<SystemSample>> {
    let g = app.lock();
    let rt = g
        .nodes
        .get(id)
        .ok_or_else(|| ApiErr::not_found(format!("node {id}")))?;
    let cutoff = since.max(now_ms() - 600_000);
    Ok(rt
        .samples
        .iter()
        .filter(|s| s.t > cutoff)
        .cloned()
        .collect())
}
