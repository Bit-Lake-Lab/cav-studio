//! HTTP client of the control's agent API (docs/API.md § Agent endpoints).

use std::time::Duration;

use cav_studio_proto::{
    AgentEngines, ApiError, Calibration, EnrollRequest, EnrollResponse, Heartbeat,
    HeartbeatResponse, Status, WorkFailure, WorkLeaseResponse, WorkMetrics, WorkResultMeta,
    WorkUnit,
};
use reqwest::StatusCode;
use serde::de::DeserializeOwned;

/// Why a call failed.
#[derive(Debug, Clone, PartialEq)]
pub enum CallError {
    /// No answer, a timeout or a 5xx: worth retrying.
    Unreachable(String),
    /// 401: the control does not know this token or code.
    Unauthorized(String),
    /// 403: this node was revoked.
    Forbidden(String),
    /// 409: lease lost, round closed, code used up.
    Conflict(String),
    /// 410: enrollment code expired.
    Gone(String),
    /// Any other answer.
    Rejected(u16, String),
}

impl CallError {
    pub fn retryable(&self) -> bool {
        matches!(self, CallError::Unreachable(_))
    }
}

impl std::fmt::Display for CallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CallError::Unreachable(m) => write!(f, "control unreachable: {m}"),
            CallError::Unauthorized(m) => write!(f, "unauthorized: {m}"),
            CallError::Forbidden(m) => write!(f, "forbidden: {m}"),
            CallError::Conflict(m) => write!(f, "conflict: {m}"),
            CallError::Gone(m) => write!(f, "gone: {m}"),
            CallError::Rejected(s, m) => write!(f, "rejected ({s}): {m}"),
        }
    }
}

impl std::error::Error for CallError {}

pub type CallResult<T> = Result<T, CallError>;

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    base: String,
    token: Option<String>,
}

/// Installs the TLS crypto provider once; call before building any reqwest client.
pub fn install_crypto() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // ring builds with a plain C compiler (no cmake), which keeps the
        // agent image lean; its lack of post-quantum key exchange is accepted.
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

impl Client {
    pub fn new(server: &str, token: Option<String>) -> Client {
        install_crypto();
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(600))
            .pool_idle_timeout(Duration::from_secs(30))
            .user_agent(concat!("cav-studio-agent/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("the HTTP client builds");
        Client {
            http,
            base: server.trim_end_matches('/').to_string(),
            token,
        }
    }

    pub fn server(&self) -> &str {
        &self.base
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn req(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let r = self.http.request(method, self.url(path));
        match &self.token {
            Some(t) => r.bearer_auth(t),
            None => r,
        }
    }

    async fn send(&self, rb: reqwest::RequestBuilder) -> CallResult<reqwest::Response> {
        let resp = rb
            .send()
            .await
            .map_err(|e| CallError::Unreachable(e.to_string()))?;
        let status = resp.status();
        if status.is_success() || status == StatusCode::NOT_MODIFIED {
            return Ok(resp);
        }
        let text = resp.text().await.unwrap_or_default();
        let msg = serde_json::from_str::<ApiError>(&text)
            .map(|e| e.message)
            .unwrap_or(text);
        Err(match status {
            StatusCode::UNAUTHORIZED => CallError::Unauthorized(msg),
            StatusCode::FORBIDDEN => CallError::Forbidden(msg),
            StatusCode::CONFLICT => CallError::Conflict(msg),
            StatusCode::GONE => CallError::Gone(msg),
            s if s.is_server_error() || s == StatusCode::TOO_MANY_REQUESTS => {
                CallError::Unreachable(format!("{s}: {msg}"))
            }
            s => CallError::Rejected(s.as_u16(), msg),
        })
    }

    async fn json<T: DeserializeOwned>(&self, rb: reqwest::RequestBuilder) -> CallResult<T> {
        let resp = self.send(rb).await?;
        resp.json()
            .await
            .map_err(|e| CallError::Unreachable(format!("bad answer: {e}")))
    }

    async fn bytes(&self, rb: reqwest::RequestBuilder) -> CallResult<Vec<u8>> {
        let resp = self.send(rb).await?;
        resp.bytes()
            .await
            .map(|b| b.to_vec())
            .map_err(|e| CallError::Unreachable(format!("download: {e}")))
    }

    pub async fn status(&self) -> CallResult<Status> {
        self.json(
            self.http
                .get(self.url("/v1/status"))
                .timeout(Duration::from_secs(10)),
        )
        .await
    }

    pub async fn enroll(&self, req: &EnrollRequest) -> CallResult<EnrollResponse> {
        self.json(self.http.post(self.url("/v1/agent/enroll")).json(req))
            .await
    }

    pub async fn heartbeat(&self, hb: &Heartbeat) -> CallResult<HeartbeatResponse> {
        self.json(
            self.req(reqwest::Method::POST, "/v1/agent/heartbeat")
                .timeout(Duration::from_secs(15))
                .json(hb),
        )
        .await
    }

    pub async fn calibration(&self, c: &Calibration) -> CallResult<()> {
        self.send(
            self.req(reqwest::Method::POST, "/v1/agent/calibration")
                .json(c),
        )
        .await
        .map(|_| ())
    }

    /// `POST /v1/agent/engines`: the engines changed.
    pub async fn engines(&self, e: &AgentEngines) -> CallResult<()> {
        self.send(self.req(reqwest::Method::POST, "/v1/agent/engines").json(e))
            .await
            .map(|_| ())
    }

    pub async fn calibration_blob(&self, bytes: u64) -> CallResult<Vec<u8>> {
        self.bytes(
            self.req(reqwest::Method::GET, "/v1/agent/calibration/blob")
                .query(&[("bytes", bytes)]),
        )
        .await
    }

    pub async fn claim(&self) -> CallResult<Option<WorkUnit>> {
        let resp = self
            .send(
                self.req(reqwest::Method::POST, "/v1/agent/claim")
                    .timeout(Duration::from_secs(30))
                    .json(&serde_json::json!({})),
            )
            .await?;
        if resp.status() == StatusCode::NO_CONTENT {
            return Ok(None);
        }
        resp.json()
            .await
            .map(Some)
            .map_err(|e| CallError::Unreachable(format!("bad work unit: {e}")))
    }

    pub async fn leave(&self) -> CallResult<()> {
        self.send(self.req(reqwest::Method::POST, "/v1/agent/leave"))
            .await
            .map(|_| ())
    }

    pub async fn dataset(&self, vid: &str) -> CallResult<Vec<u8>> {
        self.bytes(self.req(reqwest::Method::GET, &format!("/v1/agent/datasets/{vid}")))
            .await
    }

    pub async fn vocab(&self, run: &str) -> CallResult<Vec<u8>> {
        self.bytes(self.req(reqwest::Method::GET, &format!("/v1/agent/runs/{run}/vocab")))
            .await
    }

    pub async fn weights(&self, run: &str, round: u32) -> CallResult<Vec<u8>> {
        self.bytes(self.req(
            reqwest::Method::GET,
            &format!("/v1/agent/runs/{run}/weights/{round}"),
        ))
        .await
    }

    pub async fn metrics(&self, work: &str, m: &WorkMetrics) -> CallResult<WorkLeaseResponse> {
        self.json(
            self.req(
                reqwest::Method::POST,
                &format!("/v1/agent/work/{work}/metrics"),
            )
            .timeout(Duration::from_secs(15))
            .json(m),
        )
        .await
    }

    pub async fn lease(&self, work: &str) -> CallResult<WorkLeaseResponse> {
        self.json(
            self.req(
                reqwest::Method::POST,
                &format!("/v1/agent/work/{work}/lease"),
            )
            .timeout(Duration::from_secs(15))
            .json(&serde_json::json!({})),
        )
        .await
    }

    pub async fn result(&self, work: &str, meta: &WorkResultMeta, body: Vec<u8>) -> CallResult<()> {
        let header = serde_json::to_string(meta).expect("meta serializes");
        self.send(
            self.req(
                reqwest::Method::PUT,
                &format!("/v1/agent/work/{work}/result"),
            )
            .header("X-Cav-Result", header)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .body(body),
        )
        .await
        .map(|_| ())
    }

    pub async fn fail(&self, work: &str, error: &str) -> CallResult<()> {
        self.send(
            self.req(
                reqwest::Method::POST,
                &format!("/v1/agent/work/{work}/fail"),
            )
            .json(&WorkFailure {
                error: error.to_string(),
            }),
        )
        .await
        .map(|_| ())
    }
}

/// Exponential backoff with jitter: 0.5 s doubling up to `max`.
#[derive(Debug, Clone)]
pub struct Backoff {
    next: Duration,
    max: Duration,
}

impl Backoff {
    pub fn new(max: Duration) -> Backoff {
        Backoff {
            next: Duration::from_millis(500),
            max,
        }
    }
    pub fn reset(&mut self) {
        self.next = Duration::from_millis(500);
    }
    /// The next wait (with ±25 % jitter).
    pub fn step(&mut self) -> Duration {
        let base = self.next;
        self.next = (self.next * 2).min(self.max);
        base.mul_f64(0.75 + 0.5 * crate::util::jitter())
    }
}
