//! Axum HTTP router, auth, CORS, and inference dispatch for the auth gateway.

use std::collections::HashSet;
use std::mem::DropGuard;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use futures::StreamExt as _;
use http::header::{CACHE_CONTROL, CONNECTION, CONTENT_TYPE};
use noruma_auth::store::now_ms;
use noruma_auth::{AuthProvider, Pool};
use noruma_llm::{Ctx, ProviderFormat};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::clients::{ClientScope, ClientTable};
use crate::codec::{self, ParsedRequest, anthropic, chat, responses};
use crate::error::{Result, classify_auth_error, classify_error};
use crate::models::{ModelCatalog, ModelListRow};
use crate::session::resolve_session_key;
use crate::token::constant_time_eq;

const GATEWAY_WIDE_FORBIDDEN: &str =
    "client tokens cannot read gateway-wide usage or credential health";
const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// Shared runtime state of the gateway HTTP server.
pub struct GatewayState {
    pub pool: Pool,
    pub catalog: ModelCatalog,
    pub gateway_token: Option<String>,
    pub clients: Option<Arc<ClientTable>>,
    pub no_auth: bool,
    pub trust_proxy_headers: bool,
    pub version: &'static str,
}

impl GatewayState {
    async fn enabled_providers(&self) -> HashSet<AuthProvider> {
        self.pool
            .accounts(None)
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|a| a.disabled_cause.is_none())
            .map(|a| a.provider)
            .collect()
    }

    /// The configured catalog with each `enabled` provider without a `[models]` allowlist
    /// replaced by the pool's discovered list (live, or bundled when the live call fails).
    async fn served_catalog(&self, enabled: &HashSet<AuthProvider>) -> ModelCatalog {
        let mut found = Vec::with_capacity(enabled.len());
        for &p in enabled {
            if self.catalog.is_overridden(p) {
                continue;
            }
            match self.pool.discover_models(p, false).await {
                Ok(d) => found.push(d),
                Err(err) => tracing::warn!(
                    %err,
                    provider = %p,
                    "model discovery failed; using configured catalog"
                ),
            }
        }
        self.catalog.with_discovered(&found)
    }
}

#[derive(Clone)]
enum AuthIdentity {
    Unscoped,
    Scoped(Arc<ClientScope>),
}

impl AuthIdentity {
    fn client(&self) -> Option<&ClientScope> {
        match self {
            AuthIdentity::Unscoped => None,
            AuthIdentity::Scoped(c) => Some(c.as_ref()),
        }
    }

    fn client_arc(&self) -> Option<Arc<ClientScope>> {
        match self {
            AuthIdentity::Unscoped => None,
            AuthIdentity::Scoped(c) => Some(Arc::clone(c)),
        }
    }
}

#[derive(Clone, Copy)]
enum WireFormat {
    Anthropic,
    Responses,
    Chat,
}

impl WireFormat {
    fn parse(self, body: &Value, headers: &HeaderMap) -> Result<ParsedRequest> {
        match self {
            WireFormat::Anthropic => anthropic::parse(body, headers),
            WireFormat::Responses => responses::parse(body, headers),
            WireFormat::Chat => chat::parse(body, headers),
        }
    }

    fn encode_response(self, comp: &noruma_llm::Completion, model: &str) -> Value {
        match self {
            WireFormat::Anthropic => anthropic::encode_response(comp, model),
            WireFormat::Responses => responses::encode_response(comp, model),
            WireFormat::Chat => chat::encode_response(comp, model),
        }
    }

    fn error(self, status: u16, err_type: &str, message: &str) -> Response {
        match self {
            WireFormat::Anthropic => anthropic::error_response(status, err_type, message),
            WireFormat::Responses => responses::error_response(status, err_type, message),
            WireFormat::Chat => chat::error_response(status, err_type, message),
        }
    }
}

/// Builds the axum [`Router`] exposing all gateway endpoints with CORS and auth.
pub fn build_router(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route("/healthz", get(handle_healthz))
        .route("/v1/models", get(handle_models))
        .route("/v1/usage", get(handle_usage))
        .route("/v1/credentials/check", get(handle_credentials_check))
        .route("/v1/messages", post(handle_messages))
        .route("/v1/responses", post(handle_responses))
        .route("/v1/chat/completions", post(handle_chat))
        .fallback(handle_fallback)
        .with_state(state)
        .layer(DefaultBodyLimit::disable())
        .layer(middleware::from_fn(cors_and_preflight_middleware))
}

async fn cors_and_preflight_middleware(req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_headers(resp.headers_mut());
        return resp;
    }
    let mut resp = next.run(req).await;
    apply_cors_headers(resp.headers_mut());
    resp
}

fn apply_cors_headers(headers: &mut HeaderMap) {
    const CORS: &[(&str, &str)] = &[
        ("access-control-allow-origin", "*"),
        ("access-control-allow-methods", "GET, POST, OPTIONS"),
        (
            "access-control-allow-headers",
            "authorization, content-type, anthropic-version, anthropic-beta, anthropic-user-profile-id, openai-organization, openai-project, x-stainless-*, x-api-key",
        ),
        (
            "access-control-expose-headers",
            "x-request-id, request-id, x-litellm-model-id, x-litellm-model-api-base, x-litellm-response-cost, x-litellm-response-duration-ms, openai-processing-ms",
        ),
        ("access-control-max-age", "86400"),
    ];
    for &(name, val) in CORS {
        headers.insert(HeaderName::from_static(name), HeaderValue::from_static(val));
    }
}

fn json_response(status: StatusCode, body: &Value) -> Response {
    let text = serde_json::to_string(body).unwrap_or_else(|_| "null".to_owned());
    (
        status,
        [
            (CONTENT_TYPE, HeaderValue::from_static("application/json")),
            (
                HeaderName::from_static("x-content-type-options"),
                HeaderValue::from_static("nosniff"),
            ),
        ],
        text,
    )
        .into_response()
}

fn extract_bearer_or_api_key(headers: &HeaderMap) -> Option<String> {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        let trimmed = auth.trim();
        if trimmed.len() > 7 && trimmed[..6].eq_ignore_ascii_case("bearer") {
            let rest = &trimmed[6..];
            if rest.starts_with(char::is_whitespace) {
                let token = rest.trim();
                if !token.is_empty() {
                    return Some(token.to_owned());
                }
            }
        }
    }
    if let Some(api_key) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        let token = api_key.trim();
        if !token.is_empty() {
            return Some(token.to_owned());
        }
    }
    None
}

fn unauthorized_response() -> Response {
    json_response(
        StatusCode::UNAUTHORIZED,
        &json!({ "error": "unauthorized" }),
    )
}

fn authenticate(state: &GatewayState, headers: &HeaderMap) -> Option<AuthIdentity> {
    if state.no_auth && state.clients.is_none() {
        return Some(AuthIdentity::Unscoped);
    }
    let presented = extract_bearer_or_api_key(headers)?;
    if let Some(ref master) = state.gateway_token
        && constant_time_eq(&presented, master)
    {
        return Some(AuthIdentity::Unscoped);
    }
    if let Some(ref clients) = state.clients
        && let Some(scope) = clients.authenticate(&presented)
    {
        return Some(AuthIdentity::Scoped(scope));
    }
    None
}

fn peer_from_headers(state: &GatewayState, headers: &HeaderMap) -> String {
    if state.trust_proxy_headers {
        if let Some(xff) = headers
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(',').next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return xff.to_owned();
        }
        if let Some(xri) = headers
            .get("x-real-ip")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return xri.to_owned();
        }
    }
    "local".to_owned()
}

async fn handle_healthz(State(state): State<Arc<GatewayState>>) -> Response {
    json_response(
        StatusCode::OK,
        &json!({ "ok": true, "version": state.version }),
    )
}

async fn handle_models(State(state): State<Arc<GatewayState>>, headers: HeaderMap) -> Response {
    let Some(identity) = authenticate(&state, &headers) else {
        return unauthorized_response();
    };
    let enabled = state.enabled_providers().await;
    let catalog = state.served_catalog(&enabled).await;
    let models = catalog.list_served(&enabled, |prov, id| {
        identity
            .client()
            .is_none_or(|c| c.allows(prov.as_str(), id))
    });
    let data: Vec<ModelListRow> = models.iter().map(ModelListRow::from).collect();
    json_response(StatusCode::OK, &json!({ "object": "list", "data": data }))
}

async fn handle_usage(State(state): State<Arc<GatewayState>>, headers: HeaderMap) -> Response {
    let Some(identity) = authenticate(&state, &headers) else {
        return unauthorized_response();
    };
    if identity.client().is_some() {
        return json_response(
            StatusCode::FORBIDDEN,
            &json!({ "error": GATEWAY_WIDE_FORBIDDEN }),
        );
    }

    let rows = match state.pool.usage(None, false).await {
        Ok(rows) => rows,
        Err(err) => {
            return json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({ "error": err.to_string() }),
            );
        }
    };

    let reports: Vec<Value> = rows
        .into_iter()
        .filter_map(|(account, report)| {
            let report = report?;
            let mut acct = Map::new();
            acct.insert("identityKey".into(), json!(account.identity_key));
            if let Some(email) = account.email {
                acct.insert("email".into(), json!(email));
            }
            if let Some(org_name) = account.org_name {
                acct.insert("orgName".into(), json!(org_name));
            }
            Some(json!({
                "provider": account.provider,
                "account": Value::Object(acct),
                "limits": report.limits,
                "metadata": report.metadata,
            }))
        })
        .collect();

    json_response(
        StatusCode::OK,
        &json!({
            "generatedAt": now_ms(),
            "reports": reports,
        }),
    )
}

async fn handle_credentials_check(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    let Some(identity) = authenticate(&state, &headers) else {
        return unauthorized_response();
    };
    if identity.client().is_some() {
        return json_response(
            StatusCode::FORBIDDEN,
            &json!({ "error": GATEWAY_WIDE_FORBIDDEN }),
        );
    }

    let rows = match state.pool.check(false).await {
        Ok(rows) => rows,
        Err(err) => {
            return json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({ "error": err.to_string() }),
            );
        }
    };

    let credentials: Vec<Value> = rows
        .into_iter()
        .map(|row| {
            let mut obj = Map::new();
            obj.insert("id".into(), json!(row.id));
            obj.insert("provider".into(), json!(row.provider));
            obj.insert("ok".into(), json!(row.ok));
            if !row.detail.is_empty() {
                obj.insert("reason".into(), json!(row.detail));
            }
            if let Some(email) = row.email {
                obj.insert("email".into(), json!(email));
            }
            if let Some(org_name) = row.org_name {
                obj.insert("orgName".into(), json!(org_name));
            }
            Value::Object(obj)
        })
        .collect();

    json_response(
        StatusCode::OK,
        &json!({
            "generatedAt": now_ms(),
            "credentials": credentials,
        }),
    )
}

async fn handle_messages(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    dispatch_chat(state, WireFormat::Anthropic, headers, body).await
}

async fn handle_responses(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    dispatch_chat(state, WireFormat::Responses, headers, body).await
}

async fn handle_chat(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    dispatch_chat(state, WireFormat::Chat, headers, body).await
}

async fn handle_fallback(State(state): State<Arc<GatewayState>>, req: Request) -> Response {
    if authenticate(&state, req.headers()).is_none() {
        return unauthorized_response();
    }
    json_response(
        StatusCode::NOT_FOUND,
        &json!({ "error": format!("No route: {} {}", req.method(), req.uri().path()) }),
    )
}

async fn dispatch_chat(
    state: Arc<GatewayState>,
    wire: WireFormat,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let Some(identity) = authenticate(&state, &headers) else {
        return unauthorized_response();
    };

    let raw_body: Bytes = match tokio::time::timeout(
        BODY_READ_TIMEOUT,
        axum::body::to_bytes(body, MAX_REQUEST_BODY_BYTES),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(err)) => {
            return wire.error(
                413,
                "invalid_request_error",
                &format!("Request body exceeds limit or could not be read: {err}"),
            );
        }
        Err(_) => {
            return wire.error(
                408,
                "invalid_request_error",
                "Timed out reading request body",
            );
        }
    };

    let body_val: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(err) => {
            return wire.error(
                400,
                "invalid_request_error",
                &format!("Invalid JSON body: {err}"),
            );
        }
    };

    let mut parsed = match wire.parse(&body_val, &headers) {
        Ok(p) => p,
        Err(err) => return wire.error(400, "invalid_request_error", &err.to_string()),
    };

    let enabled = state.enabled_providers().await;
    let catalog = state.served_catalog(&enabled).await;
    let Some(resolved) = catalog.resolve(&parsed.model, &enabled, |prov, id| {
        identity
            .client()
            .is_none_or(|c| c.allows(prov.as_str(), id))
    }) else {
        return wire.error(
            404,
            "invalid_request_error",
            &format!("Unknown model: {}", parsed.model),
        );
    };

    let session_key = resolve_session_key(
        &body_val,
        &headers,
        &parsed.model,
        &parsed.req,
        identity.client().map(ClientScope::session_prefix),
    );
    parsed.req.session_id = Some(session_key);

    if identity.client().is_none() {
        parsed.req.extra_headers = codec::capture_passthrough_headers(&headers);
    } else {
        // Prevent scoped client tokens from spoofing Anthropic OAuth account/device metadata.
        parsed.req.metadata_user_id = None;
    }

    let format = resolved.format();
    if format == ProviderFormat::OpenAiCodex {
        parsed.req.temperature = None;
        parsed.req.top_p = None;
        parsed.req.top_k = None;
        parsed.req.stop.clear();
    }

    let provider = match state.pool.provider(format, &resolved.id) {
        Ok(p) => p,
        Err(err) => {
            let c = classify_auth_error(&err);
            return wire.error(c.status, c.error_type, &c.message);
        }
    };

    let request_id = Uuid::new_v4().to_string();
    let peer = peer_from_headers(&state, &headers);
    tracing::info!(
        request_id = %request_id,
        peer = %peer,
        client = identity.client().map_or("gateway", |c| c.name.as_str()),
        requested_model = %parsed.model,
        provider = %resolved.provider,
        resolved_model = %resolved.id,
        stream = parsed.stream,
        "auth-gateway request"
    );

    let (ctx, cancel) = Ctx::background().with_cancel();
    let cancel_guard = DropGuard::new(cancel, |c| c.cancel());

    if !parsed.stream {
        match provider.complete(&ctx, parsed.req).await {
            Ok(comp) => {
                // Keep client Arc alive until completion finished above.
                let _ = &identity;
                let payload = wire.encode_response(&comp, &parsed.model);
                let mut resp = json_response(StatusCode::OK, &payload);
                apply_attribution_headers(resp.headers_mut(), &request_id, &resolved.id);
                resp
            }
            Err(err) => {
                let c = classify_error(&err);
                wire.error(c.status, c.error_type, &c.message)
            }
        }
    } else {
        const MAX_PRE_STREAM_ROTATIONS: usize = 3;
        let mut attempt = 0usize;
        let empty_headers = HeaderMap::new();
        let (first_event, stream) = loop {
            let mut stream = provider.stream(&ctx, parsed.req.clone());
            // Wait for the first stream event before committing HTTP 200 + SSE headers so
            // pre-first-byte failures (HTTP errors or initial SSE `event: error` /
            // `response.failed`) can rotate credentials or return a classified JSON error.
            match stream.next().await {
                Some(Ok(ev)) => break (Some(ev), stream),
                Some(Err(err)) => {
                    let c = classify_error(&err);
                    // Only rotate at the gateway layer when the error was NOT already handled by
                    // `noruma-llm`'s HTTP establishment rotation loop (e.g. post-200 initial SSE
                    // `event: error` / `response.failed` before the first content event, or 529).
                    let already_rotated_upstream = err
                        .as_http_status()
                        .is_some_and(|h| matches!(h.status, 401 | 402 | 403 | 429));
                    let err_headers = err.as_http_status().map_or(&empty_headers, |h| &h.headers);
                    if !already_rotated_upstream
                        && attempt < MAX_PRE_STREAM_ROTATIONS
                        && matches!(c.status, 401 | 402 | 403 | 429 | 529)
                        && state
                            .pool
                            .rotate(
                                resolved.provider,
                                parsed.req.session_id.as_deref().unwrap_or_default(),
                                &resolved.id,
                                "",
                                Some(c.status),
                                &c.message,
                                err_headers,
                            )
                            .await
                            .is_some()
                    {
                        attempt += 1;
                        continue;
                    }
                    return wire.error(c.status, c.error_type, &c.message);
                }
                None => break (None, stream),
            }
        };

        let cancel_for_body = DropGuard::dismiss(cancel_guard);
        let client_hold = identity.client_arc();
        let body: Body = match wire {
            WireFormat::Anthropic => anthropic::encode_stream(
                first_event,
                stream,
                parsed.model,
                cancel_for_body,
                client_hold,
            ),
            WireFormat::Responses => responses::encode_stream(
                first_event,
                stream,
                parsed.model,
                cancel_for_body,
                client_hold,
            ),
            WireFormat::Chat => chat::encode_stream(
                first_event,
                stream,
                parsed.model,
                parsed.include_stream_usage,
                cancel_for_body,
                client_hold,
            ),
        };

        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(CACHE_CONTROL, "no-cache")
            .header(CONNECTION, "keep-alive")
            .header("x-accel-buffering", "no")
            .body(body)
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        apply_attribution_headers(resp.headers_mut(), &request_id, &resolved.id);
        resp
    }
}

fn apply_attribution_headers(headers: &mut HeaderMap, request_id: &str, model_id: &str) {
    if let Ok(v) = HeaderValue::from_str(request_id) {
        headers.insert(HeaderName::from_static("x-request-id"), v.clone());
        headers.insert(HeaderName::from_static("request-id"), v);
    }
    if let Ok(v) = HeaderValue::from_str(model_id) {
        headers.insert(HeaderName::from_static("x-litellm-model-id"), v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &'static [u8])]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for &(name, val) in pairs {
            h.append(name, HeaderValue::from_bytes(val).unwrap());
        }
        h
    }

    fn token(pairs: &[(&'static str, &'static [u8])]) -> Option<String> {
        extract_bearer_or_api_key(&headers(pairs))
    }

    #[test]
    fn bearer_extraction_edge_cases() {
        assert_eq!(
            token(&[("authorization", b"Bearer abc")]).as_deref(),
            Some("abc")
        );
        assert_eq!(
            token(&[("authorization", b"bearer   abc  ")]).as_deref(),
            Some("abc")
        );
        assert_eq!(
            token(&[("authorization", b"Bearer\ttok")]).as_deref(),
            Some("tok")
        );
        assert_eq!(
            token(&[("authorization", b"Bearer a")]).as_deref(),
            Some("a")
        );
        for bad in [&b"Bearer"[..], b"Bearer ", b"Bearerabc", b"Basic abc"] {
            assert_eq!(token(&[("authorization", bad)]), None, "{bad:?}");
        }

        assert_eq!(
            token(&[("authorization", b"Basic x"), ("x-api-key", b" k ")]).as_deref(),
            Some("k")
        );
        assert_eq!(
            token(&[("authorization", b"Bearer "), ("x-api-key", b"k")]).as_deref(),
            Some("k")
        );
        assert_eq!(
            token(&[("authorization", b"Bearer b"), ("x-api-key", b"k")]).as_deref(),
            Some("b")
        );
        assert_eq!(token(&[("x-api-key", b"   ")]), None);
        assert_eq!(token(&[("x-api-key", b"")]), None);
        assert_eq!(token(&[("authorization", b"Bearer \xff")]), None);
        assert_eq!(token(&[]), None);
    }

    #[test]
    fn attribution_headers_set_three_names() {
        let mut h = HeaderMap::new();
        apply_attribution_headers(&mut h, "rid", "m");
        assert_eq!(h.get("x-request-id").unwrap(), "rid");
        assert_eq!(h.get("request-id").unwrap(), "rid");
        assert_eq!(h.get("x-litellm-model-id").unwrap(), "m");

        let mut h = HeaderMap::new();
        apply_attribution_headers(&mut h, "rid", "bad\nid");
        assert_eq!(h.get("x-request-id").unwrap(), "rid");
        assert_eq!(h.get("request-id").unwrap(), "rid");
        assert!(h.get("x-litellm-model-id").is_none());
    }

    #[test]
    fn cors_headers_exact() {
        let mut h = HeaderMap::new();
        h.insert(
            "access-control-allow-origin",
            HeaderValue::from_static("https://evil"),
        );
        apply_cors_headers(&mut h);
        let origins: Vec<_> = h.get_all("access-control-allow-origin").iter().collect();
        assert_eq!(origins, ["*"]);
        assert_eq!(
            h.get("access-control-allow-methods").unwrap(),
            "GET, POST, OPTIONS"
        );
        assert_eq!(h.get("access-control-max-age").unwrap(), "86400");
        let allow = h
            .get("access-control-allow-headers")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(allow.contains("x-api-key"));
        assert!(allow.contains("anthropic-beta"));
        let expose = h
            .get("access-control-expose-headers")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(expose.contains("x-request-id"));
    }

    #[tokio::test]
    async fn json_response_headers() {
        let resp = json_response(StatusCode::FORBIDDEN, &json!({"error": "x"}));
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            resp.headers().get(CONTENT_TYPE).unwrap(),
            "application/json"
        );
        assert_eq!(
            resp.headers().get("x-content-type-options").unwrap(),
            "nosniff"
        );
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap(),
            json!({"error": "x"})
        );
    }
}
