//! `kage_repeater`: replays a recorded request with edits, straight to the target.

use std::fmt::Write as _;
use std::time::Duration;

use kage_proxy::{MAX_REPLAY_BODY, ReplayHeader, ReplayHttp, ReplayMode, ReplayRequest};
use kage_rewrite::{Input, PHASE_REQUEST, Request};
use noruma_permission::Decision;
use noruma_tool::tool::{Tool, constant};
use serde::Deserialize;

use super::flow::{flow_id, header_map, host_of, parse_head, render, unhex, view};
use super::inspect::diff_text;
use super::{
    Def, Reply, boolean, bounded, header_pair, integer, kage_tool, object, one_of, parse, string,
    strings,
};
use crate::error::{KageError, Result};
use crate::guard::GateMode;
use crate::runtime::KageHandle;

const DESCRIPTION: &str = "Replay a recorded flow with edits, sent directly to the target \
(byte-faithful) and recorded as a new flow. Edits apply in order: method, url/path, \
remove_headers, set_headers, body/body_hex, replace_old→replace_new; then active request hooks \
unless apply_hooks is false. Prints the status, the new kage://flow URI, a diff against the \
original response, and the start of the new response. Out-of-scope hosts need approval; \
private addresses are always refused unless allowed by the scope.";

const BODY_PREVIEW: usize = 1024;

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct RepeaterIn {
    base_uri: String,
    method: Option<String>,
    url: Option<String>,
    path: Option<String>,
    set_headers: Vec<String>,
    remove_headers: Vec<String>,
    body: Option<String>,
    body_hex: Option<String>,
    replace_old: Option<String>,
    replace_new: Option<String>,
    apply_hooks: Option<bool>,
    persona: Option<String>,
    profile: Option<String>,
    http_version: Option<String>,
    raw_request: Option<String>,
    timeout_ms: Option<u64>,
    /// Exact request bytes for `raw_request`, set by the operator's Repeater tab (never by the
    /// agent), so Latin-1 text from the recorded flow goes back out byte for byte.
    #[serde(skip)]
    raw_wire: Option<Vec<u8>>,
}

pub(crate) fn tool(h: &KageHandle) -> Tool {
    let schema = object(
        [
            (
                "base_uri",
                string("kage://flow URI of the request to replay"),
            ),
            ("method", string("new method")),
            ("url", string("new absolute URL")),
            (
                "path",
                string("new path and query, keeping scheme and host"),
            ),
            (
                "set_headers",
                strings("\"Name: value\" headers to set (replace same name)"),
            ),
            ("remove_headers", strings("header names to remove")),
            ("body", string("new body (UTF-8)")),
            ("body_hex", string("new body as hex")),
            ("replace_old", string("text to replace in the body")),
            ("replace_new", string("replacement for replace_old")),
            (
                "apply_hooks",
                boolean("run active request hooks (default true)"),
            ),
            ("persona", string("session persona key to send as")),
            ("profile", string("browser fingerprint profile id")),
            (
                "http_version",
                one_of(&["1.1", "2", "3"], "HTTP version to offer"),
            ),
            (
                "raw_request",
                string("verbatim HTTP/1 request sent instead of the edited one"),
            ),
            (
                "timeout_ms",
                integer("deadline, 1-60000 ms (default 15000)"),
            ),
        ],
        &["base_uri"],
    );
    let check = h.clone();
    kage_tool(
        Def {
            name: "kage_repeater",
            description: DESCRIPTION,
            schema,
            read_only: constant(false),
            concurrent: constant(false),
            permissions: Some(std::sync::Arc::new(move |_, input, _| {
                permission(&check, parse::<RepeaterIn>(input))
            })),
        },
        h,
        run,
    )
}

fn permission(h: &KageHandle, input: Option<RepeaterIn>) -> Decision {
    let Some(input) = input else {
        return Decision::ask("kage_repeater: replay a flow");
    };
    // Only flows a tool already listed or read are known here: this check runs on the caller's
    // async worker and must not wait on the store.
    let host = match &input.url {
        Some(url) => host_of(url),
        None => flow_id(&input.base_uri)
            .ok()
            .and_then(|id| h.inner.flow_host(&id)),
    };
    // A persona adds its credentials whatever the target, so the user sees who is sent.
    let persona = input
        .persona
        .as_deref()
        .map(|p| format!(" as persona {p}"))
        .unwrap_or_default();
    match host {
        Some(host) if persona.is_empty() && h.inner.guard.in_scope(&host) => Decision::allow(),
        Some(host) if h.inner.guard.in_scope(&host) => {
            Decision::ask(format!("kage_repeater: replay to {host}{persona}"))
        }
        Some(host) => Decision::ask(format!(
            "kage_repeater: replay to out-of-scope host {host}{persona}"
        )),
        None => Decision::ask(format!("kage_repeater: replay {}{persona}", input.base_uri)),
    }
}

/// The request after the input's edits.
struct Edited {
    method: String,
    url: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn edit(
    input: &RepeaterIn,
    method: String,
    url: String,
    head: &str,
    body: Vec<u8>,
) -> Result<Edited> {
    let orig_host = host_of(&url);
    let method = input.method.clone().unwrap_or(method);
    let mut url = input.url.clone().unwrap_or(url);
    if let Some(path) = &input.path {
        let mut u =
            url::Url::parse(&url).map_err(|e| KageError::Input(format!("URL {url}: {e}")))?;
        let (p, q) = path
            .split_once('?')
            .map_or((path.as_str(), None), |(p, q)| (p, Some(q)));
        u.set_path(p);
        u.set_query(q);
        url = u.into();
    }
    let mut headers = parse_head(head).1;
    if host_of(&url) != orig_host {
        headers.retain(|(n, _)| !n.eq_ignore_ascii_case("host"));
    }
    headers.retain(|(n, _)| {
        !input
            .remove_headers
            .iter()
            .any(|r| r.eq_ignore_ascii_case(n))
    });
    for line in &input.set_headers {
        let (name, value) = header_pair(line)?;
        headers.retain(|(n, _)| !n.eq_ignore_ascii_case(&name));
        headers.push((name, value));
    }
    let mut body = match (&input.body, &input.body_hex) {
        (Some(_), Some(_)) => {
            return Err(KageError::Input("give body or body_hex, not both".into()));
        }
        (Some(b), None) => b.clone().into_bytes(),
        (None, Some(x)) => unhex(x)?,
        (None, None) => body,
    };
    match (&input.replace_old, &input.replace_new) {
        (Some(old), Some(new)) if !old.is_empty() => {
            body = replace(&body, old.as_bytes(), new.as_bytes())
        }
        (None, None) => {}
        _ => {
            return Err(KageError::Input(
                "replace_old (non-empty) and replace_new go together".into(),
            ));
        }
    }
    Ok(Edited {
        method,
        url,
        headers,
        body,
    })
}

fn replace(hay: &[u8], old: &[u8], new: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(hay.len());
    let mut i = 0;
    while i < hay.len() {
        if hay[i..].starts_with(old) {
            out.extend_from_slice(new);
            i += old.len();
        } else {
            out.push(hay[i]);
            i += 1;
        }
    }
    out
}

/// Runs the active request hooks over `e`, as the proxy would.
fn apply_hooks(h: &KageHandle, e: Edited) -> Result<Edited> {
    let Some(hooks) = h.inner.traffic.tamper_hooks() else {
        return Ok(e);
    };
    let url: http::Uri = e
        .url
        .parse()
        .map_err(|err| KageError::Input(format!("URL {}: {err}", e.url)))?;
    let input = Input {
        request: Request {
            method: e.method.clone(),
            url,
            header: header_map(&e.headers),
            body: e.body.clone(),
        },
        ..Input::default()
    };
    let res = hooks.apply(PHASE_REQUEST, input, None);
    if !res.changed {
        return Ok(e);
    }
    let r = res.request;
    let headers = r
        .header
        .iter()
        .flat_map(|(n, vs)| {
            vs.iter()
                .map(move |v| (n.clone(), String::from_utf8_lossy(v).into_owned()))
        })
        .collect();
    Ok(Edited {
        method: r.method,
        url: r.url.to_string(),
        headers,
        body: r.body,
    })
}

/// Replays flow `base_id` as the verbatim HTTP/1 `raw` request (operator-approved; same path as
/// the tool's `raw_request`).
#[cfg(feature = "tui")]
pub(crate) async fn replay_raw(h: KageHandle, base_id: String, raw: Vec<u8>) -> Result<Reply> {
    run(
        h,
        RepeaterIn {
            base_uri: format!("kage://flow/{base_id}"),
            raw_wire: Some(raw),
            ..RepeaterIn::default()
        },
    )
    .await
}

async fn run(h: KageHandle, mut input: RepeaterIn) -> Result<Reply> {
    let id = flow_id(&input.base_uri)?;
    let timeout = bounded("timeout_ms", input.timeout_ms.unwrap_or(15_000), 1..=60_000)?;
    let http_version = match input.http_version.as_deref() {
        None => None,
        Some("1.1") => Some(ReplayHttp::Http1),
        Some("2") => Some(ReplayHttp::Http2),
        Some("3") => Some(ReplayHttp::Http3),
        Some(v) => return Err(KageError::Input(format!("unknown http_version {v:?}"))),
    };
    let orig = view(&h, &id, MAX_REPLAY_BODY).await?;
    let raw = input
        .raw_wire
        .take()
        .or_else(|| input.raw_request.take().map(String::into_bytes));
    if raw.is_some() {
        let edits = input.method.is_some()
            || input.path.is_some()
            || !input.set_headers.is_empty()
            || !input.remove_headers.is_empty()
            || input.body.is_some()
            || input.body_hex.is_some()
            || input.replace_old.is_some()
            || input.replace_new.is_some();
        if edits {
            return Err(KageError::Input(
                "raw_request replaces the request; only url may accompany it".into(),
            ));
        }
    }
    let mut req = edit(
        &input,
        orig.method.clone(),
        orig.url.clone(),
        &orig.req_head,
        orig.req_body.clone(),
    )?;
    if raw.is_none() && input.apply_hooks.unwrap_or(true) {
        req = apply_hooks(&h, req)?;
    }
    let replay_url = req.url.clone();
    let replay = ReplayRequest {
        method: req.method,
        url: req.url,
        headers: req
            .headers
            .into_iter()
            .map(|(name, value)| ReplayHeader { name, value })
            .collect(),
        body: req.body,
        apply_rules: false,
        mode: if input.profile.is_some() {
            ReplayMode::Fingerprint
        } else {
            ReplayMode::Raw
        },
        http_version,
        raw,
        resolve: Some(h.inner.guard.resolver(GateMode::Approved)),
        persona: input.persona,
        macro_gate: None,
        profile: input.profile,
        parent_id: id,
        tag: String::new(),
        origin: String::new(),
    };
    let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout);
    let res = h.inner.traffic.replay(replay, Some(deadline)).await?;
    let mut out = format!(
        "status={} http={:?} {}ms",
        res.status, res.http_version, res.duration_ms
    );
    let hint = if res.exchange_id.is_empty() {
        out.push('\n');
        "the replay was not recorded".to_owned()
    } else {
        let _ = writeln!(out, " kage://flow/{}", res.exchange_id);
        h.inner.remember_flow(&res.exchange_id, &replay_url);
        if let Ok(new) = view(&h, &res.exchange_id, MAX_REPLAY_BODY).await {
            out.push_str(&diff_text(&orig, &new));
        }
        format!("call kage_inspect kage://flow/{}", res.exchange_id)
    };
    let head_end = res.raw.find("\r\n\r\n").map_or(res.raw.len(), |i| i + 4);
    out.push_str(res.raw[..head_end].trim_end());
    out.push_str("\n\n");
    let preview = &res.body[..res.body.len().min(BODY_PREVIEW)];
    out.push_str(&render(preview));
    Ok(Reply::new(out, hint))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(json: &str) -> RepeaterIn {
        serde_json::from_str(json).expect("input")
    }

    #[test]
    fn edits_apply_in_order() {
        let i = input(
            r#"{"base_uri":"kage://flow/1","path":"/b?x=1","remove_headers":["x-old"],
                "set_headers":["X-New: 1","accept: */*"],"replace_old":"a","replace_new":"bb"}"#,
        );
        let e = edit(
            &i,
            "GET".into(),
            "http://h.test/a".into(),
            "GET /a HTTP/1.1\r\nHost: h.test\r\nX-Old: 1\r\nAccept: text/html\r\n",
            b"aXa".to_vec(),
        )
        .expect("edit");
        assert_eq!(e.url, "http://h.test/b?x=1");
        assert_eq!(
            e.headers,
            vec![
                ("Host".to_owned(), "h.test".to_owned()),
                ("X-New".to_owned(), "1".to_owned()),
                ("accept".to_owned(), "*/*".to_owned()),
            ]
        );
        assert_eq!(e.body, b"bbXbb");
    }

    #[test]
    fn host_change_drops_host_header_and_conflicts_fail() {
        let i = input(r#"{"base_uri":"kage://flow/1","url":"http://other.test/"}"#);
        let e = edit(
            &i,
            "GET".into(),
            "http://h.test/".into(),
            "GET / HTTP/1.1\r\nHost: h.test\r\n",
            Vec::new(),
        )
        .expect("edit");
        assert!(e.headers.is_empty(), "Host must follow the new URL");
        let i = input(r#"{"base_uri":"kage://flow/1","body":"a","body_hex":"61"}"#);
        assert!(edit(&i, "GET".into(), "http://h.test/".into(), "", Vec::new()).is_err());
        let i = input(r#"{"base_uri":"kage://flow/1","replace_old":"a"}"#);
        assert!(edit(&i, "GET".into(), "http://h.test/".into(), "", Vec::new()).is_err());
    }
}
