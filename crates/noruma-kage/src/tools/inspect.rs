//! `kage_inspect`: reads any `kage://` object in views and slices.

use std::fmt::Write as _;

use kage_api::grpc::frame::decode_frames_partial;
use kage_proxy::{ScanView, SnippetFormat};
use kage_scan::ScanInput;
use noruma_tool::tool::{Tool, allow_read_only, always};
use regex::bytes::Regex;
use serde::Deserialize;

use super::flow::{flow_id, hex, view};
use super::{
    Def, Reply, bounded, hook_reload, integer, intruder, kage_tool, oast, object, one_of, string,
};
use crate::error::{KageError, Result};
use crate::guard::MAX_OUTPUT_BYTES;
use crate::runtime::{KageHandle, lock};
use crate::uri::KageUri;

const DESCRIPTION: &str = "Read a kage:// object. Flows: view summary (default), request, response, \
decoded (content-decoded body of `part`), protobuf, grpc, snippet, scan (passive scanner), \
diff (against diff_uri), stream (WebSocket/SSE messages from `offset`). ws, blob, job, hook, \
schema and oast URIs have one view (jobs also request/response with `row`). Selectors apply in \
order json_pointer, grep, then the offset/length window; binary data prints as hex.";

const DECODED_MAX: usize = 2 << 20;
const SUMMARY_MAX: usize = 64 << 10;
const GREP_CONTEXT: usize = 80;
const GREP_MATCHES: usize = 20;
const STREAM_PAGE: i32 = 20;

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct InspectIn {
    uri: String,
    view: Option<String>,
    part: Option<String>,
    offset: Option<i64>,
    length: Option<i64>,
    json_pointer: Option<String>,
    grep: Option<String>,
    snippet_format: Option<String>,
    diff_uri: Option<String>,
    row: Option<u64>,
}

pub(crate) fn tool(h: &KageHandle) -> Tool {
    let schema = object(
        [
            ("uri", string("kage:// URI to read")),
            (
                "view",
                one_of(
                    &[
                        "summary", "request", "response", "decoded", "protobuf", "grpc", "snippet",
                        "scan", "diff", "stream",
                    ],
                    "view of a flow or job (default summary)",
                ),
            ),
            (
                "part",
                one_of(
                    &["request", "response"],
                    "body for decoded/protobuf/grpc (default response)",
                ),
            ),
            (
                "offset",
                integer("byte offset of the window; message offset for stream (default 0)"),
            ),
            (
                "length",
                integer("window length in bytes, 1-4096 (default 4096)"),
            ),
            ("json_pointer", string("RFC 6901 pointer into a JSON body")),
            (
                "grep",
                string("regex; prints each match with 80 bytes of context (max 20)"),
            ),
            (
                "snippet_format",
                one_of(&["curl", "python", "http"], "snippet view format"),
            ),
            (
                "diff_uri",
                string("flow URI the diff view compares against"),
            ),
            ("row", integer("job row id for the request/response view")),
        ],
        &["uri"],
    );
    kage_tool(
        Def {
            name: "kage_inspect",
            description: DESCRIPTION,
            schema,
            read_only: always(),
            concurrent: always(),
            permissions: allow_read_only(),
        },
        h,
        run,
    )
}

/// How the offset/length window relates to a view's bytes.
enum Slice {
    /// Not applied yet.
    Window,
    /// The source already read `base..` of `total` bytes.
    Sliced { base: usize, total: usize },
    /// The view used `offset` itself (stream pages); only the output cap applies.
    Whole,
}

/// What a view produced.
struct Out {
    bytes: Vec<u8>,
    slice: Slice,
}

impl Out {
    fn text(s: String) -> Self {
        Self {
            bytes: s.into_bytes(),
            slice: Slice::Window,
        }
    }
}

async fn run(h: KageHandle, input: InspectIn) -> Result<Reply> {
    let uri: KageUri = input.uri.parse()?;
    let offset = bounded("offset", input.offset.unwrap_or(0), 0..=i64::MAX)?;
    let length = bounded("length", input.length.unwrap_or(4096), 1..=4096)?;
    let view_name = input.view.as_deref().unwrap_or("summary");
    let flow_view = matches!(uri, KageUri::Flow(_));
    let job_view = matches!(uri, KageUri::Job(_)) && matches!(view_name, "request" | "response");
    if !flow_view && !job_view && input.view.as_deref().is_some_and(|v| v != "summary") {
        return Err(KageError::Input(format!(
            "view {view_name} does not apply to {uri}"
        )));
    }
    let out = match &uri {
        KageUri::Flow(id) => flow(&h, id, view_name, &input, offset).await?,
        KageUri::Ws { flow, index } => ws(&h, flow, *index).await?,
        KageUri::Blob(hash) => {
            let key = hash.clone();
            let (bytes, total) = h
                .store(move |t| Ok(t.blob_range(&key, offset, length)?))
                .await?;
            Out {
                bytes,
                slice: Slice::Sliced {
                    base: usize::try_from(offset).unwrap_or(usize::MAX),
                    total: usize::try_from(total).unwrap_or(0),
                },
            }
        }
        KageUri::Job(id) => {
            let job = lock(&h.inner.jobs)
                .get(id)
                .cloned()
                .ok_or_else(|| KageError::NotFound(uri.to_string()))?;
            let job = lock(&job);
            Out::text(if job_view {
                let row = input
                    .row
                    .ok_or_else(|| KageError::Input(format!("view {view_name} needs row")))?;
                intruder::row_text(&job, row, view_name == "request")?
            } else {
                intruder::summary(*id, &job)
            })
        }
        KageUri::Hook(slot) => Out::text(hook_reload::describe(&h, slot)?),
        KageUri::Schema(n) => {
            let text = lock(&h.inner.schemas)
                .get(n)
                .map(|a| format!("format={} source={}\n{}", a.format, a.source, a.text))
                .ok_or_else(|| KageError::NotFound(uri.to_string()))?;
            Out::text(text)
        }
        KageUri::Oast(nonce) => Out::text(oast::describe(&h, nonce).await?),
    };
    let text = select(out, &input, offset, length)?;
    Ok(Reply::new(
        text,
        format!("call kage_inspect {uri} with offset/length, grep or json_pointer"),
    ))
}

async fn flow(
    h: &KageHandle,
    id: &str,
    view_name: &str,
    input: &InspectIn,
    offset: i64,
) -> Result<Out> {
    let request_part = match input.part.as_deref().unwrap_or("response") {
        "request" => true,
        "response" => false,
        other => return Err(KageError::Input(format!("unknown part {other:?}"))),
    };
    let body = |v: ScanView| {
        if request_part {
            v.req_body
        } else {
            v.resp_body
        }
    };
    Ok(match view_name {
        "summary" => {
            let v = view(h, id, SUMMARY_MAX).await?;
            let size = |b: &[u8]| {
                if b.len() >= SUMMARY_MAX {
                    format!("{SUMMARY_MAX}+")
                } else {
                    b.len().to_string()
                }
            };
            Out::text(format!(
                "{} {}\nstatus={} content_type={} req_body={}B resp_body={}B\n\n{}\n{}",
                v.method,
                v.url,
                v.status,
                v.content_type,
                size(&v.req_body),
                size(&v.resp_body),
                v.req_head.trim_end(),
                v.resp_head.trim_end()
            ))
        }
        "request" | "response" => {
            let key = id.to_owned();
            let (req, resp) = h.store(move |t| Ok(t.get(&key)?)).await?;
            Out::text(if view_name == "request" { req } else { resp })
        }
        "decoded" => Out {
            bytes: body(view(h, id, DECODED_MAX).await?),
            slice: Slice::Window,
        },
        "protobuf" => {
            let value = kage_api::protobuf::decode(&body(view(h, id, DECODED_MAX).await?))
                .map_err(KageError::Api)?;
            Out::text(pretty(&value))
        }
        "grpc" => {
            let (msgs, trailers) = decode_frames_partial(&body(view(h, id, DECODED_MAX).await?))
                .map_err(KageError::Api)?;
            let mut text = String::new();
            for (i, m) in msgs.iter().enumerate() {
                let decoded = kage_api::protobuf::decode(m)
                    .map_or_else(|e| format!("undecodable: {e}"), |v| pretty(&v));
                let _ = writeln!(text, "message {i}:\n{decoded}");
            }
            for (k, v) in trailers {
                let _ = writeln!(text, "trailer {k}: {v}");
            }
            Out::text(text)
        }
        "snippet" => {
            let format: SnippetFormat = input
                .snippet_format
                .as_deref()
                .unwrap_or("curl")
                .parse()
                .map_err(KageError::Input)?;
            let key = id.to_owned();
            let text = h
                .store(move |t| Ok(t.export_snippet(&key, format)?))
                .await?
                .ok_or_else(|| KageError::NotFound(format!("flow {id}")))?;
            Out::text(text)
        }
        "scan" => {
            let v = view(h, id, DECODED_MAX).await?;
            let scanner = h.inner.scanner();
            let outcome = tokio::task::spawn_blocking(move || {
                scanner.scan(&ScanInput {
                    url: &v.url,
                    url_template: &v.url_template,
                    method: &v.method,
                    status: v.status,
                    req_head: &v.req_head,
                    req_body: &v.req_body,
                    resp_head: &v.resp_head,
                    resp_body: &v.resp_body,
                    content_type: &v.content_type,
                })
            })
            .await
            .map_err(|e| KageError::Task(e.to_string()))?;
            Out::text(scan_text(&outcome))
        }
        "diff" => {
            let other = input
                .diff_uri
                .as_deref()
                .ok_or_else(|| KageError::Input("view diff needs diff_uri".into()))?;
            let other = flow_id(other)?;
            let a = view(h, id, DECODED_MAX).await?;
            let b = view(h, &other, DECODED_MAX).await?;
            Out::text(diff_text(&a, &b))
        }
        "stream" => {
            let key = id.to_owned();
            let off = i32::try_from(offset).unwrap_or(i32::MAX);
            let (msgs, total) = h
                .store(move |t| Ok(t.stream_messages(&key, off, STREAM_PAGE)?))
                .await?;
            let mut text = format!("total={total}\n");
            for (i, m) in msgs.iter().enumerate() {
                let _ = writeln!(
                    text,
                    "kage://ws/{id}/{} {} {} {}",
                    i64::from(off) + i64::try_from(i).unwrap_or(0),
                    m.direction,
                    m.msg_type,
                    kage_proxy::stream_tool_preview(m)
                );
            }
            Out {
                bytes: text.into_bytes(),
                slice: Slice::Whole,
            }
        }
        other => return Err(KageError::Input(format!("unknown view {other:?}"))),
    })
}

async fn ws(h: &KageHandle, flow: &str, index: u32) -> Result<Out> {
    let key = flow.to_owned();
    let off = i32::try_from(index).unwrap_or(i32::MAX);
    let (msgs, _) = h
        .store(move |t| Ok(t.stream_messages(&key, off, 1)?))
        .await?;
    let m = msgs
        .into_iter()
        .next()
        .ok_or_else(|| KageError::NotFound(format!("kage://ws/{flow}/{index}")))?;
    let mut text = format!(
        "direction={} type={} size={}{}\n",
        m.direction,
        m.msg_type,
        m.size,
        if m.truncated { " truncated" } else { "" }
    );
    if !m.blob.is_empty() {
        let _ = writeln!(text, "full payload: kage://blob/{}", m.blob);
    }
    text.push_str(&kage_proxy::stream_tool_preview(&m));
    Ok(Out::text(text))
}

fn pretty(v: &serde_json::Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string())
}

fn scan_text(o: &kage_scan::ScanOutcome) -> String {
    let mut text = format!("issues={}\n", o.issues.len());
    for i in &o.issues {
        let _ = writeln!(
            text,
            "{} {} {}: {}",
            i.rule_id,
            i.severity.as_str(),
            i.title,
            i.evidence
        );
    }
    for e in &o.errors {
        let _ = writeln!(text, "error {}: {}", e.script, e.message);
    }
    text
}

/// Response comparison of two flows.
pub(crate) fn diff_text(a: &ScanView, b: &ScanView) -> String {
    fn resp(v: &ScanView) -> kage_diff::Resp<'_> {
        kage_diff::Resp {
            status: u16::try_from(v.status).unwrap_or(0),
            content_type: &v.content_type,
            body: &v.resp_body,
        }
    }
    let r = kage_diff::compare(&resp(a), &resp(b));
    format!(
        "similarity={:.3} kind={:?} status_equal={} changed={}\n",
        r.similarity,
        r.kind,
        r.status_equal,
        r.changed.join(",")
    )
}

/// Applies json_pointer, grep and the window, in that order.
fn select(out: Out, input: &InspectIn, offset: i64, length: i64) -> Result<String> {
    let mut bytes = out.bytes;
    let mut slice = out.slice;
    if let Some(ptr) = &input.json_pointer {
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| KageError::Input(format!("json_pointer needs a JSON body: {e}")))?;
        let found = v
            .pointer(ptr)
            .ok_or_else(|| KageError::NotFound(format!("json_pointer {ptr}")))?;
        bytes = pretty(found).into_bytes();
        // A source that already used `offset` must not apply it again.
        if !matches!(slice, Slice::Window) {
            slice = Slice::Whole;
        }
    }
    if let Some(pattern) = &input.grep {
        let re = Regex::new(pattern).map_err(|e| KageError::Input(format!("grep: {e}")))?;
        let mut text = String::new();
        let matches = re.find_iter(&bytes).take(GREP_MATCHES);
        for m in matches {
            let start = m.start().saturating_sub(GREP_CONTEXT);
            let end = (m.end() + GREP_CONTEXT).min(bytes.len());
            let _ = writeln!(text, "@{}: {}", m.start(), render_range(&bytes, start, end));
        }
        if text.is_empty() {
            text.push_str("no matches\n");
        }
        bytes = text.into_bytes();
        if !matches!(slice, Slice::Window) {
            slice = Slice::Whole;
        }
    }
    let length = usize::try_from(length).unwrap_or(usize::MAX);
    Ok(match slice {
        Slice::Whole => String::from_utf8_lossy(&bytes).into_owned(),
        Slice::Window => {
            let total = bytes.len();
            let start = usize::try_from(offset).unwrap_or(usize::MAX).min(total);
            fit_window(&bytes, start, length, 0, total)
        }
        Slice::Sliced { base, total } => fit_window(&bytes, 0, length, base, total),
    })
}

/// Room left for the range note in a capped output.
const NOTE_RESERVE: usize = 64;

/// `bytes[start..start + length]`, shrunk so that it renders (text, or hex at two characters
/// per byte) within the output cap, with a note giving the range shown (offset by `base`) when
/// it is not all of `total`.
fn fit_window(bytes: &[u8], start: usize, length: usize, base: usize, total: usize) -> String {
    let budget = MAX_OUTPUT_BYTES - NOTE_RESERVE;
    let end = start.saturating_add(length.min(budget)).min(bytes.len());
    let (start, end, mut text) = match text_range(bytes, start, end) {
        Some((s, e)) => (s, e, String::from_utf8_lossy(&bytes[s..e]).into_owned()),
        None => {
            let end = end.min(start + (budget - 4) / 2);
            (start, end, format!("hex:{}", hex(&bytes[start..end])))
        }
    };
    let (shown_start, shown_end) = (base + start, base + end);
    if shown_start > 0 || shown_end < total {
        let _ = write!(text, "\n[bytes {shown_start}..{shown_end} of {total}]");
    }
    text
}

fn is_continuation(b: u8) -> bool {
    b & 0xC0 == 0x80
}

/// `start..end` moved inward past cut UTF-8 sequences, when the range is text: valid UTF-8
/// without NUL.
fn text_range(bytes: &[u8], start: usize, end: usize) -> Option<(usize, usize)> {
    let mut s = start;
    while s < end && s - start < 3 && is_continuation(bytes[s]) {
        s += 1;
    }
    let mut e = end;
    while e > s && end - e < 3 && e < bytes.len() && is_continuation(bytes[e]) {
        e -= 1;
    }
    std::str::from_utf8(&bytes[s..e])
        .ok()
        .filter(|t| !t.contains('\0'))
        .map(|_| (s, e))
}

/// `bytes[start..end]` as text when it is text (edges moved past cut characters), else hex.
fn render_range(bytes: &[u8], start: usize, end: usize) -> String {
    match text_range(bytes, start, end) {
        Some((s, e)) => String::from_utf8_lossy(&bytes[s..e]).into_owned(),
        None => format!("hex:{}", hex(&bytes[start..end])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(json: &str) -> InspectIn {
        serde_json::from_str(json).expect("input")
    }

    #[test]
    fn windows_fit_the_cap_and_keep_text() {
        // Binary: hex doubles the size, so fewer bytes fit; the note gives the next offset.
        let bin = vec![0u8; 10_000];
        let w = fit_window(&bin, 0, 4096, 0, bin.len());
        assert!(w.len() <= MAX_OUTPUT_BYTES, "{}", w.len());
        assert!(w.ends_with(" of 10000]"), "{w}");
        // Text cut inside a 2-byte character: edges move inward instead of falling back to hex.
        let text = "é".repeat(3000);
        let w = fit_window(text.as_bytes(), 1, 4096, 0, text.len());
        assert!(w.starts_with('é') && !w.starts_with("hex:"), "{}", &w[..16]);
        assert!(w.len() <= MAX_OUTPUT_BYTES);
        let shown: Vec<&str> = w.rsplit(['[', ']']).collect();
        assert!(shown[1].starts_with("bytes 2.."), "{shown:?}");
        // A source that already used the offset keeps absolute positions.
        assert_eq!(
            fit_window(b"abc", 0, 4096, 100, 200),
            "abc\n[bytes 100..103 of 200]"
        );
    }

    #[test]
    fn selectors_apply_in_order() {
        let body = br#"{"a":{"b":"needle here"},"c":1}"#.to_vec();
        let out = |b: &[u8]| Out {
            bytes: b.to_vec(),
            slice: Slice::Window,
        };
        let i = input(r#"{"uri":"x","json_pointer":"/a/b"}"#);
        assert_eq!(
            select(out(&body), &i, 0, 4096).expect("ptr"),
            "\"needle here\""
        );
        let i = input(r#"{"uri":"x","grep":"needle"}"#);
        assert_eq!(
            select(out(&body), &i, 0, 4096).expect("grep"),
            format!("@11: {}\n", String::from_utf8_lossy(&body))
        );
        let i = input(r#"{"uri":"x"}"#);
        assert_eq!(
            select(out(&body), &i, 2, 3).expect("window"),
            "a\":\n[bytes 2..5 of 31]"
        );
        let i = input(r#"{"uri":"x","json_pointer":"/a"}"#);
        assert!(select(out(b"not json"), &i, 0, 10).is_err());
    }
}
