//! `kage_api_recover`: API schemas from recorded traffic, gRPC reflection or GraphQL.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use kage_api::graphql::introspection::{introspect, to_sdl};
use kage_api::graphql::recover::{RecoverConfig, recover};
use kage_api::grpc::Wire;
use kage_api::grpc::frame::{decode_frames_partial, is_framed};
use kage_api::grpc::reflection::Reflector;
use kage_api::http::{ClientConfig, ClientTransport, Connection, Version};
use kage_proxy::SiteMapQuery;
use noruma_permission::Decision;
use noruma_tool::tool::{BoolFn, Tool, constant};
use serde::Deserialize;

use super::flow::{flow_id, host_of, view};
use super::{
    Def, Reply, bounded, header_pair, integer, kage_tool, object, one_of, parse, string, strings,
};
use crate::error::{KageError, Result};
use crate::guard::GateMode;
use crate::runtime::{KageHandle, lock};

const DESCRIPTION: &str = "Recover an API schema. Passive: sitemap (endpoints seen for host \
`target`, all hosts when empty) and protobuf_infer (decode the protobuf bodies of flow \
`target`). Active, needs approval: grpc_reflection, graphql_introspection, graphql_recover \
(field brute force with `words` or the bundled api wordlist) against URL `target`. Stores the \
result as kage://schema/<n>.";

const PASSIVE: [&str; 2] = ["sitemap", "protobuf_infer"];
const KEEP_SCHEMAS: usize = 32;
const MAX_SERVICES: usize = 20;
const TIMEOUT: Duration = Duration::from_secs(30);
const PREVIEW: usize = 2048;

/// A stored schema.
pub(crate) struct Artifact {
    pub(crate) format: &'static str,
    pub(crate) source: String,
    pub(crate) text: String,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct RecoverIn {
    strategy: String,
    target: String,
    headers: Vec<String>,
    wire: Option<String>,
    words: Vec<String>,
    max_requests: Option<usize>,
}

pub(crate) fn tool(h: &KageHandle) -> Tool {
    let schema = object(
        [
            (
                "strategy",
                one_of(
                    &[
                        "sitemap",
                        "protobuf_infer",
                        "grpc_reflection",
                        "graphql_introspection",
                        "graphql_recover",
                    ],
                    "how to recover the schema",
                ),
            ),
            (
                "target",
                string("host (sitemap), kage://flow URI (protobuf_infer) or endpoint URL"),
            ),
            (
                "headers",
                strings("\"Name: value\" headers for active probes"),
            ),
            (
                "wire",
                one_of(
                    &["grpc", "grpc-web", "grpc-web-text", "connect"],
                    "gRPC wire (default grpc)",
                ),
            ),
            ("words", strings("graphql_recover candidate names")),
            (
                "max_requests",
                integer("graphql_recover budget, 1-300 (default 100)"),
            ),
        ],
        &["strategy"],
    );
    let read_only: BoolFn = Arc::new(|input| {
        parse::<RecoverIn>(input).is_some_and(|i| PASSIVE.contains(&i.strategy.as_str()))
    });
    kage_tool(
        Def {
            name: "kage_api_recover",
            description: DESCRIPTION,
            schema,
            read_only: Some(read_only),
            concurrent: constant(false),
            permissions: Some(Arc::new(|_, input, _| match parse::<RecoverIn>(input) {
                Some(i) if PASSIVE.contains(&i.strategy.as_str()) => Decision::allow(),
                Some(i) => Decision::ask(format!(
                    "kage_api_recover: {} probe against {}",
                    i.strategy,
                    host_of(&i.target).unwrap_or(i.target)
                )),
                None => Decision::ask("kage_api_recover: probe an API"),
            })),
        },
        h,
        run,
    )
}

async fn run(h: KageHandle, input: RecoverIn) -> Result<Reply> {
    if input.strategy != "sitemap" && input.target.is_empty() {
        return Err(KageError::Input(format!("{} needs target", input.strategy)));
    }
    let headers: Vec<(String, String)> = input
        .headers
        .iter()
        .map(|l| header_pair(l))
        .collect::<Result<_>>()?;
    let client = || ClientConfig {
        resolve: Some(h.inner.guard.resolver(GateMode::Approved)),
        timeout: TIMEOUT,
        verify_certificates: false,
    };
    let (format, text) = match input.strategy.as_str() {
        "sitemap" => {
            let q = SiteMapQuery {
                host: input.target.clone(),
                ..SiteMapQuery::default()
            };
            let map = h.store(move |t| Ok(t.sitemap(&q)?)).await?;
            let mut text = String::new();
            let endpoints = map.nodes.iter().filter(|n| n.kind == "endpoint");
            for n in endpoints {
                let _ = writeln!(
                    text,
                    "{} {}{} {:?}",
                    n.methods.join(","),
                    n.host,
                    n.path,
                    n.statuses
                );
            }
            if map.truncated {
                text.push_str("[site map truncated]\n");
            }
            ("sitemap", text)
        }
        "protobuf_infer" => {
            let v = view(&h, &flow_id(&input.target)?, 2 << 20).await?;
            let mut text = String::new();
            for (part, body) in [("request", &v.req_body), ("response", &v.resp_body)] {
                let _ = writeln!(text, "== {part}");
                let _ = writeln!(text, "{}", infer(body));
            }
            ("protobuf-json", text)
        }
        "grpc_reflection" => {
            let wire: Wire = input
                .wire
                .as_deref()
                .unwrap_or("grpc")
                .parse()
                .map_err(KageError::Api)?;
            let mut conn = Connection::open(&client(), &input.target, wire.http_version())
                .await
                .map_err(KageError::Api)?;
            let mut refl = Reflector::new(&input.target, wire, &headers, TIMEOUT);
            let services = refl
                .list_services(&mut conn)
                .await
                .map_err(KageError::Api)?;
            let mut text = format!("services={}\n", services.len());
            for svc in services.iter().take(MAX_SERVICES) {
                let rendered = match refl
                    .pool_for_symbols(&mut conn, std::slice::from_ref(svc))
                    .await
                {
                    Ok(pool) => kage_api::grpc::schema::render(&pool, svc)
                        .unwrap_or_else(|e| format!("// {svc}: {e}")),
                    Err(e) => format!("// {svc}: {e}"),
                };
                let _ = writeln!(text, "{rendered}");
            }
            ("proto", text)
        }
        "graphql_introspection" => {
            let t = ClientTransport::new(client(), Version::Http1, 16 << 20);
            let outcome = introspect(&t, &input.target, &headers)
                .await
                .map_err(KageError::Api)?;
            let text = match &outcome.schema {
                Some(schema) => to_sdl(schema),
                None => {
                    let mut text = "no schema; attempts:\n".to_owned();
                    for a in &outcome.attempts {
                        let _ = writeln!(
                            text,
                            "{} {} {} {}: {}",
                            a.tier, a.variant, a.transport, a.status, a.result
                        );
                    }
                    text
                }
            };
            ("graphql", text)
        }
        "graphql_recover" => {
            let max_requests = bounded("max_requests", input.max_requests.unwrap_or(100), 1..=300)?;
            let candidates = if input.words.is_empty() {
                kage_intruder::wordlist("api")
                    .unwrap_or_default()
                    .lines()
                    .map(str::to_owned)
                    .collect()
            } else {
                input.words.clone()
            };
            let t = ClientTransport::new(client(), Version::Http1, 16 << 20);
            let cfg = RecoverConfig {
                candidates,
                max_requests,
                ..RecoverConfig::default()
            };
            let r = recover(&t, &input.target, &headers, &cfg)
                .await
                .map_err(KageError::Api)?;
            let mut text = format!(
                "complete={} requests_used={} fields={}\n",
                r.complete,
                r.requests_used,
                r.fields_found()
            );
            if let Some(e) = &r.error {
                let _ = writeln!(text, "error={e}");
            }
            text.push_str(&r.to_sdl());
            ("graphql", text)
        }
        other => return Err(KageError::Input(format!("unknown strategy {other:?}"))),
    };
    let n = h.inner.next_id();
    let len = text.len();
    let preview_end = text.floor_char_boundary(PREVIEW);
    let mut out = format!("kage://schema/{n} format={format} bytes={len}\n");
    out.push_str(&text[..preview_end]);
    {
        let mut schemas = lock(&h.inner.schemas);
        schemas.insert(
            n,
            Artifact {
                format,
                source: input.target,
                text,
            },
        );
        while schemas.len() > KEEP_SCHEMAS {
            schemas.pop_first();
        }
    }
    Ok(Reply::new(
        out,
        format!("call kage_inspect kage://schema/{n}"),
    ))
}

/// Protobuf JSON of a body, gRPC-framed or bare.
fn infer(body: &[u8]) -> String {
    let pretty = |b: &[u8]| {
        kage_api::protobuf::decode(b).map_or_else(
            |e| format!("undecodable: {e}"),
            |v| serde_json::to_string_pretty(&v).unwrap_or_default(),
        )
    };
    if body.is_empty() {
        return "empty".to_owned();
    }
    if !is_framed(body) {
        return pretty(body);
    }
    match decode_frames_partial(body) {
        Ok((msgs, _)) => msgs
            .iter()
            .map(|m| pretty(m))
            .collect::<Vec<_>>()
            .join("\n"),
        Err(e) => format!("undecodable frames: {e}"),
    }
}
