//! `kage_oast_poll`: out-of-band probe domains and the interactions they receive.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use kage_oast::{Config, Endpoint, Interaction, Session};
use noruma_permission::Decision;
use noruma_tool::tool::{BoolFn, Tool, constant};
use serde::Deserialize;

use super::{Def, Reply, bounded, integer, kage_tool, object, one_of, parse, string};
use crate::error::{KageError, Result};
use crate::runtime::{KageHandle, Shared};

const DESCRIPTION: &str = "Out-of-band (OAST) testing through an Interactsh server. action=mint \
returns `count` probe domains (kage://oast/<nonce> DOMAIN) to plant in payloads; action=poll \
lists DNS/HTTP/SMTP interactions received since the last poll. Read one probe's interactions \
in full with kage_inspect kage://oast/<nonce>.";

const MAX_HITS: usize = 1000;
const POLL_EVERY: Duration = Duration::from_secs(5);

/// The Interactsh session and what it received.
#[derive(Default)]
pub(crate) struct OastState {
    session: Option<Session>,
    labels: HashMap<String, String>,
    hits: VecDeque<Interaction>,
    /// Interactions ever received.
    total: u64,
    /// Interactions `poll` already printed.
    tool_seen: u64,
    poller: bool,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct OastIn {
    action: String,
    count: Option<u32>,
    label: String,
}

pub(crate) fn tool(h: &KageHandle) -> Tool {
    let schema = object(
        [
            (
                "action",
                one_of(&["mint", "poll"], "mint probes or poll interactions"),
            ),
            ("count", integer("probes to mint, 1-10 (default 1)")),
            (
                "label",
                string("note stored with minted probes (max 128 chars)"),
            ),
        ],
        &["action"],
    );
    let read_only: BoolFn =
        Arc::new(|input| parse::<OastIn>(input).is_some_and(|i| i.action == "poll"));
    kage_tool(
        Def {
            name: "kage_oast_poll",
            description: DESCRIPTION,
            schema,
            read_only: Some(read_only),
            concurrent: constant(false),
            permissions: Some(Arc::new(|_, _, _| Decision::allow())),
        },
        h,
        run,
    )
}

async fn run(h: KageHandle, input: OastIn) -> Result<Reply> {
    let s = &h.inner;
    let cfg = s
        .oast_cfg
        .as_ref()
        .ok_or_else(|| KageError::Input("OAST is not configured (KageConfig.oast)".into()))?;
    let mut st = s.oast.lock().await;
    if st.session.is_none() {
        let ep = Endpoint::parse(&cfg.server)?;
        if kage_oast::is_known_public_server(&ep.host) && !cfg.allow_public_server {
            return Err(KageError::Blocked {
                code: "public_oast_server".into(),
                message: format!(
                    "{} is a public Interactsh server; set OastConfig.allow_public_server",
                    ep.host
                ),
            });
        }
        let mut c = Config::new(cfg.server.clone());
        c.token.clone_from(&cfg.token);
        st.session = Some(Session::register(&c).await?);
    }
    let text = match input.action.as_str() {
        "mint" => {
            let count = bounded("count", input.count.unwrap_or(1), 1..=10)?;
            if input.label.chars().count() > 128 {
                return Err(KageError::Input("label exceeds 128 characters".into()));
            }
            let mut out = String::new();
            for _ in 0..count {
                let probe = st
                    .session
                    .as_ref()
                    .expect("session registered above")
                    .next_probe()?;
                let _ = writeln!(
                    out,
                    "kage://oast/{} {} label={}",
                    probe.nonce, probe.domain, input.label
                );
                st.labels.insert(probe.nonce, input.label.clone());
            }
            if !st.poller && s.alerts.is_some() {
                st.poller = true;
                spawn_poller(Arc::clone(&h.inner));
            }
            out
        }
        "poll" => {
            pull(&mut st).await?;
            let base = st.total - st.hits.len() as u64;
            let from = usize::try_from(st.tool_seen.saturating_sub(base)).unwrap_or(usize::MAX);
            let mut out = String::new();
            for it in st.hits.iter().skip(from) {
                let nonce = it.nonce().unwrap_or("?");
                let _ = writeln!(
                    out,
                    "kage://oast/{nonce} {} {} from={} at={} label={}",
                    it.protocol,
                    it.q_type,
                    it.remote_address,
                    it.timestamp.map(|t| t.to_rfc3339()).unwrap_or_default(),
                    st.labels.get(nonce).map_or("", String::as_str)
                );
            }
            st.tool_seen = st.total;
            if out.is_empty() {
                out.push_str("no new interactions\n");
            }
            out
        }
        other => return Err(KageError::Input(format!("unknown action {other:?}"))),
    };
    Ok(Reply::new(text, "call kage_inspect kage://oast/<nonce>"))
}

/// Polls the server once; returns how many interactions arrived.
async fn pull(st: &mut OastState) -> Result<usize> {
    let Some(session) = &st.session else {
        return Ok(0);
    };
    let batch = match session.poll().await {
        // The server forgot the session (restart): register the same keys again.
        Err(kage_oast::Error::Status { status: 400, .. }) => {
            session.register_again().await?;
            session.poll().await?
        }
        r => r?,
    };
    let n = batch.interactions.len();
    for it in batch.interactions {
        if st.hits.len() == MAX_HITS {
            st.hits.pop_front();
        }
        st.hits.push_back(it);
        st.total += 1;
    }
    Ok(n)
}

/// Polls in the background and tells the user when interactions arrive.
fn spawn_poller(s: Arc<Shared>) {
    let net = s.net.clone();
    net.spawn(async move {
        let mut tick = tokio::time::interval(POLL_EVERY);
        loop {
            tokio::select! {
                _ = tick.tick() => {}
                () = s.cancel.cancelled() => break,
            }
            let res = pull(&mut *s.oast.lock().await).await;
            match res {
                Ok(0) => {}
                Ok(n) => {
                    if let Some(alert) = &s.alerts {
                        alert(format!(
                            "[kage] {n} OAST interaction(s) received; call kage_oast_poll with action=poll"
                        ));
                    }
                }
                Err(e) => tracing::warn!(err = %e, "[kage] OAST poll failed"),
            }
        }
    });
}

/// The `kage://oast/<nonce>` view: every stored interaction of the probe.
pub(crate) async fn describe(h: &KageHandle, nonce: &str) -> Result<String> {
    let st = h.inner.oast.lock().await;
    let label = st
        .labels
        .get(nonce)
        .ok_or_else(|| KageError::NotFound(format!("kage://oast/{nonce}")))?;
    let mut out = format!("label={label}\n");
    let hits = st.hits.iter().filter(|it| it.nonce() == Some(nonce));
    for it in hits {
        let _ = writeln!(
            out,
            "{} {} from={} at={}\n{}\n",
            it.protocol,
            it.q_type,
            it.remote_address,
            it.timestamp.map(|t| t.to_rfc3339()).unwrap_or_default(),
            it.raw_request
        );
    }
    Ok(out)
}
