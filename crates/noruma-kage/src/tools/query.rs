//! `kage_query`: one page of recorded flows.

use std::fmt::Write as _;

use kage_proxy::PageQuery;
use noruma_tool::tool::{Tool, allow_read_only, always};
use serde::Deserialize;

use super::{Def, Reply, bounded, integer, kage_tool, object, string};
use crate::error::Result;
use crate::runtime::KageHandle;

const DESCRIPTION: &str = "List flows recorded by the kage proxy, newest first. Filters combine with AND; \
each line is `kage://flow/<id> METHOD STATUS URL CONTENT-TYPE SIZE origin=...`. Read a flow \
with kage_inspect.";

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct QueryIn {
    host: String,
    method: String,
    path: String,
    status: String,
    text: String,
    body: String,
    origin: String,
    limit: Option<i32>,
    page: Option<i32>,
}

pub(crate) fn tool(h: &KageHandle) -> Tool {
    let schema = object(
        [
            ("host", string("host substring")),
            ("method", string("HTTP method")),
            ("path", string("substring of the URL template")),
            ("status", string("status: \"404\" or a class like \"4xx\"")),
            (
                "text",
                string("full-text search over id, host, URL, method, content type"),
            ),
            ("body", string("full-text search over bodies")),
            (
                "origin",
                string("proxy, repeater, intruder, authz, macro, import or api"),
            ),
            ("limit", integer("flows per page, 1-50 (default 20)")),
            ("page", integer("0-based page (default 0)")),
        ],
        &[],
    );
    kage_tool(
        Def {
            name: "kage_query",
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

async fn run(h: KageHandle, input: QueryIn) -> Result<Reply> {
    let limit = bounded("limit", input.limit.unwrap_or(20), 1..=50)?;
    let page = bounded("page", input.page.unwrap_or(0), 0..=i32::MAX)?;
    let q = PageQuery {
        host: input.host,
        method: input.method,
        path: input.path,
        status: input.status,
        query: input.text,
        body: input.body,
        origin: input.origin,
        ..PageQuery::default()
    };
    let (rows, total) = h.store(move |t| Ok(t.page(&q, page, limit)?)).await?;
    let mut out = format!("total={total} page={page}\n");
    for m in rows {
        h.inner.remember_flow(&m.id, &m.url);
        let _ = writeln!(
            out,
            "kage://flow/{} {} {} {} {} {}B origin={}",
            m.id, m.method, m.status, m.url, m.content_type, m.resp_len, m.origin
        );
    }
    Ok(Reply::new(out, "narrow the filters or lower limit"))
}
