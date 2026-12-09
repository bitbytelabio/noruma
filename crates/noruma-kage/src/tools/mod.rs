//! The agent tools and the wrapper they share: input parsing, the kage network runtime, the
//! output cap.

pub(crate) mod api_recover;
pub(crate) mod flow;
pub(crate) mod hook_reload;
pub(crate) mod inspect;
pub(crate) mod intruder;
pub(crate) mod oast;
pub(crate) mod query;
pub(crate) mod repeater;

use std::future::Future;
use std::sync::Arc;

use noruma_tool::schema::{Schema, any_strings, map, prop, s};
use noruma_tool::tool::{BoolFn, PermissionsFn, Spec, Tool, ToolResult, build, run_fn};
use serde::de::DeserializeOwned;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::error::{KageError, Result};
use crate::guard::cap;
use crate::runtime::KageHandle;

/// A tool's text and the next step its truncation note suggests.
pub(crate) struct Reply {
    pub(crate) text: String,
    pub(crate) hint: String,
}

impl Reply {
    pub(crate) fn new(text: String, hint: impl Into<String>) -> Self {
        Self {
            text,
            hint: hint.into(),
        }
    }
}

/// Static parts of a tool.
pub(crate) struct Def {
    pub(crate) name: &'static str,
    pub(crate) description: &'static str,
    pub(crate) schema: Schema,
    pub(crate) read_only: Option<BoolFn>,
    pub(crate) concurrent: Option<BoolFn>,
    pub(crate) permissions: Option<PermissionsFn>,
}

/// Builds a tool whose body `f` runs on the kage network runtime; its reply is capped at
/// 4 KiB and its error becomes an error result.
pub(crate) fn kage_tool<I, F, Fut>(def: Def, handle: &KageHandle, f: F) -> Tool
where
    I: DeserializeOwned + Send + 'static,
    F: Fn(KageHandle, I) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Reply>> + Send + 'static,
{
    let handle = handle.clone();
    let f = Arc::new(f);
    build(Spec {
        name: def.name.into(),
        description: def.description.into(),
        prompt: String::new(),
        schema: Some(def.schema),
        read_only: def.read_only,
        concurrent: def.concurrent,
        permissions: def.permissions,
        run: run_fn(move |ctx, input, _| {
            let handle = handle.clone();
            let f = Arc::clone(&f);
            Box::pin(async move {
                let input: I = serde_json::from_str(input.get())?;
                let fut = f(handle.clone(), input);
                Ok(match handle.run_net(ctx, fut).await {
                    Ok(r) => ToolResult::text(cap(r.text, &r.hint)),
                    Err(e) => ToolResult::error(format!("Error: {e}")),
                })
            })
        }),
        raw_input: false,
    })
}

/// Parses tool input for a permission or read-only check; `None` when it does not parse
/// (the call then fails in `run`).
pub(crate) fn parse<I: DeserializeOwned>(input: &RawValue) -> Option<I> {
    serde_json::from_str(input.get()).ok()
}

pub(crate) fn object<const N: usize>(props: [(&str, Value); N], required: &[&str]) -> Schema {
    map([
        ("type", s("object")),
        ("properties", Value::Object(map(props))),
        ("required", any_strings(required)),
    ])
}

pub(crate) fn string(desc: &str) -> Value {
    prop("string", desc)
}

pub(crate) fn integer(desc: &str) -> Value {
    prop("integer", desc)
}

pub(crate) fn boolean(desc: &str) -> Value {
    prop("boolean", desc)
}

pub(crate) fn one_of(values: &[&str], desc: &str) -> Value {
    Value::Object(map([
        ("type", s("string")),
        ("enum", any_strings(values)),
        ("description", s(desc)),
    ]))
}

pub(crate) fn strings(desc: &str) -> Value {
    Value::Object(map([
        ("type", s("array")),
        ("items", Value::Object(map([("type", s("string"))]))),
        ("description", s(desc)),
    ]))
}

/// `value` when it lies in `range`, else an input error naming `field`.
pub(crate) fn bounded<T>(field: &str, value: T, range: std::ops::RangeInclusive<T>) -> Result<T>
where
    T: PartialOrd + std::fmt::Display,
{
    if range.contains(&value) {
        Ok(value)
    } else {
        Err(KageError::Input(format!(
            "{field} must be between {} and {}, got {value}",
            range.start(),
            range.end()
        )))
    }
}

/// Splits `"Name: value"`.
pub(crate) fn header_pair(line: &str) -> Result<(String, String)> {
    let (name, value) = line
        .split_once(':')
        .filter(|(n, _)| !n.trim().is_empty())
        .ok_or_else(|| KageError::Input(format!("header {line:?} is not \"Name: value\"")))?;
    Ok((name.trim().to_owned(), value.trim().to_owned()))
}

/// All tools bound to `handle`, in [`crate::TOOL_NAMES`] order.
pub(crate) fn all(handle: &KageHandle) -> Vec<Tool> {
    vec![
        query::tool(handle),
        inspect::tool(handle),
        repeater::tool(handle),
        hook_reload::tool(handle),
        intruder::tool(handle),
        oast::tool(handle),
        api_recover::tool(handle),
    ]
}
