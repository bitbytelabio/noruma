//! Tool execution contracts: [`CoreTool`], [`ToolContext`], [`ToolResult`], and [`build`].

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use noruma_llm::context::{BoxFuture, Ctx};
use noruma_llm::types::{ContentBlock, Message};
use noruma_permission::pipeline::{Context as PermissionContext, Decision};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::value::RawValue;

use crate::error::{Result, ToolError};
use crate::sandbox::SandboxConfig;
use crate::schema::Schema;
use crate::script::ScriptScope;
use crate::task::Manager;

fn de_null_default<'de, D, T>(d: D) -> std::result::Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// Incremental progress update emitted during a long tool run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProgressInfo {
    pub message: String,
}

/// Progress callback attached to [`ToolContext`].
pub type EmitFn = Arc<dyn Fn(ProgressInfo) + Send + Sync>;

/// Per-call execution state handed to a tool.
#[derive(Clone, Default)]
pub struct ToolContext {
    /// Relative tool paths resolve against this directory; `None` means process cwd.
    pub working_dir: Option<PathBuf>,
    pub agent_id: String,
    pub tool_use_id: String,
    /// Output cap in bytes; `None` uses the 30,000-byte default.
    pub max_output_chars: Option<usize>,
    /// When set, oversized output spills to a file here instead of truncating.
    pub output_dir: Option<PathBuf>,
    /// Progress callback, if any.
    pub emit: Option<EmitFn>,
    /// Session background-task manager; `None` disables background execution.
    pub tasks: Option<Arc<Manager>>,
    /// Extra `KEY=VALUE` entries for subprocesses.
    pub env: Vec<String>,
    /// Optional OS sandbox applied to `Bash`, `Monitor`, and PTY `shell_open`.
    pub sandbox: Option<SandboxConfig>,
    /// Host tool dispatcher for programmatic (nested) tool calls; `None` when the host provides none.
    pub dispatch: Option<DispatchFn>,
    /// What a script that the tool runs may call through `dispatch`.
    pub scripts: Option<Arc<ScriptScope>>,
}

impl fmt::Debug for ToolContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolContext")
            .field("working_dir", &self.working_dir)
            .field("agent_id", &self.agent_id)
            .field("tool_use_id", &self.tool_use_id)
            .field("max_output_chars", &self.max_output_chars)
            .field("output_dir", &self.output_dir)
            .field("emit", &self.emit.is_some())
            .field("tasks", &self.tasks.is_some())
            .field("env", &self.env)
            .field("sandbox", &self.sandbox)
            .field("dispatch", &self.dispatch.is_some())
            .field("scripts", &self.scripts.is_some())
            .finish()
    }
}

/// Emits a progress update if `tc` carries an `emit` callback.
pub fn progress(tc: Option<&ToolContext>, msg: &str) {
    if let Some(emit) = tc.and_then(|tc| tc.emit.as_ref()) {
        emit(ProgressInfo {
            message: msg.to_owned(),
        });
    }
}

/// Outcome of a tool invocation.
///
/// Serializes as `snake_case` and accepts legacy Go `PascalCase` aliases on deserialize.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolResult {
    #[serde(
        alias = "Content",
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "de_null_default"
    )]
    pub content: Vec<ContentBlock>,
    #[serde(alias = "IsError", deserialize_with = "de_null_default")]
    pub is_error: bool,
    #[serde(
        alias = "Extra",
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "de_null_default"
    )]
    pub extra: Vec<Message>,
}

impl ToolResult {
    /// Builds a successful text [`ToolResult`].
    #[must_use]
    pub fn text(s: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::text(s)],
            ..Self::default()
        }
    }

    /// Builds an error text [`ToolResult`].
    #[must_use]
    pub fn error(s: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::text(s)],
            is_error: true,
            ..Self::default()
        }
    }

    /// Decodes a JSON [`ToolResult`].
    pub fn decode(data: &[u8]) -> Result<Self> {
        serde_json::from_slice(data).map_err(ToolError::Json)
    }

    /// Concatenation of all `text` blocks in `content`.
    #[must_use]
    pub fn flatten(&self) -> String {
        let cap: usize = self
            .content
            .iter()
            .filter_map(ContentBlock::as_text)
            .map(str::len)
            .sum();
        let mut s = String::with_capacity(cap);
        for t in self.content.iter().filter_map(ContentBlock::as_text) {
            s.push_str(t);
        }
        s
    }
}

/// Builds a successful text [`ToolResult`].
#[must_use]
pub fn text(s: impl Into<String>) -> ToolResult {
    ToolResult::text(s)
}

/// Builds an error text [`ToolResult`].
#[must_use]
pub fn error_result(s: impl Into<String>) -> ToolResult {
    ToolResult::error(s)
}

/// Capability the agent can invoke.
pub trait CoreTool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn prompt(&self) -> &str;
    fn input_schema(&self) -> Option<&Schema>;
    fn is_read_only(&self, input: &RawValue) -> bool;
    fn is_concurrency_safe(&self, input: &RawValue) -> bool;
    fn check_permissions(&self, ctx: &Ctx, input: &RawValue, pc: &PermissionContext) -> Decision;
    fn call<'a>(
        &'a self,
        ctx: &'a Ctx,
        input: &'a RawValue,
        tc: Option<&'a ToolContext>,
    ) -> BoxFuture<'a, Result<ToolResult>>;
    fn accepts_raw_input(&self) -> bool {
        false
    }
    /// What the model's tool list says about the tool, where that is less than its description,
    /// prompt and schema. Its help and a search show all of those.
    fn brief(&self) -> Option<&Brief> {
        None
    }
}

/// The short definition of a tool.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Brief {
    pub description: String,
    /// The parameters of [`CoreTool::input_schema`] with shorter texts, or none.
    pub schema: Schema,
}

/// The line of a description below which stand details that only a help on one word looks through:
/// too many to show them all.
const DETAILS: &str = "\n<details>\n";

/// `description` without the details at its end, and those.
pub(crate) fn split_details(description: &str) -> (&str, &str) {
    description.split_once(DETAILS).unwrap_or((description, ""))
}

/// Shared tool handle.
pub type Tool = Arc<dyn CoreTool>;

/// Read-only / concurrency-safe predicate.
pub type BoolFn = Arc<dyn Fn(&RawValue) -> bool + Send + Sync>;

/// Tool-level permission self-check callback.
pub type PermissionsFn = Arc<dyn Fn(&Ctx, &RawValue, &PermissionContext) -> Decision + Send + Sync>;

/// Tool execution function.
pub type RunFn = Arc<
    dyn for<'a> Fn(
            &'a Ctx,
            &'a RawValue,
            Option<&'a ToolContext>,
        ) -> BoxFuture<'a, Result<ToolResult>>
        + Send
        + Sync,
>;

/// Runs a nested tool call through the host's full pipeline (lookup, schema validation,
/// permissions, hooks, output cap). Arguments: context, tool name, JSON input.
pub type DispatchFn =
    Arc<dyn Fn(Ctx, String, Box<RawValue>) -> BoxFuture<'static, ToolResult> + Send + Sync>;

/// Wraps a closure as a [`RunFn`].
pub fn run_fn<F>(f: F) -> RunFn
where
    F: for<'a> Fn(
            &'a Ctx,
            &'a RawValue,
            Option<&'a ToolContext>,
        ) -> BoxFuture<'a, Result<ToolResult>>
        + Send
        + Sync
        + 'static,
{
    Arc::new(f)
}

/// Tool declaration built with fail-closed defaults via [`build`].
#[derive(Clone)]
pub struct Spec {
    pub name: String,
    pub description: String,
    pub prompt: String,
    pub schema: Option<Schema>,
    pub read_only: Option<BoolFn>,
    pub concurrent: Option<BoolFn>,
    pub permissions: Option<PermissionsFn>,
    pub run: RunFn,
    pub raw_input: bool,
}

/// Turns a [`Spec`] into a [`Tool`].
#[must_use]
pub fn build(spec: Spec) -> Tool {
    Arc::new(BuiltTool { spec })
}

struct BuiltTool {
    spec: Spec,
}

impl CoreTool for BuiltTool {
    fn name(&self) -> &str {
        &self.spec.name
    }
    fn description(&self) -> &str {
        &self.spec.description
    }
    fn prompt(&self) -> &str {
        &self.spec.prompt
    }
    fn input_schema(&self) -> Option<&Schema> {
        self.spec.schema.as_ref()
    }
    fn is_read_only(&self, input: &RawValue) -> bool {
        self.spec.read_only.as_ref().is_some_and(|f| f(input))
    }
    fn is_concurrency_safe(&self, input: &RawValue) -> bool {
        self.spec.concurrent.as_ref().is_some_and(|f| f(input))
    }
    fn check_permissions(&self, ctx: &Ctx, input: &RawValue, pc: &PermissionContext) -> Decision {
        match &self.spec.permissions {
            Some(f) => f(ctx, input, pc),
            None => Decision::ask(format!("approve {}?", self.spec.name)),
        }
    }
    fn call<'a>(
        &'a self,
        ctx: &'a Ctx,
        input: &'a RawValue,
        tc: Option<&'a ToolContext>,
    ) -> BoxFuture<'a, Result<ToolResult>> {
        (self.spec.run)(ctx, input, tc)
    }
    fn accepts_raw_input(&self) -> bool {
        self.spec.raw_input
    }
}

/// Predicate that is always true.
#[must_use]
pub fn always() -> Option<BoolFn> {
    Some(Arc::new(|_: &RawValue| true))
}

/// Predicate that always returns `v`.
#[must_use]
pub fn constant(v: bool) -> Option<BoolFn> {
    Some(Arc::new(move |_: &RawValue| v))
}

/// Permission check that always allows the call.
#[must_use]
pub fn allow_read_only() -> Option<PermissionsFn> {
    Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
        Decision::allow()
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use noruma_permission::Behavior;
    use serde_json::json;

    use super::*;

    fn raw(s: &str) -> Box<RawValue> {
        RawValue::from_string(s.to_owned()).unwrap()
    }

    fn spec(name: &str) -> Spec {
        Spec {
            name: name.into(),
            description: String::new(),
            prompt: String::new(),
            schema: None,
            read_only: None,
            concurrent: None,
            permissions: None,
            run: run_fn(|_, _, _| Box::pin(async { Ok(ToolResult::text("x")) })),
            raw_input: false,
        }
    }

    #[test]
    fn decode_accepts_pascal_and_snake() {
        let r = ToolResult::decode(br#"{"Content":[{"type":"text","text":"a"}],"IsError":true}"#)
            .unwrap();
        assert_eq!(r.content.len(), 1);
        assert_eq!(r.content[0].as_text(), Some("a"));
        assert!(r.is_error);
        let r = ToolResult::decode(br#"{"content":[{"type":"text","text":"b"}],"is_error":true}"#)
            .unwrap();
        assert_eq!(r.flatten(), "b");
        assert!(r.is_error);
        assert_eq!(
            ToolResult::decode(br#"{"content":null}"#).unwrap(),
            ToolResult::default()
        );
        assert_eq!(ToolResult::decode(b"{}").unwrap(), ToolResult::default());
        for bad in [&b"{"[..], b"\"x\"", b"{\"IsError\":1}"] {
            assert!(matches!(ToolResult::decode(bad), Err(ToolError::Json(_))));
        }
    }

    #[test]
    fn flatten_skips_non_text() {
        let r = ToolResult {
            content: vec![
                ContentBlock::text("a"),
                ContentBlock::image(json!({"type": "url", "url": "https://example.com/a.png"})),
                ContentBlock::text("b"),
            ],
            ..ToolResult::default()
        };
        assert_eq!(r.flatten(), "ab");
    }

    #[test]
    fn serialize_snake_case_omits_empty_vecs() {
        assert_eq!(
            serde_json::to_string(&ToolResult::default()).unwrap(),
            r#"{"is_error":false}"#
        );
        let v = serde_json::to_value(ToolResult::error("x")).unwrap();
        assert_eq!(v["is_error"], true);
        assert!(v["content"].is_array());
        assert!(v.get("extra").is_none());
    }

    #[test]
    fn build_defaults_fail_closed() {
        let t = build(spec("NAME"));
        let input = raw("{}");
        assert!(!t.is_read_only(&input));
        assert!(!t.is_concurrency_safe(&input));
        assert!(!t.accepts_raw_input());
        let d = t.check_permissions(&Ctx::background(), &input, &PermissionContext::default());
        assert_eq!(d.behavior, Behavior::Ask);
        assert_eq!(d.message, "approve NAME?");
    }

    #[test]
    fn predicate_helpers() {
        let input = raw("{}");
        assert!(!constant(false).unwrap()(&input));
        assert!(constant(true).unwrap()(&input));
        assert!(always().unwrap()(&input));
        let d =
            allow_read_only().unwrap()(&Ctx::background(), &input, &PermissionContext::default());
        assert_eq!(d.behavior, Behavior::Allow);
    }

    #[test]
    fn progress_only_with_emit() {
        progress(None, "x");
        progress(Some(&ToolContext::default()), "x");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let tc = ToolContext {
            emit: Some(Arc::new(move |p| sink.lock().unwrap().push(p))),
            ..ToolContext::default()
        };
        progress(Some(&tc), "m");
        assert_eq!(
            *seen.lock().unwrap(),
            vec![ProgressInfo {
                message: "m".into()
            }]
        );
    }
}
