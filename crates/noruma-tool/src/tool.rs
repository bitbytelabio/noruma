//! Tool execution contracts: [`CoreTool`], [`ToolContext`], [`ToolResult`], and [`build`].

use std::fmt;
use std::sync::Arc;

use noruma_llm::context::{BoxFuture, Ctx, Error};
use noruma_llm::types::{BLOCK_TEXT, ContentBlock, Message, text_block};
use noruma_permission::pipeline::{self as permission, Context as PermissionContext, Decision};
use serde::Deserialize;
use serde::ser::{Serialize, SerializeStruct as _, Serializer};
use serde_json::value::RawValue;

use super::schema::Schema;
use super::task::Manager;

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
    /// Relative tool paths resolve against this directory; empty means process cwd.
    pub working_dir: String,
    pub agent_id: String,
    pub tool_use_id: String,
    /// Output cap in bytes; 0 or less uses the 30,000-byte default.
    pub max_output_chars: i64,
    /// When set, oversized output spills to a file here instead of truncating.
    pub output_dir: String,
    /// Progress callback, if any.
    pub emit: Option<EmitFn>,
    /// Session background-task manager; `None` disables background execution.
    pub tasks: Option<Arc<Manager>>,
    /// Extra `KEY=VALUE` entries for subprocesses.
    pub env: Vec<String>,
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
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolResult {
    pub content: Vec<ContentBlock>,
    pub is_error: bool,
    pub extra: Vec<Message>,
}

impl Serialize for ToolResult {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut st = s.serialize_struct("Result", 3)?;
        st.serialize_field(
            "Content",
            &(!self.content.is_empty()).then_some(&self.content),
        )?;
        st.serialize_field("IsError", &self.is_error)?;
        st.serialize_field("Extra", &(!self.extra.is_empty()).then_some(&self.extra))?;
        st.end()
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct ResultIn {
    #[serde(alias = "Content")]
    content: Option<Vec<ContentBlock>>,
    #[serde(alias = "IsError")]
    is_error: bool,
    #[serde(alias = "Extra")]
    extra: Option<Vec<Message>>,
}

impl ToolResult {
    /// Decodes a JSON [`ToolResult`].
    pub fn decode(data: &[u8]) -> Result<ToolResult, String> {
        let r: ResultIn = serde_json::from_slice(data).map_err(|e| e.to_string())?;
        Ok(ToolResult {
            content: r.content.unwrap_or_default(),
            is_error: r.is_error,
            extra: r.extra.unwrap_or_default(),
        })
    }

    /// Concatenation of all `text` blocks in `content`.
    pub fn flatten(&self) -> String {
        let mut s = String::new();
        for b in &self.content {
            if b.r#type == BLOCK_TEXT {
                s.push_str(&b.text);
            }
        }
        s
    }
}

/// Builds a successful text [`ToolResult`].
pub fn text(s: impl Into<String>) -> ToolResult {
    ToolResult {
        content: vec![text_block(s)],
        ..ToolResult::default()
    }
}

/// Builds an error text [`ToolResult`].
pub fn errorf(s: impl Into<String>) -> ToolResult {
    ToolResult {
        content: vec![text_block(s)],
        is_error: true,
        ..ToolResult::default()
    }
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
    ) -> BoxFuture<'a, Result<ToolResult, Error>>;
    fn accepts_raw_input(&self) -> bool {
        false
    }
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
        ) -> BoxFuture<'a, Result<ToolResult, Error>>
        + Send
        + Sync,
>;

/// Wraps a closure as a [`RunFn`].
pub fn run_fn<F>(f: F) -> RunFn
where
    F: for<'a> Fn(
            &'a Ctx,
            &'a RawValue,
            Option<&'a ToolContext>,
        ) -> BoxFuture<'a, Result<ToolResult, Error>>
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
            None => permission::ask_user(&format!("approve {}?", self.spec.name)),
        }
    }
    fn call<'a>(
        &'a self,
        ctx: &'a Ctx,
        input: &'a RawValue,
        tc: Option<&'a ToolContext>,
    ) -> BoxFuture<'a, Result<ToolResult, Error>> {
        (self.spec.run)(ctx, input, tc)
    }
    fn accepts_raw_input(&self) -> bool {
        self.spec.raw_input
    }
}

/// Predicate that is always true.
pub fn always() -> Option<BoolFn> {
    Some(Arc::new(|_: &RawValue| true))
}

/// Predicate that always returns `v`.
pub fn constant(v: bool) -> Option<BoolFn> {
    Some(Arc::new(move |_: &RawValue| v))
}

/// Permission check that always allows the call.
pub fn allow_read_only() -> Option<PermissionsFn> {
    Some(Arc::new(|_: &Ctx, _: &RawValue, _: &PermissionContext| {
        permission::allowed()
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use noruma_llm::types::BLOCK_IMAGE;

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
            run: run_fn(|_, _, _| Box::pin(async { Ok(text("x")) })),
            raw_input: false,
        }
    }

    #[test]
    fn decode_accepts_pascal_and_camel() {
        let r = ToolResult::decode(br#"{"Content":[{"type":"text","text":"a"}],"IsError":true}"#)
            .unwrap();
        assert_eq!(r.content.len(), 1);
        assert_eq!(r.content[0].text, "a");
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
            assert!(!ToolResult::decode(bad).unwrap_err().is_empty());
        }
    }

    #[test]
    fn flatten_skips_non_text() {
        let r = ToolResult {
            content: vec![
                text_block("a"),
                ContentBlock {
                    r#type: BLOCK_IMAGE.into(),
                    text: "ignored".into(),
                    ..ContentBlock::default()
                },
                text_block("b"),
            ],
            ..ToolResult::default()
        };
        assert_eq!(r.flatten(), "ab");
    }

    #[test]
    fn serialize_omits_empty_vecs() {
        assert_eq!(
            serde_json::to_string(&ToolResult::default()).unwrap(),
            r#"{"Content":null,"IsError":false,"Extra":null}"#
        );
        let v = serde_json::to_value(errorf("x")).unwrap();
        assert_eq!(v["IsError"], true);
        assert!(v["Content"].is_array());
        assert!(v["Extra"].is_null());
    }

    #[test]
    fn build_defaults_fail_closed() {
        let t = build(spec("NAME"));
        let input = raw("{}");
        assert!(!t.is_read_only(&input));
        assert!(!t.is_concurrency_safe(&input));
        assert!(!t.accepts_raw_input());
        let d = t.check_permissions(&Ctx::background(), &input, &PermissionContext::default());
        assert_eq!(d.behavior, permission::ASK);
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
        assert_eq!(d.behavior, permission::allowed().behavior);
        assert_eq!(d.behavior, permission::ALLOW);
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
