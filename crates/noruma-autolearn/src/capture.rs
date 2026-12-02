//! Prompt-cache-preserving detached capture runner (OMP PR #17418).
//!
//! Advertises the exact same tool schemas as the primary turn while wrapping every tool except
//! `learn` and `manage_skill` in [`RefusedCaptureTool`] so Anthropic/OpenAI prompt-cache prefixes
//! hit without executing any non-capture tools or mutating the primary session.

use std::sync::Arc;

use futures::StreamExt as _;
use noruma_harness::query::{QueryDeps, QueryInput, query};
use noruma_llm::context::{BoxFuture, Ctx, Error};
use noruma_llm::provider::Provider;
use noruma_llm::types::{Message, user_text};
use noruma_permission::pipeline::{
    self as permission, Context as PermissionContext, Decision, mode,
};
use noruma_tool::registry::Registry;
use noruma_tool::schema::Schema;
use noruma_tool::tool::{CoreTool, Tool, ToolContext, ToolResult, errorf};
use serde_json::value::RawValue;

use crate::prompts::{AUTOLEARN_CAPTURE_REFUSED, AUTOLEARN_NUDGE_AUTOCONTINUE};

/// Tool names permitted to execute during a detached auto-learn capture turn.
pub fn is_capture_tool(name: &str) -> bool {
    matches!(name, "learn" | "manage_skill")
}

/// Wrapper preserving the wrapped tool's schema/metadata byte-for-byte while refusing execution
/// immediately with [`AUTOLEARN_CAPTURE_REFUSED`].
pub struct RefusedCaptureTool(Tool);

impl RefusedCaptureTool {
    pub fn wrap(inner: Tool) -> Tool {
        Arc::new(Self(inner))
    }
}

impl CoreTool for RefusedCaptureTool {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn description(&self) -> &str {
        self.0.description()
    }

    fn prompt(&self) -> &str {
        self.0.prompt()
    }

    fn input_schema(&self) -> Option<&Schema> {
        self.0.input_schema()
    }

    fn is_read_only(&self, input: &RawValue) -> bool {
        self.0.is_read_only(input)
    }

    fn is_concurrency_safe(&self, input: &RawValue) -> bool {
        self.0.is_concurrency_safe(input)
    }

    fn check_permissions(
        &self,
        _ctx: &Ctx,
        _input: &RawValue,
        _pc: &PermissionContext,
    ) -> Decision {
        // Never block a background capture waiting for interactive user approval just to return a refusal.
        permission::allowed()
    }

    fn call<'a>(
        &'a self,
        _ctx: &'a Ctx,
        _input: &'a RawValue,
        _tc: Option<&'a ToolContext>,
    ) -> BoxFuture<'a, Result<ToolResult, Error>> {
        Box::pin(async { Ok(errorf(AUTOLEARN_CAPTURE_REFUSED)) })
    }

    fn accepts_raw_input(&self) -> bool {
        self.0.accepts_raw_input()
    }
}

/// Builds a capture-safe tool registry preserving exact registration order and schemas of
/// `primary` so provider prompt caches remain warm, while refusing every tool outside
/// `learn` / `manage_skill`.
pub fn build_capture_registry(primary: &Registry) -> Arc<Registry> {
    let wrapped = primary.list().into_iter().map(|t| {
        if is_capture_tool(t.name()) {
            t
        } else {
            RefusedCaptureTool::wrap(t)
        }
    });
    Arc::new(Registry::new(wrapped))
}

/// Immutable snapshot of a completed primary turn handed to the detached background capture runner.
#[derive(Clone)]
pub struct CaptureSnapshot {
    pub provider: Option<Arc<dyn Provider>>,
    pub system: Vec<String>,
    pub dynamic_boundary: i64,
    pub system_reminder: String,
    pub messages: Vec<Message>,
    pub primary_registry: Arc<Registry>,
    pub deferred_tools: Vec<String>,
    pub max_tokens: i64,
    pub temperature: Option<f64>,
    pub working_dir: String,
    pub non_streaming: bool,
    pub deps: QueryDeps,
}

/// Runs a detached private capture turn against `snapshot` without touching the primary session's
/// transcript, hooks, tasks, or conversation history.
pub async fn run_capture_turn(
    ctx: &Ctx,
    snapshot: CaptureSnapshot,
    max_turns: i64,
) -> Result<(), String> {
    let capture_registry = build_capture_registry(&snapshot.primary_registry);
    let mut messages = snapshot.messages;
    messages.push(user_text(AUTOLEARN_NUDGE_AUTOCONTINUE));

    let input = QueryInput {
        provider: snapshot.provider,
        system: snapshot.system,
        dynamic_boundary: snapshot.dynamic_boundary,
        messages,
        system_reminder: snapshot.system_reminder,
        tools: Some(capture_registry),
        deferred_tools: snapshot.deferred_tools,
        max_tokens: snapshot.max_tokens,
        temperature: snapshot.temperature,
        max_turns: if max_turns <= 0 { 4 } else { max_turns },
        working_dir: snapshot.working_dir,
        permission_mode: mode::BYPASS.to_owned(),
        non_streaming: snapshot.non_streaming,
        // Isolated: no transcript recorder, no user hooks, no background tasks, no TTSR.
        hooks: None,
        ttsr: None,
        recorder: None,
        tasks: None,
        compactor: None,
        ..QueryInput::default()
    };

    let mut stream = query(ctx, input, snapshot.deps);
    while let Some(item) = stream.next().await {
        if let Err(e) = item {
            return Err(format!("autolearn capture stream error: {e}"));
        }
    }
    Ok(())
}
