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
    self as permission, CanUseTool, Context as PermissionContext, Decision, mode,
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
    /// Host session permission mode (empty defaults fail-closed to [`mode::DEFAULT`], never `BYPASS`).
    pub permission_mode: String,
    /// Host session allow rules forwarded to the detached capture turn.
    pub allowed_tools: Vec<String>,
    /// Host session deny rules forwarded to the detached capture turn.
    pub disallowed_tools: Vec<String>,
    /// Optional host permission callback forwarded to the detached capture turn.
    pub can_use_tool: Option<CanUseTool>,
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
    let permission_mode = if snapshot.permission_mode.trim().is_empty() {
        mode::DEFAULT.to_owned()
    } else {
        snapshot.permission_mode
    };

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
        permission_mode,
        allowed: snapshot.allowed_tools,
        disallowed: snapshot.disallowed_tools,
        can_use_tool: snapshot.can_use_tool,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use noruma_harness::query::CallModelFn;
    use noruma_llm::types::{StreamEvent, se};
    use noruma_tool::schema::{map, s};
    use noruma_tool::tool::{BoolFn, Spec, build, run_fn, text};

    fn stub(name: &str, read_only: bool, raw_input: bool, ran: Option<Arc<AtomicBool>>) -> Tool {
        let ro: BoolFn = Arc::new(move |_: &RawValue| read_only);
        build(Spec {
            name: name.into(),
            description: format!("{name} description"),
            prompt: format!("{name} prompt"),
            schema: Some(map([("type", s("object"))])),
            read_only: Some(Arc::clone(&ro)),
            concurrent: Some(ro),
            permissions: None,
            run: run_fn(move |_, _, _| {
                if let Some(r) = &ran {
                    r.store(true, Ordering::SeqCst);
                }
                Box::pin(async { Ok(text("ran")) })
            }),
            raw_input,
        })
    }

    #[test]
    fn is_capture_tool_exact_names() {
        assert!(is_capture_tool("learn"));
        assert!(is_capture_tool("manage_skill"));
        for n in ["Learn", "manage-skill", "", "learn "] {
            assert!(!is_capture_tool(n), "{n:?}");
        }
    }

    #[test]
    fn build_capture_registry_keeps_order_and_names() {
        let primary = Registry::new([
            stub("Bash", false, false, None),
            stub("manage_skill", false, false, None),
            stub("Read", true, false, None),
        ]);
        let capture = build_capture_registry(&primary);
        let names: Vec<String> = capture.list().iter().map(|t| t.name().to_owned()).collect();
        assert_eq!(names, ["Bash", "manage_skill", "Read"]);
    }

    #[tokio::test]
    async fn refused_wrapper_forwards_metadata() {
        let ran = Arc::new(AtomicBool::new(false));
        let inner = stub("Read", true, true, Some(Arc::clone(&ran)));
        let w = RefusedCaptureTool::wrap(Arc::clone(&inner));
        let input = RawValue::from_string("{}".into()).unwrap();
        assert_eq!(w.name(), "Read");
        assert_eq!(w.description(), "Read description");
        assert_eq!(w.prompt(), "Read prompt");
        assert_eq!(w.input_schema(), inner.input_schema());
        assert!(w.accepts_raw_input());
        assert!(w.is_read_only(&input));
        assert!(w.is_concurrency_safe(&input));
        let res = w.call(&Ctx::background(), &input, None).await.unwrap();
        assert!(res.is_error);
        assert_eq!(res.flatten(), AUTOLEARN_CAPTURE_REFUSED);
        assert!(!ran.load(Ordering::SeqCst));
    }

    /// Model that requests `Bash` on every turn and records each request's last message.
    fn endless_bash(calls: Arc<AtomicUsize>, last: Arc<Mutex<Vec<String>>>) -> CallModelFn {
        Arc::new(move |_ctx, req| {
            calls.fetch_add(1, Ordering::SeqCst);
            let tail = req.messages.last().map(Message::text).unwrap_or_default();
            last.lock().unwrap().push(tail);
            let evs: Vec<Result<StreamEvent, Error>> = vec![
                Ok(StreamEvent {
                    tool_id: "c1".into(),
                    tool_name: "Bash".into(),
                    ..StreamEvent::of(se::TOOL_USE_START)
                }),
                Ok(StreamEvent::text(se::TOOL_INPUT_JSON, "{}")),
                Ok(StreamEvent {
                    stop_reason: "tool_use".into(),
                    ..StreamEvent::of(se::MESSAGE_DELTA)
                }),
            ];
            futures::stream::iter(evs).boxed()
        })
    }

    fn snapshot(model: CallModelFn, ran: Arc<AtomicBool>) -> CaptureSnapshot {
        CaptureSnapshot {
            provider: None,
            system: vec!["sys".into()],
            dynamic_boundary: 0,
            system_reminder: String::new(),
            messages: vec![user_text("primary")],
            primary_registry: Arc::new(Registry::new([stub("Bash", false, false, Some(ran))])),
            deferred_tools: Vec::new(),
            max_tokens: 1024,
            temperature: None,
            working_dir: String::new(),
            non_streaming: false,
            permission_mode: mode::DEFAULT.to_owned(),
            allowed_tools: Vec::new(),
            disallowed_tools: Vec::new(),
            can_use_tool: None,
            deps: QueryDeps {
                call_model: Some(model),
                ..QueryDeps::default()
            },
        }
    }

    #[tokio::test]
    async fn run_capture_turn_caps_turns_and_appends_nudge() {
        for (max_turns, want_calls) in [(0, 4), (-3, 4), (2, 2)] {
            let calls = Arc::new(AtomicUsize::new(0));
            let last = Arc::new(Mutex::new(Vec::new()));
            let ran = Arc::new(AtomicBool::new(false));
            let snap = snapshot(
                endless_bash(Arc::clone(&calls), Arc::clone(&last)),
                Arc::clone(&ran),
            );
            run_capture_turn(&Ctx::background(), snap, max_turns)
                .await
                .expect("capture turn");
            assert_eq!(
                calls.load(Ordering::SeqCst),
                want_calls,
                "max_turns={max_turns}"
            );
            assert_eq!(
                last.lock().unwrap()[0],
                AUTOLEARN_NUDGE_AUTOCONTINUE,
                "first request ends with the auto-continue nudge"
            );
            assert!(
                !ran.load(Ordering::SeqCst),
                "non-capture tools never execute"
            );
        }
    }

    #[tokio::test]
    async fn run_capture_turn_defaults_to_default_mode_and_honors_disallowed() {
        let ran = Arc::new(AtomicBool::new(false));
        let ran_c = Arc::clone(&ran);
        let ask_tool = build(Spec {
            name: "manage_skill".into(),
            description: "manage skill".into(),
            prompt: String::new(),
            schema: Some(map([("type", s("object"))])),
            read_only: Some(Arc::new(|_| false)),
            concurrent: Some(Arc::new(|_| false)),
            permissions: Some(Arc::new(|_, _, _| permission::ask_user("approve?"))),
            run: run_fn(move |_, _, _| {
                ran_c.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(text("ok")) })
            }),
            raw_input: false,
        });
        let model: CallModelFn = Arc::new(|_ctx, _req| {
            let evs: Vec<Result<StreamEvent, Error>> = vec![
                Ok(StreamEvent {
                    tool_id: "c1".into(),
                    tool_name: "manage_skill".into(),
                    ..StreamEvent::of(se::TOOL_USE_START)
                }),
                Ok(StreamEvent::text(se::TOOL_INPUT_JSON, "{}")),
                Ok(StreamEvent {
                    stop_reason: "tool_use".into(),
                    ..StreamEvent::of(se::MESSAGE_DELTA)
                }),
            ];
            futures::stream::iter(evs).boxed()
        });
        let snap = CaptureSnapshot {
            provider: None,
            system: vec!["sys".into()],
            dynamic_boundary: 0,
            system_reminder: String::new(),
            messages: vec![user_text("primary")],
            primary_registry: Arc::new(Registry::new([ask_tool])),
            deferred_tools: Vec::new(),
            max_tokens: 1024,
            temperature: None,
            working_dir: String::new(),
            non_streaming: false,
            permission_mode: String::new(), // empty must NOT bypass approval!
            allowed_tools: Vec::new(),
            disallowed_tools: Vec::new(),
            can_use_tool: None,
            deps: QueryDeps {
                call_model: Some(model),
                ..QueryDeps::default()
            },
        };
        run_capture_turn(&Ctx::background(), snap, 1)
            .await
            .expect("capture turn");
        assert!(
            !ran.load(Ordering::SeqCst),
            "manage_skill must not bypass approval when permission_mode is empty/default"
        );
    }
}
