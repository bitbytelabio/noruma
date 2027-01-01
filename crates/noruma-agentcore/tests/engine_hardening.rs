//! End-to-end integration tests for:
//! - Goal Mode (Direct Goal, Plan → Goal handoff, verifier retry, blocked, nudge budget + settlement)
//! - `Options.enable_interactive_shell` (PTY `shell_*` tools)
//! - `Options.mcp` (InProcess, Stdio lazy/eager connect, fail_fast/warn, borrowed Client lifecycle, subagent inheritance)
//! - Parameterized permission rules enforced through `Session`
//! - `session_id` propagation to `CompletionRequest`

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use noruma_agentcore::{
    AgentDefinition, AutoLearnOptions, CacheRetention, GoalOptions, GoalSpec, GoalStatus,
    McpOptions, McpServer, Options, PlanOptions, Session, SubagentOptions, VerificationOutcome,
    goal_verifier,
};
use noruma_autolearn::{AutoLearnSettings, LiveAutoLearnSettings};
use noruma_harness::{Event, GoalEventKind, Settlement, TerminalReason};
use noruma_hook::{CommandHookConfig, HookEventKind, Registry as HookRegistry};
use noruma_llm::context::{BoxFuture, BoxStream, Ctx};
use noruma_llm::provider::{Completion, Provider};
use noruma_llm::types::{CompletionRequest, ContentBlock, Message, Role, StreamEvent, Usage};
use noruma_mcp::{Client, InProcessTool, StdioConfig, mcp::handler};
use noruma_permission::PermissionMode;
use noruma_tool::schema::{map, prop, s};
use noruma_transcript::Store as TranscriptStore;
use serde_json::json;
use serde_json::value::RawValue;

struct ScriptedProvider {
    turns: Mutex<VecDeque<Vec<ContentBlock>>>,
    seen: Arc<Mutex<Vec<CompletionRequest>>>,
}

impl ScriptedProvider {
    fn new(turns: Vec<Vec<ContentBlock>>) -> (Arc<Self>, Arc<Mutex<Vec<CompletionRequest>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let p = Arc::new(Self {
            turns: Mutex::new(turns.into()),
            seen: Arc::clone(&seen),
        });
        (p, seen)
    }
}

impl Provider for ScriptedProvider {
    fn stream(&self, _ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
        self.seen.lock().unwrap().push(req);
        let blocks = self
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| vec![ContentBlock::text("done")]);
        let mut events: Vec<noruma_llm::Result<StreamEvent>> = Vec::new();
        let mut tool_idx = 0usize;
        for b in blocks {
            match b {
                ContentBlock::Text { text } => events.push(Ok(StreamEvent::TextDelta(text))),
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    let idx = tool_idx;
                    tool_idx += 1;
                    events.push(Ok(StreamEvent::ToolUseStart {
                        index: idx,
                        id,
                        name,
                    }));
                    let raw = input.map_or_else(|| "{}".to_owned(), |r| r.get().to_owned());
                    events.push(Ok(StreamEvent::ToolInputJson {
                        index: idx,
                        partial_json: raw,
                    }));
                }
                _ => {}
            }
        }
        events.push(Ok(StreamEvent::MessageDelta {
            stop_reason: Some("end_turn".into()),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
                ..Usage::default()
            },
        }));
        events.push(Ok(StreamEvent::MessageStop));
        futures::stream::iter(events).boxed()
    }

    fn complete<'a>(
        &'a self,
        _ctx: &'a Ctx,
        req: CompletionRequest,
    ) -> BoxFuture<'a, noruma_llm::Result<Completion>> {
        self.seen.lock().unwrap().push(req);
        let blocks = self
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| vec![ContentBlock::text("done")]);
        Box::pin(async move {
            Ok(Completion {
                message: Message::new(Role::Assistant, blocks),
                stop_reason: "end_turn".into(),
                usage: Usage::default(),
            })
        })
    }
}

fn tool_call(id: &str, name: &str, args: &serde_json::Value) -> ContentBlock {
    ContentBlock::tool_use(
        id,
        name,
        Some(RawValue::from_string(args.to_string()).unwrap()),
    )
}

#[tokio::test]
async fn direct_goal_mode_nudges_verifies_and_propagates_session_id() {
    let verifier_calls = Arc::new(AtomicUsize::new(0));
    let vc = Arc::clone(&verifier_calls);
    let verifier = goal_verifier(move |_ctx, snap| {
        let n = vc.fetch_add(1, Ordering::SeqCst);
        let ev = snap.candidate_evidence.clone();
        Box::pin(async move {
            if n == 0 {
                VerificationOutcome::Failed {
                    feedback: "missing cargo test output".into(),
                }
            } else {
                VerificationOutcome::Passed {
                    notes: format!("verified: {ev}"),
                }
            }
        })
    });

    let (provider, seen) = ScriptedProvider::new(vec![
        // Turn 1: premature stop without calling CompleteGoal -> nudged.
        vec![ContentBlock::text("Should I continue?")],
        // Turn 2: calls CompleteGoal -> verifier fails once.
        vec![tool_call(
            "c1",
            "CompleteGoal",
            &json!({"status": "completed", "summary": "done", "evidence": "none"}),
        )],
        // Turn 3: calls CompleteGoal again -> verifier passes.
        vec![tool_call(
            "c2",
            "CompleteGoal",
            &json!({"status": "completed", "summary": "all green", "evidence": "cargo test ok"}),
        )],
        // Turn 4: final wrap-up text -> allowed to stop.
        vec![ContentBlock::text("Finished and verified.")],
    ]);

    let mut session = Session::new(Options {
        provider: Some(provider),
        system_prompt: vec!["static prompt".into()],
        dynamic_boundary: Some(1),
        session_id: Some("sess-goal-1".into()),
        goal: Some(GoalOptions {
            objective: Some("Make all tests green".into()),
            criteria: vec!["cargo test passes".into()],
            verifier: Some(verifier),
            ..Default::default()
        }),
        ..Default::default()
    });

    let mut nudges = 0usize;
    let mut terminal = None;
    {
        let mut events = session.prompt(&Ctx::background(), "go").await;
        while let Some(ev) = events.next().await {
            match ev {
                Event::Goal(g) if g.kind == GoalEventKind::Nudge => nudges += 1,
                Event::Result(t) => terminal = Some(t),
                _ => {}
            }
        }
    }
    let t = terminal.expect("terminal result");
    assert_eq!(t.reason, TerminalReason::Completed);
    assert_eq!(t.text, "Finished and verified.");
    assert_eq!(nudges, 1);
    assert_eq!(verifier_calls.load(Ordering::SeqCst), 2);
    assert!(matches!(
        session.goal().unwrap().status(),
        GoalStatus::Completed { .. }
    ));

    let reqs = seen.lock().unwrap();
    assert_eq!(reqs.len(), 4);
    assert_eq!(reqs[0].session_id.as_deref(), Some("sess-goal-1"));
    assert_eq!(reqs[0].dynamic_boundary, Some(1));
    assert!(
        reqs[0].system.len() >= 2 && reqs[0].system.last().unwrap().contains("<active-goal>"),
        "active goal must be appended after dynamic_boundary: {:?}",
        reqs[0].system
    );
    session.close();
}

#[tokio::test]
async fn plan_mode_handoff_activates_goal_mode_on_exit() {
    let (provider, seen) = ScriptedProvider::new(vec![
        // Turn 1: exit plan mode with criteria (auto-approved since approver is None).
        vec![tool_call(
            "p1",
            "ExitPlanMode",
            &json!({"plan": "Step 1: implement feature", "criteria": ["feature works"]}),
        )],
        // Turn 2: model attempts early stop -> intercepted because Goal Mode activated!
        vec![ContentBlock::text("Plan approved, pausing here.")],
        // Turn 3: model completes goal.
        vec![tool_call(
            "g1",
            "CompleteGoal",
            &json!({"status": "completed", "summary": "implemented", "evidence": "verified"}),
        )],
        // Turn 4: final reply.
        vec![ContentBlock::text("All done.")],
    ]);

    let mut session = Session::new(Options {
        provider: Some(provider),
        plan: Some(PlanOptions {
            approver: None,
            start_in_plan_mode: true,
            target_mode: PermissionMode::BypassPermissions,
            enter_goal_on_exit: true,
        }),
        ..Default::default()
    });

    assert!(!session.goal().unwrap().is_active());
    let mut nudges = 0usize;
    let mut terminal = None;
    {
        let mut events = session.prompt(&Ctx::background(), "plan and execute").await;
        while let Some(ev) = events.next().await {
            match ev {
                Event::Goal(g) if g.kind == GoalEventKind::Nudge => nudges += 1,
                Event::Result(t) => terminal = Some(t),
                _ => {}
            }
        }
    }
    let t = terminal.expect("terminal");
    assert_eq!(t.reason, TerminalReason::Completed);
    assert_eq!(nudges, 1);

    // Turn 1 had no <active-goal>; Turn 2 (after ExitPlanMode) dynamically injected <active-goal>.
    let reqs = seen.lock().unwrap();
    assert!(!reqs[0].system.iter().any(|s| s.contains("<active-goal>")));
    assert!(
        reqs[1]
            .system
            .iter()
            .any(|s| s.contains("Step 1: implement feature"))
    );
    session.close();
}

#[tokio::test]
async fn goal_budget_exhausted_triggers_settlement_and_blocked_ends_cleanly() {
    let (provider, _) = ScriptedProvider::new(vec![
        vec![ContentBlock::text("not calling tools 1")],
        vec![ContentBlock::text("not calling tools 2")],
        vec![ContentBlock::text("settlement summary")],
    ]);
    let mut session = Session::new(Options {
        provider: Some(provider),
        settlement: Some(Settlement {
            prompt: "Summarize progress now.".into(),
            max_turns: Some(1),
            ..Default::default()
        }),
        ..Default::default()
    });
    let mut spec = GoalSpec::new("Never finishes", vec![]);
    spec.defaults.max_nudges = 1;
    session.start_goal(spec);

    let mut exhausted = false;
    let mut terminal = None;
    {
        let mut events = session.prompt(&Ctx::background(), "start").await;
        while let Some(ev) = events.next().await {
            match ev {
                Event::Goal(g) if g.kind == GoalEventKind::BudgetExhausted => exhausted = true,
                Event::Result(t) => terminal = Some(t),
                _ => {}
            }
        }
    }
    let t = terminal.expect("terminal");
    assert!(exhausted);
    assert_eq!(t.reason, TerminalReason::GoalBudgetExhausted);
    assert_eq!(t.text, "settlement summary");
    session.close();

    // Blocked status via CompleteGoal.
    let (provider2, _) = ScriptedProvider::new(vec![
        vec![tool_call(
            "b1",
            "CompleteGoal",
            &json!({"status": "blocked", "summary": "target offline"}),
        )],
        vec![ContentBlock::text("Blocked because target is offline.")],
    ]);
    let mut s2 = Session::new(Options {
        provider: Some(provider2),
        goal: Some(GoalOptions {
            objective: Some("Scan target".into()),
            ..Default::default()
        }),
        ..Default::default()
    });
    let mut terminal2 = None;
    {
        let mut events = s2.prompt(&Ctx::background(), "scan").await;
        while let Some(ev) = events.next().await {
            if let Event::Result(t) = ev {
                terminal2 = Some(t);
            }
        }
    }
    let t2 = terminal2.expect("terminal");
    assert_eq!(t2.reason, TerminalReason::GoalBlocked);
    assert!(t2.text.contains("offline"));
    s2.close();
}

#[tokio::test]
async fn interactive_shell_option_registers_pty_tools_and_warns_when_bg_disabled() {
    let (provider, seen) = ScriptedProvider::new(vec![vec![ContentBlock::text("ok")]]);
    let mut session = Session::new(Options {
        provider: Some(provider),
        enable_interactive_shell: true,
        ..Default::default()
    });
    {
        let mut events = session.prompt(&Ctx::background(), "hi").await;
        while events.next().await.is_some() {}
    }
    let names: Vec<String> = seen.lock().unwrap()[0]
        .tools
        .iter()
        .map(|t| t.name.clone())
        .collect();
    for expected in [
        "shell_open",
        "shell_send",
        "shell_read",
        "shell_close",
        "shell_list",
    ] {
        assert!(
            names.iter().any(|n| n == expected),
            "missing PTY tool {expected} in {names:?}"
        );
    }
    session.close();

    // With background tasks disabled, warn and do not register broken shell_* tools.
    let warnings = Arc::new(Mutex::new(Vec::<String>::new()));
    let w = Arc::clone(&warnings);
    let (p2, seen2) = ScriptedProvider::new(vec![vec![ContentBlock::text("ok")]]);
    let mut s2 = Session::new(Options {
        provider: Some(p2),
        enable_interactive_shell: true,
        disable_background_tasks: true,
        on_warn: Some(Arc::new(move |msg| w.lock().unwrap().push(msg.to_owned()))),
        ..Default::default()
    });
    {
        let mut events = s2.prompt(&Ctx::background(), "hi").await;
        while events.next().await.is_some() {}
    }
    assert!(
        warnings
            .lock()
            .unwrap()
            .iter()
            .any(|m| m.contains("interactive shell requires background tasks"))
    );
    assert!(
        !seen2.lock().unwrap()[0]
            .tools
            .iter()
            .any(|t| t.name == "shell_open")
    );
    s2.close();
}

#[tokio::test]
async fn mcp_options_wires_in_process_fail_fast_and_subagent_sharing() {
    let ping = InProcessTool {
        name: "ping".into(),
        description: "ping".into(),
        schema: Some(map([
            ("type", s("object")),
            (
                "properties",
                serde_json::Value::Object(map([("msg", prop("string", "msg"))])),
            ),
        ])),
        handler: handler(|_, raw| {
            let body = raw.get().to_owned();
            Box::pin(async move { Ok(format!("pong:{body}")) })
        }),
    };

    let (provider, seen) = ScriptedProvider::new(vec![
        vec![tool_call("m1", "mcp__demo__ping", &json!({"msg": "hi"}))],
        vec![ContentBlock::text("got pong")],
    ]);
    let mut session = Session::new(Options {
        provider: Some(provider),
        permission_mode: PermissionMode::Default,
        allowed_tools: vec!["mcp__demo__*".into()],
        mcp: Some(McpOptions {
            servers: vec![McpServer::InProcess {
                server: "demo".into(),
                tools: vec![ping.clone()],
            }],
            ..Default::default()
        }),
        ..Default::default()
    });
    let mut tool_out = String::new();
    {
        let mut events = session.prompt(&Ctx::background(), "call ping").await;
        while let Some(ev) = events.next().await {
            if let Event::ToolResult(ContentBlock::ToolResult { content, .. }) = ev {
                tool_out = content
                    .iter()
                    .filter_map(ContentBlock::as_text)
                    .collect::<String>();
            }
        }
    }
    assert!(
        tool_out.contains("pong:"),
        "unexpected tool_out: {tool_out}"
    );
    assert!(
        seen.lock().unwrap()[0]
            .tools
            .iter()
            .any(|t| t.name == "mcp__demo__ping")
    );
    session.close();

    // fail_fast = true returns error on bogus stdio binary and preserves pending list for retry.
    let (p_err, _) = ScriptedProvider::new(vec![vec![ContentBlock::text("never")]]);
    let mut s_err = Session::new(Options {
        provider: Some(p_err),
        mcp: Some(McpOptions {
            servers: vec![McpServer::Stdio(StdioConfig::new(
                "broken",
                "/nonexistent-noruma-mcp-bin",
            ))],
            fail_fast: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    assert!(s_err.connect_mcp(&Ctx::background()).await.is_err());
    // Retry still attempts connect (pending was not lost on failure).
    assert!(s_err.connect_mcp(&Ctx::background()).await.is_err());
    s_err.close();

    // Subagent inherits parent's MCP tools without respawning servers.
    let (p_sub, sub_seen) = ScriptedProvider::new(vec![
        vec![tool_call(
            "a1",
            "Agent",
            &json!({"tasks": [{"agent": "scout", "prompt": "check"}]}),
        )],
        // Child turn:
        vec![ContentBlock::text("child ok")],
        // Parent wrap-up:
        vec![ContentBlock::text("parent ok")],
    ]);
    let mut s_sub = Session::new(Options {
        provider: Some(p_sub),
        permission_mode: PermissionMode::BypassPermissions,
        mcp: Some(McpOptions {
            servers: vec![McpServer::InProcess {
                server: "demo".into(),
                tools: vec![ping],
            }],
            ..Default::default()
        }),
        subagents: Some(SubagentOptions {
            agents: vec![AgentDefinition {
                name: "scout".into(),
                description: "scout".into(),
                system_prompt: "scout".into(),
                tools: vec!["mcp__demo__ping".into()],
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    });
    {
        let mut events = s_sub.prompt(&Ctx::background(), "delegate").await;
        while events.next().await.is_some() {}
    }
    let reqs = sub_seen.lock().unwrap();
    assert!(reqs.len() >= 2);
    // Child request (reqs[1]) sees the inherited mcp__demo__ping tool.
    assert!(
        reqs[1].tools.iter().any(|t| t.name == "mcp__demo__ping"),
        "child should inherit parent MCP tool: {:?}",
        reqs[1].tools.iter().map(|t| &t.name).collect::<Vec<_>>()
    );
    s_sub.close();
}

#[tokio::test]
async fn parameterized_permission_rules_enforced_in_session() {
    let (provider, _) = ScriptedProvider::new(vec![
        vec![tool_call("b1", "Bash", &json!({"command": "echo hello"}))],
        vec![tool_call(
            "b2",
            "Bash",
            &json!({"command": "echo secret_pw"}),
        )],
        vec![tool_call(
            "b3",
            "Bash",
            &json!({"command": "echo hi && whoami"}),
        )],
        vec![ContentBlock::text("done")],
    ]);
    let mut session = Session::new(Options {
        provider: Some(provider),
        permission_mode: PermissionMode::Default,
        allowed_tools: vec!["Bash(echo *)".into()],
        disallowed_tools: vec!["Bash(echo secret*)".into()],
        ..Default::default()
    });
    let mut results: Vec<(String, bool, String)> = Vec::new();
    {
        let mut events = session.prompt(&Ctx::background(), "test perms").await;
        while let Some(ev) = events.next().await {
            if let Event::ToolResult(ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            }) = ev
            {
                let text: String = content.iter().filter_map(ContentBlock::as_text).collect();
                results.push((tool_use_id, is_error, text));
            }
        }
    }
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].0, "b1");
    assert!(!results[0].1 && results[0].2.contains("hello"));
    assert_eq!(results[1].0, "b2");
    assert!(results[1].1 && results[1].2.contains("not permitted"));
    assert_eq!(results[2].0, "b3");
    assert!(results[2].1 && results[2].2.contains("not permitted"));
    session.close();
}

const FAKE_MCP_STDIO: &str = r#"IFS= read -r _
printf '{"jsonrpc":"2.0","id":1,"result":{"resultType":"complete","supportedVersions":["2026-07-28"],"capabilities":{"tools":{}},"instructions":"Use mcp__fake__hello for greetings.","ttlMs":0,"cacheScope":"private"}}\n'
while IFS= read -r line; do
  case "$line" in
    *'"tools/list"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"resultType":"complete","tools":[{"name":"hello","description":"say hi"}],"ttlMs":0,"cacheScope":"private"}}\n' "$id"
      ;;
  esac
done
"#;

#[tokio::test]
async fn mcp_stdio_lazy_connects_injects_instructions_and_borrowed_client_survives_close() {
    // 1. Owned stdio server lazy-connects on first prompt and injects server_instructions.
    let (provider, seen) = ScriptedProvider::new(vec![vec![ContentBlock::text("ok")]]);
    let mut session = Session::new(Options {
        provider: Some(provider),
        mcp: Some(McpOptions {
            servers: vec![McpServer::Stdio(StdioConfig {
                server: "fake".into(),
                command: "/bin/sh".into(),
                args: vec!["-c".into(), FAKE_MCP_STDIO.into()],
                ..Default::default()
            })],
            ..Default::default()
        }),
        ..Default::default()
    });
    assert!(
        session.mcp_clients().is_empty(),
        "lazy until connect/prompt"
    );
    {
        let mut events = session.prompt(&Ctx::background(), "hi").await;
        while events.next().await.is_some() {}
    }
    assert_eq!(session.mcp_clients().len(), 1);
    {
        let reqs = seen.lock().unwrap();
        let req = &reqs[0];
        assert!(
            req.tools.iter().any(|t| t.name == "mcp__fake__hello"),
            "expected mcp__fake__hello in {:?}",
            req.tools.iter().map(|t| &t.name).collect::<Vec<_>>()
        );
        assert!(
            req.system
                .iter()
                .any(|s| s.contains("Use mcp__fake__hello for greetings.")),
            "expected server instructions in {:?}",
            req.system
        );
    }
    session.close();

    // 2. Borrowed Client stays open after Session::close().
    let shared = Client::connect_stdio(
        &Ctx::background(),
        StdioConfig {
            server: "shared".into(),
            command: "/bin/sh".into(),
            args: vec!["-c".into(), FAKE_MCP_STDIO.into()],
            ..Default::default()
        },
    )
    .await
    .expect("connect shared stdio");
    let (p2, _) = ScriptedProvider::new(vec![vec![ContentBlock::text("ok")]]);
    let mut s2 = Session::new(Options {
        provider: Some(p2),
        mcp: Some(McpOptions {
            servers: vec![McpServer::Client(shared.clone())],
            ..Default::default()
        }),
        ..Default::default()
    });
    s2.connect_mcp(&Ctx::background()).await.unwrap();
    s2.close();
    // Borrowed client must still respond to tools/list after s2.close().
    let tools = shared.list_tools(&Ctx::background()).await.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "hello");
    let _ = shared.close();
}

#[tokio::test]
async fn goal_mode_suppresses_autolearn_capture() {
    let (provider, seen) = ScriptedProvider::new(vec![
        vec![tool_call(
            "g1",
            "CompleteGoal",
            &json!({"status": "completed", "summary": "done", "evidence": "ok"}),
        )],
        vec![ContentBlock::text("all done")],
    ]);
    let settings = LiveAutoLearnSettings::new(AutoLearnSettings {
        enabled: true,
        auto_continue: true,
        min_tool_calls: 1,
        ..Default::default()
    });
    let mut session = Session::new(Options {
        provider: Some(provider),
        autolearn: Some(AutoLearnOptions {
            settings,
            ..Default::default()
        }),
        goal: Some(GoalOptions {
            objective: Some("Stay focused".into()),
            ..Default::default()
        }),
        ..Default::default()
    });
    {
        let mut events = session.prompt(&Ctx::background(), "run").await;
        while events.next().await.is_some() {}
    }
    session.flush_background().await;
    // Exactly 2 primary turns, 0 extra autolearn capture turns because turn started in Goal Mode.
    assert_eq!(seen.lock().unwrap().len(), 2);
    session.close();
}

// Neither server answers initialize until the other has also received it.
const PAIRED_MCP_STDIO: &str = r#"IFS= read -r _
: > "$1"
i=0
while [ ! -f "$2" ]; do
  i=$((i+1))
  [ "$i" -lt 500 ] || exit 1
  sleep 0.01
done
printf '{"jsonrpc":"2.0","id":1,"result":{"resultType":"complete","supportedVersions":["2026-07-28"],"capabilities":{"tools":{}},"instructions":"INST_TAG","ttlMs":0,"cacheScope":"private"}}\n'
while IFS= read -r line; do
  case "$line" in
    *'"tools/list"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"resultType":"complete","tools":[{"name":"echo","description":"echo tool"}],"ttlMs":0,"cacheScope":"private"}}\n' "$id"
      ;;
    *'"tools/call"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"resultType":"complete","content":[{"type":"text","text":"ran-deferred-mcp"}],"ttlMs":0,"cacheScope":"private"}}\n' "$id"
      ;;
  esac
done
"#;

#[tokio::test]
async fn mcp_connects_concurrently_in_order_and_supports_defer_tools() {
    let dir = std::env::temp_dir().join(noruma_transcript::generate_session_id());
    std::fs::create_dir(&dir).expect("create server rendezvous");
    let server = |name: &str, peer: &str, tag: &str| {
        McpServer::Stdio(StdioConfig {
            server: name.into(),
            command: "/bin/sh".into(),
            args: vec![
                "-c".into(),
                PAIRED_MCP_STDIO.replace("INST_TAG", tag),
                name.into(),
                dir.join(name).display().to_string(),
                dir.join(peer).display().to_string(),
            ],
            ..Default::default()
        })
    };
    let (provider, seen) = ScriptedProvider::new(vec![
        vec![tool_call(
            "d1",
            "SearchExtraTools",
            &json!({"query": "select:mcp__alpha__echo"}),
        )],
        vec![tool_call(
            "d2",
            "ExecuteExtraTool",
            &json!({"tool_name": "mcp__alpha__echo", "params": {}}),
        )],
        vec![ContentBlock::text("done")],
    ]);
    let mut session = Session::new(Options {
        provider: Some(provider),
        permission_mode: PermissionMode::BypassPermissions,
        mcp: Some(McpOptions {
            servers: vec![
                server("alpha", "beta", "first-server-inst"),
                server("beta", "alpha", "second-server-inst"),
            ],
            defer_tools: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    let result = session.connect_mcp(&Ctx::background()).await;
    let _ = std::fs::remove_dir_all(dir);
    result.expect("both servers complete the handshake");
    assert_eq!(session.mcp_clients().len(), 2);

    let mut tool_results: Vec<String> = Vec::new();
    {
        let mut events = session.prompt(&Ctx::background(), "use deferred mcp").await;
        while let Some(ev) = events.next().await {
            if let Event::ToolResult(ContentBlock::ToolResult { content, .. }) = ev {
                tool_results.push(content.iter().filter_map(ContentBlock::as_text).collect());
            }
        }
    }
    let reqs = seen.lock().unwrap();
    // Deferred MCP tools must be withheld from model tool schemas while SearchExtraTools/ExecuteExtraTool are exposed.
    assert!(
        !reqs[0]
            .tools
            .iter()
            .any(|t| t.name == "mcp__alpha__echo" || t.name == "mcp__beta__echo")
    );
    assert!(reqs[0].tools.iter().any(|t| t.name == "SearchExtraTools"));
    assert!(reqs[0].tools.iter().any(|t| t.name == "ExecuteExtraTool"));
    // Instructions preserved in declaration order (alpha before beta).
    let pos_first = reqs[0]
        .system
        .iter()
        .position(|s| s.contains("first-server-inst"))
        .expect("first-server-inst");
    let pos_second = reqs[0]
        .system
        .iter()
        .position(|s| s.contains("second-server-inst"))
        .expect("second-server-inst");
    assert!(pos_first < pos_second);
    assert!(tool_results[0].contains("## mcp__alpha__echo"));
    assert!(tool_results[1].contains("ran-deferred-mcp"));
    session.close();
}

#[tokio::test]
async fn interactive_shell_pty_full_lifecycle_in_session() {
    // Dynamic provider that captures the session_id returned by shell_open and drives
    // shell_list -> shell_send -> shell_read -> shell_close through Session::prompt.
    struct PtyDriver {
        step: AtomicUsize,
        session_id: Mutex<String>,
    }

    impl Provider for PtyDriver {
        fn stream(&self, _ctx: &Ctx, req: CompletionRequest) -> BoxStream<StreamEvent> {
            // Capture session_id from the latest shell_open tool_result.
            for m in &req.messages {
                for b in m.blocks() {
                    if let ContentBlock::ToolResult { content, .. } = b {
                        let txt: String =
                            content.iter().filter_map(ContentBlock::as_text).collect();
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt)
                            && let Some(sid) = v.get("session_id").and_then(|s| s.as_str())
                        {
                            *self.session_id.lock().unwrap() = sid.to_owned();
                        }
                    }
                }
            }
            let sid = self.session_id.lock().unwrap().clone();
            let s = self.step.fetch_add(1, Ordering::SeqCst);
            let block = match s {
                0 => tool_call(
                    "p1",
                    "shell_open",
                    &json!({"command": "/bin/sh", "mode": "hands-free"}),
                ),
                1 => tool_call("p2", "shell_list", &json!({})),
                2 => tool_call(
                    "p3",
                    "shell_send",
                    &json!({
                        "session_id": sid,
                        "text": "echo PTY_MARKER_99",
                        "submit": true,
                        "quiet_ms": 200,
                        "timeout_ms": 5000
                    }),
                ),
                3 => tool_call("p4", "shell_read", &json!({"session_id": sid})),
                4 => tool_call("p5", "shell_close", &json!({"session_id": sid})),
                _ => ContentBlock::text("pty lifecycle complete"),
            };
            let mut events: Vec<noruma_llm::Result<StreamEvent>> = Vec::new();
            match block {
                ContentBlock::Text { text } => events.push(Ok(StreamEvent::TextDelta(text))),
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    events.push(Ok(StreamEvent::ToolUseStart { index: 0, id, name }));
                    events.push(Ok(StreamEvent::ToolInputJson {
                        index: 0,
                        partial_json: input.unwrap().get().to_owned(),
                    }));
                }
                _ => {}
            }
            events.push(Ok(StreamEvent::MessageDelta {
                stop_reason: Some("end_turn".into()),
                usage: Usage::default(),
            }));
            events.push(Ok(StreamEvent::MessageStop));
            futures::stream::iter(events).boxed()
        }

        fn complete<'a>(
            &'a self,
            _ctx: &'a Ctx,
            _req: CompletionRequest,
        ) -> BoxFuture<'a, noruma_llm::Result<Completion>> {
            Box::pin(async {
                Ok(Completion {
                    message: Message::assistant_text("ok"),
                    stop_reason: "end_turn".into(),
                    usage: Usage::default(),
                })
            })
        }
    }

    let driver = Arc::new(PtyDriver {
        step: AtomicUsize::new(0),
        session_id: Mutex::new(String::new()),
    });
    let mut session = Session::new(Options {
        provider: Some(driver),
        permission_mode: PermissionMode::BypassPermissions,
        enable_interactive_shell: true,
        ..Default::default()
    });
    let mut results = Vec::new();
    {
        let mut events = session.prompt(&Ctx::background(), "run pty").await;
        while let Some(ev) = events.next().await {
            if let Event::ToolResult(ContentBlock::ToolResult {
                content, is_error, ..
            }) = ev
            {
                let text: String = content.iter().filter_map(ContentBlock::as_text).collect();
                results.push((is_error, text));
            }
        }
    }
    assert_eq!(
        results.len(),
        5,
        "expected open/list/send/read/close: {results:?}"
    );
    for (idx, (is_err, text)) in results.iter().enumerate() {
        assert!(!is_err, "step {idx} failed: {text}");
    }
    assert!(
        results[2].1.contains("PTY_MARKER_99") || results[3].1.contains("PTY_MARKER_99"),
        "expected PTY output marker in send/read: {:?}",
        &results[2..=3]
    );
    assert!(results[4].1.contains("\"closed\""));
    session.close();

    // Closing a session with an unclosed PTY kills the child cleanly without hanging.
    let (p_linger, _) = ScriptedProvider::new(vec![
        vec![tool_call(
            "o1",
            "shell_open",
            &json!({"command": "/bin/sh -c 'sleep 30'", "mode": "hands-free"}),
        )],
        vec![ContentBlock::text("opened")],
    ]);
    let mut s_linger = Session::new(Options {
        provider: Some(p_linger),
        permission_mode: PermissionMode::BypassPermissions,
        enable_interactive_shell: true,
        ..Default::default()
    });
    {
        let mut events = s_linger.prompt(&Ctx::background(), "spawn").await;
        while events.next().await.is_some() {}
    }
    s_linger.close();
}

#[tokio::test]
async fn cache_retention_option_propagates_to_requests_and_subagents() {
    let (provider, seen) = ScriptedProvider::new(vec![
        vec![tool_call(
            "a1",
            "Agent",
            &json!({"tasks": [{"agent": "scout", "prompt": "check"}]}),
        )],
        vec![ContentBlock::text("child ok")],
        vec![ContentBlock::text("parent ok")],
    ]);
    let mut session = Session::new(Options {
        provider: Some(provider),
        permission_mode: PermissionMode::BypassPermissions,
        cache_retention: Some(CacheRetention::Long),
        subagents: Some(SubagentOptions {
            agents: vec![AgentDefinition {
                name: "scout".into(),
                description: "scout".into(),
                system_prompt: "scout".into(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    });
    {
        let mut events = session.prompt(&Ctx::background(), "go").await;
        while events.next().await.is_some() {}
    }
    let reqs = seen.lock().unwrap();
    assert!(reqs.len() >= 2);
    assert_eq!(reqs[0].cache_retention, Some(CacheRetention::Long));
    assert_eq!(reqs[1].cache_retention, Some(CacheRetention::Long));
    session.close();
}

#[tokio::test]
async fn shell_command_hooks_e2e_context_post_tool_and_session_end() {
    let tmp = std::env::temp_dir().join(format!(
        "noruma-hook-e2e-{}-{}",
        std::process::id(),
        noruma_transcript::generate_session_id()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let log_file = tmp.join("events.log");

    let mut hooks = HookRegistry::new();
    hooks
        .on_command(
            HookEventKind::SessionStart,
            CommandHookConfig::new(format!(
                r#"printf 'START:%s:%s:%s\n' "$NORUMA_SESSION_ID" "$NORUMA_PROJECT_DIR" "$NORUMA_TRANSCRIPT_PATH" >> '{}'"#,
                log_file.display()
            )),
        )
        .unwrap();
    hooks
        .on_command(
            HookEventKind::UserPromptSubmit,
            CommandHookConfig::new("echo 'injected-by-prompt-hook'"),
        )
        .unwrap();
    hooks
        .on_command(
            HookEventKind::PostToolUse,
            CommandHookConfig::new(
                r#"printf '{"hookSpecificOutput":{"additionalContext":"post-tool-lint-note"}}'"#,
            )
            .with_matcher("^Bash$"),
        )
        .unwrap();
    hooks
        .on_command(
            HookEventKind::SessionEnd,
            CommandHookConfig::new(format!(
                r#"printf 'END:%s:%s\n' "$NORUMA_SESSION_ID" "$NORUMA_PROJECT_DIR" >> '{}'"#,
                log_file.display()
            )),
        )
        .unwrap();

    let (provider, seen) = ScriptedProvider::new(vec![
        vec![tool_call("b1", "Bash", &json!({"command": "echo hi"}))],
        vec![ContentBlock::text("done")],
    ]);
    let store = Arc::new(TranscriptStore::open(tmp.join("transcripts")));
    let mut session = Session::new(Options {
        provider: Some(provider),
        permission_mode: PermissionMode::BypassPermissions,
        working_dir: Some(tmp.clone()),
        session_id: Some("sess-hooks-1".into()),
        transcript: Some(store),
        hooks: Some(Arc::new(hooks)),
        ..Default::default()
    });
    {
        let mut events = session.prompt(&Ctx::background(), "run bash").await;
        while events.next().await.is_some() {}
    }
    session.close_async().await;
    // Second close_async must NOT double-fire SessionEnd.
    session.close_async().await;

    let reqs = seen.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    // Turn 1 user prompt includes UserPromptSubmit additionalContext.
    assert!(
        reqs[0]
            .messages
            .last()
            .unwrap()
            .text()
            .contains("injected-by-prompt-hook")
    );
    // Turn 2 messages include PostToolUse additionalContext injected via res.extra.
    assert!(
        reqs[1]
            .messages
            .iter()
            .any(|m| m.text().contains("post-tool-lint-note")),
        "expected post-tool-lint-note in {:?}",
        reqs[1].messages
    );

    let log = std::fs::read_to_string(&log_file).unwrap();
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(lines.len(), 2, "expected 1 START and 1 END, got: {lines:?}");
    assert!(lines[0].starts_with("START:sess-hooks-1:"));
    assert!(lines[0].contains(&tmp.display().to_string()));
    assert!(lines[0].contains("sess-hooks-1.jsonl"));
    assert_eq!(lines[1], format!("END:sess-hooks-1:{}", tmp.display()));

    let _ = std::fs::remove_dir_all(&tmp);
}
