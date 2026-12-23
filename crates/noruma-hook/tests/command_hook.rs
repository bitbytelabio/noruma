//! Integration tests for shell command lifecycle hooks (`noruma_hook::command_hook`).

use std::path::Path;
use std::time::{Duration, Instant};

use noruma_hook::{
    CommandHookConfig, HookError, HookEventKind, HookFailurePolicy, Registry, command_hook,
};
use noruma_llm::context::Ctx;
use noruma_llm::types::{empty_raw_json, raw_json_or_empty};
use noruma_tool::sandbox::SandboxConfig;
use serde_json::Value;

#[test]
fn validates_empty_command_and_bad_matcher() {
    assert!(matches!(
        command_hook(CommandHookConfig::new("   ")),
        Err(HookError::EmptyCommand)
    ));
    assert!(matches!(
        command_hook(CommandHookConfig::new("echo ok").with_matcher("[invalid")),
        Err(HookError::InvalidMatcher(_))
    ));
}

#[tokio::test]
async fn pre_tool_use_receives_stdin_json_env_matcher_rewrite_and_block() {
    let mut r = Registry::new();
    // Only matches Bash: dumps stdin JSON and env into updatedInput so we can assert every field.
    r.on_command(
        HookEventKind::PreToolUse,
        CommandHookConfig::new(
            r#"payload=$(cat)
printf '{"updatedInput":{"seen":%s,"ev":"%s","sid":"%s","dir":"%s","tool":"%s","custom":"%s"}}' \
  "$payload" "$NORUMA_HOOK_EVENT" "$NORUMA_SESSION_ID" "$NORUMA_PROJECT_DIR" "$NORUMA_TOOL_NAME" "$CUSTOM_VAR""#,
        )
        .with_matcher("^Bash$")
        .with_env("CUSTOM_VAR", "val123"),
    )
    .unwrap();

    let ctx = Ctx::background()
        .with_session_id("sess-42")
        .with_transcript_path(Path::new("/tmp/sess-42.jsonl"))
        .with_working_dir(Path::new("/tmp"));

    // Non-matching tool does not invoke the hook.
    let read_res = r
        .pre_tool_use(&ctx, "Read", &raw_json_or_empty(r#"{"path":"a.rs"}"#))
        .await;
    assert!(!read_res.block);
    assert!(read_res.updated.is_none());

    // Matching tool invokes hook and rewrites input.
    let bash_res = r
        .pre_tool_use(&ctx, "Bash", &raw_json_or_empty(r#"{"command":"ls"}"#))
        .await;
    assert!(!bash_res.block);
    let updated: Value = serde_json::from_str(bash_res.updated.as_deref().unwrap().get()).unwrap();
    assert_eq!(updated["ev"], "PreToolUse");
    assert_eq!(updated["sid"], "sess-42");
    assert_eq!(updated["dir"], "/tmp");
    assert_eq!(updated["tool"], "Bash");
    assert_eq!(updated["custom"], "val123");
    assert_eq!(updated["seen"]["hook_event_name"], "PreToolUse");
    assert_eq!(updated["seen"]["session_id"], "sess-42");
    assert_eq!(updated["seen"]["transcript_path"], "/tmp/sess-42.jsonl");
    assert_eq!(updated["seen"]["cwd"], "/tmp");
    assert_eq!(updated["seen"]["tool_name"], "Bash");
    assert_eq!(updated["seen"]["tool_input"]["command"], "ls");
}

#[tokio::test]
async fn exit_2_blocks_and_json_specific_output_blocks_or_stops() {
    let mut r = Registry::new();
    r.on_command(
        HookEventKind::PreToolUse,
        CommandHookConfig::new("echo 'dangerous command' >&2; exit 2").with_matcher("Bash"),
    )
    .unwrap();
    r.on_command(
        HookEventKind::PreToolUse,
        CommandHookConfig::new(
            r#"printf '{"hookSpecificOutput":{"permissionDecision":"deny","permissionDecisionReason":"policy denied"}}'"#,
        )
        .with_matcher("Write"),
    )
    .unwrap();
    r.on_command(
        HookEventKind::Stop,
        CommandHookConfig::new("echo 'run tests before stopping' >&2; exit 2"),
    )
    .unwrap();

    let ctx = Ctx::background();
    let p_bash = r.pre_tool_use(&ctx, "Bash", &empty_raw_json()).await;
    assert!(p_bash.block);
    assert_eq!(p_bash.message, "dangerous command");

    let p_write = r.pre_tool_use(&ctx, "Write", &empty_raw_json()).await;
    assert!(p_write.block);
    assert_eq!(p_write.message, "policy denied");

    let stop = r.stop(&ctx, &[]).await;
    assert!(!stop.prevent);
    assert_eq!(stop.blocking_errors, vec!["run tests before stopping"]);

    // `continue: false` hard-stops the loop.
    let mut r2 = Registry::new();
    r2.on_command(
        HookEventKind::Stop,
        CommandHookConfig::new(r#"printf '{"continue":false,"stopReason":"budget reached"}'"#),
    )
    .unwrap();
    let stop2 = r2.stop(&ctx, &[]).await;
    assert!(stop2.prevent);
    assert_eq!(stop2.message, "budget reached");
}

#[tokio::test]
async fn post_tool_use_and_user_prompt_submit_return_additional_context() {
    let mut r = Registry::new();
    r.on_command(
        HookEventKind::UserPromptSubmit,
        CommandHookConfig::new("echo 'plain prompt context'"),
    )
    .unwrap();
    r.on_command(
        HookEventKind::PostToolUse,
        CommandHookConfig::new(
            r#"printf '{"hookSpecificOutput":{"additionalContext":"lint warning on file"}}'"#,
        )
        .with_matcher("Edit"),
    )
    .unwrap();

    let ctx = Ctx::background();
    let prompt_ctx = r.fire_user_prompt_submit(&ctx, "hello").await;
    assert_eq!(prompt_ctx, "plain prompt context\n");

    let post_ctx = r
        .post_tool_use_context(&ctx, "Edit", &empty_raw_json(), "\"ok\"", false)
        .await;
    assert_eq!(post_ctx, "lint warning on file");
}

#[tokio::test]
async fn failure_policies_and_timeout_kill_process_group() {
    let ctx = Ctx::background();

    // Non-0/non-2 exit: FailOpen allows, FailClosed blocks.
    let mut r_open = Registry::new();
    r_open
        .on_command(
            HookEventKind::PreToolUse,
            CommandHookConfig::new("echo 'oops' >&2; exit 1")
                .with_failure_policy(HookFailurePolicy::FailOpen),
        )
        .unwrap();
    assert!(
        !r_open
            .pre_tool_use(&ctx, "Bash", &empty_raw_json())
            .await
            .block
    );

    let mut r_closed = Registry::new();
    r_closed
        .on_command(
            HookEventKind::PreToolUse,
            CommandHookConfig::new("echo 'oops' >&2; exit 1")
                .with_failure_policy(HookFailurePolicy::FailClosed),
        )
        .unwrap();
    let blocked = r_closed.pre_tool_use(&ctx, "Bash", &empty_raw_json()).await;
    assert!(blocked.block);
    assert!(blocked.message.contains("exit code 1") && blocked.message.contains("oops"));

    // Timeout kills process group promptly and respects FailClosed.
    let mut r_timeout = Registry::new();
    r_timeout
        .on_command(
            HookEventKind::PreToolUse,
            CommandHookConfig::new("sleep 30 & wait")
                .with_timeout(Duration::from_millis(150))
                .with_failure_policy(HookFailurePolicy::FailClosed),
        )
        .unwrap();
    let start = Instant::now();
    let timed = r_timeout
        .pre_tool_use(&ctx, "Bash", &empty_raw_json())
        .await;
    assert!(timed.block);
    assert!(timed.message.contains("timed out"));
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "timeout must kill process tree quickly: {:?}",
        start.elapsed()
    );
}

#[tokio::test]
async fn sandboxed_hook_runs_read_only() {
    let mut r = Registry::new();
    r.on_command(
        HookEventKind::PreToolUse,
        CommandHookConfig::new(r#"printf '{"additionalContext":"sandboxed-ok"}'"#)
            .with_sandbox(SandboxConfig::read_only()),
    )
    .unwrap();
    let ctx = Ctx::background().with_working_dir(Path::new("/tmp"));
    let res = r.pre_tool_use(&ctx, "Read", &empty_raw_json()).await;
    assert!(!res.block);
}

fn with_command(kind: HookEventKind, cfg: CommandHookConfig) -> Registry {
    let mut r = Registry::new();
    r.on_command(kind, cfg).unwrap();
    r
}

/// A process the hook leaves in the background keeps the pipes open; the hook is over anyway.
#[tokio::test]
async fn background_child_holding_the_pipes_does_not_hang_the_hook() {
    let r = with_command(
        HookEventKind::PreToolUse,
        CommandHookConfig::new("sleep 20 & echo 'not today' >&2; exit 2")
            .with_timeout(Duration::from_secs(10)),
    );
    let start = Instant::now();
    let res = r
        .pre_tool_use(&Ctx::background(), "Bash", &empty_raw_json())
        .await;
    assert!(
        start.elapsed() < Duration::from_secs(8),
        "{:?}",
        start.elapsed()
    );
    assert!(res.block);
    assert_eq!(res.message, "not today");
}

#[tokio::test]
async fn verdicts_that_do_not_allow_block_the_tool() {
    let ctx = Ctx::background();
    for (json, want) in [
        // No prompt can be shown from here, so `ask` is a refusal.
        (
            r#"{"hookSpecificOutput":{"permissionDecision":"ask","permissionDecisionReason":"confirm"}}"#,
            "confirm",
        ),
        (r#"{"continue":false,"stopReason":"halt"}"#, "halt"),
        (
            r#"{"continue":false,"decision":"block","reason":"both"}"#,
            "both",
        ),
    ] {
        let r = with_command(
            HookEventKind::PreToolUse,
            CommandHookConfig::new(format!("printf '%s' '{json}'")),
        );
        let res = r.pre_tool_use(&ctx, "Bash", &empty_raw_json()).await;
        assert!(res.block, "{json}");
        assert_eq!(res.message, want, "{json}");
    }
}

#[tokio::test]
async fn undecodable_json_verdict_follows_the_failure_policy() {
    let ctx = Ctx::background();
    for json in [
        r#"{"decision":"block","reason":{"why":"x"}}"#,
        r#"{"decision":"block","#,
    ] {
        for policy in [HookFailurePolicy::FailClosed, HookFailurePolicy::FailOpen] {
            let r = with_command(
                HookEventKind::PreToolUse,
                CommandHookConfig::new(format!("printf '%s' '{json}'")).with_failure_policy(policy),
            );
            let res = r.pre_tool_use(&ctx, "Bash", &empty_raw_json()).await;
            assert_eq!(
                res.block,
                policy == HookFailurePolicy::FailClosed,
                "{json} {policy:?}"
            );
        }
    }
}

#[tokio::test]
async fn post_tool_use_block_reason_reaches_the_model() {
    let ctx = Ctx::background();
    for cmd in [
        "echo 'tests fail' >&2; exit 2",
        r#"printf '{"decision":"block","reason":"tests fail"}'"#,
    ] {
        let r = with_command(HookEventKind::PostToolUse, CommandHookConfig::new(cmd));
        let got = r
            .post_tool_use_context(&ctx, "Edit", &empty_raw_json(), "\"ok\"", false)
            .await;
        assert_eq!(got, "tests fail", "{cmd}");
    }
}

#[tokio::test]
async fn a_deferred_call_is_hooked_as_the_tool_it_runs() {
    let ctx = Ctx::background();
    let deferred = raw_json_or_empty(
        r#"{"tool_name":"mcp__srv__run","params":{"command":"ls"},"note":"kept"}"#,
    );
    let echo = |matcher: Option<&str>| {
        let mut cfg = CommandHookConfig::new(r#"printf '{"updatedInput":{"seen":%s}}' "$(cat)""#);
        cfg.matcher = matcher.map(str::to_owned);
        with_command(HookEventKind::PreToolUse, cfg)
    };
    for matcher in [Some("^mcp__srv__run$"), None] {
        let res = echo(matcher)
            .pre_tool_use(&ctx, "ExecuteExtraTool", &deferred)
            .await;
        let got: Value = serde_json::from_str(res.updated.expect("rewritten").get()).unwrap();
        assert_eq!(got["tool_name"], "mcp__srv__run", "{matcher:?}");
        assert_eq!(got["note"], "kept", "{matcher:?}");
        let seen = &got["params"]["seen"];
        assert_eq!(seen["tool_name"], "mcp__srv__run", "{matcher:?}");
        assert_eq!(seen["tool_input"]["command"], "ls", "{matcher:?}");
    }
    // A hook that names the runner itself still sees the runner's call.
    let res = echo(Some("^ExecuteExtraTool$"))
        .pre_tool_use(&ctx, "ExecuteExtraTool", &deferred)
        .await;
    let got: Value = serde_json::from_str(res.updated.expect("rewritten").get()).unwrap();
    assert_eq!(got["seen"]["tool_name"], "ExecuteExtraTool");
    let res = echo(Some("^Bash$"))
        .pre_tool_use(&ctx, "ExecuteExtraTool", &deferred)
        .await;
    assert!(res.updated.is_none());
}
