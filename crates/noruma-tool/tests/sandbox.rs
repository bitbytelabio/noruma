//! Integration tests for OS-level sandboxing of `Bash` and PTY `shell_open`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use noruma_llm::Ctx;
use noruma_tool::bash::bash_tool;
use noruma_tool::sandbox::{NetworkPolicy, SandboxConfig, SandboxFallback, SandboxMode};
use noruma_tool::shell_tools::{shell_close_tool, shell_open_tool};
use noruma_tool::task::Manager;
use noruma_tool::tool::ToolContext;
use serde_json::json;
use serde_json::value::RawValue;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("noruma-sb-{tag}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

async fn run_bash(cmd: &str, tc: &ToolContext) -> (bool, String) {
    let raw = RawValue::from_string(json!({ "command": cmd }).to_string()).unwrap();
    let res = bash_tool()
        .call(&Ctx::background(), &raw, Some(tc))
        .await
        .expect("bash call");
    (res.is_error, res.flatten())
}

#[tokio::test]
async fn read_only_sandbox_blocks_bash_in_process_apply_patch() {
    let dir = temp_dir("ro-patch");
    let target = dir.join("a.txt");
    fs::write(&target, "one\n").unwrap();
    let tc = ToolContext {
        working_dir: Some(dir.clone()),
        sandbox: Some(SandboxConfig::read_only()),
        ..ToolContext::default()
    };
    let cmd = "apply_patch <<'EOF'\n*** Begin Patch\n*** Update File: a.txt\n-one\n+two\n*** End Patch\nEOF";
    let (is_err, out) = run_bash(cmd, &tc).await;
    assert!(
        is_err,
        "expected read_only sandbox to block apply_patch: {out}"
    );
    assert!(out.contains("read_only sandbox"), "unexpected error: {out}");
    assert_eq!(fs::read_to_string(&target).unwrap(), "one\n");
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn os_sandbox_enforces_workspace_write_deny_read_and_readonly() {
    // Use a dir outside `/tmp` if possible? No, temp_dir is always writable on the host,
    // so create a sibling "outside" directory under `$HOME` or `/var/tmp`? Even simpler:
    // put `outside` under `$HOME/.noruma-sb-test-outside-...` when `$HOME` is writable,
    // because `/tmp` itself is intentionally writable inside the sandbox.
    let Some(home) = dirs::home_dir() else {
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = home.join(format!(".noruma-sb-test-{}-{nanos}", std::process::id()));
    let work = base.join("work");
    let outside = base.join("outside");
    let secret = base.join("secret");
    if fs::create_dir_all(&work).is_err()
        || fs::create_dir_all(&outside).is_err()
        || fs::create_dir_all(&secret).is_err()
    {
        return;
    }
    let secret_file = secret.join("token.txt");
    fs::write(&secret_file, "TOP_SECRET_TOKEN").unwrap();

    let mut cfg = SandboxConfig::workspace_write();
    cfg.deny_read_paths.push(secret.clone());

    let tc = ToolContext {
        working_dir: Some(work.clone()),
        sandbox: Some(cfg.clone()),
        ..ToolContext::default()
    };

    // Probe whether the host allows running the OS sandbox (e.g. macOS cannot nest sandbox-exec
    // inside an already-sandboxed test harness).
    let (probe_err, probe_out) = run_bash("echo ok", &tc).await;
    if probe_err && probe_out.contains("sandbox unavailable (fail-closed)") {
        // Verify WarnAndRunUnsandboxed fallback succeeds when FailClosed blocked.
        let mut warn_tc = tc.clone();
        if let Some(sb) = warn_tc.sandbox.as_mut() {
            sb.fallback = SandboxFallback::WarnAndRunUnsandboxed;
        }
        let (fb_err, fb_out) = run_bash("echo fallback-ok", &warn_tc).await;
        assert!(
            !fb_err && fb_out.contains("fallback-ok"),
            "fallback failed: {fb_out}"
        );
        let _ = fs::remove_dir_all(&base);
        return;
    }
    assert!(
        !probe_err && probe_out.contains("ok"),
        "sandbox echo failed: {probe_out}"
    );

    // 1. Writing inside `working_dir` succeeds.
    let (err, out) = run_bash("echo inside > inside.txt && cat inside.txt", &tc).await;
    assert!(
        !err && out.contains("inside"),
        "write inside workdir failed: {out}"
    );

    // 2. Writing outside `working_dir` fails.
    let outside_file = outside.join("escape.txt");
    let (err, _out) = run_bash(&format!("echo nope > '{}'", outside_file.display()), &tc).await;
    assert!(err, "write outside working_dir should be denied");
    assert!(
        !outside_file.exists(),
        "file outside working_dir must not exist"
    );

    // 3. Reading from `deny_read_paths` fails or yields no secret.
    let (err, out) = run_bash(&format!("cat '{}'", secret_file.display()), &tc).await;
    assert!(
        err || !out.contains("TOP_SECRET_TOKEN"),
        "secret file in deny_read_paths must not be readable: {out}"
    );

    // 4. ReadOnly mode blocks writes even inside `working_dir`.
    let ro_tc = ToolContext {
        working_dir: Some(work.clone()),
        sandbox: Some(SandboxConfig::read_only()),
        ..ToolContext::default()
    };
    let ro_file = work.join("ro_blocked.txt");
    let (err, _out) = run_bash(&format!("echo nope > '{}'", ro_file.display()), &ro_tc).await;
    assert!(
        err,
        "read_only sandbox should block writes inside working_dir"
    );
    assert!(!ro_file.exists(), "read_only file must not be created");

    // 5. PTY `shell_open` also honors `SandboxConfig` when `apply_to_pty = true`.
    let mgr = Arc::new(Manager::new(&format!("sb-pty-{}", std::process::id())).unwrap());
    let pty_tc = ToolContext {
        working_dir: Some(work.clone()),
        tasks: Some(Arc::clone(&mgr)),
        sandbox: Some(SandboxConfig {
            mode: SandboxMode::WorkspaceWrite,
            network: NetworkPolicy::Allow,
            deny_read_paths: vec![secret.clone()],
            ..SandboxConfig::default()
        }),
        ..ToolContext::default()
    };
    let pty_escape = outside.join("pty_escape.txt");
    let open_raw = RawValue::from_string(
        json!({
            "command": format!("sh -c 'echo x > \"{}\"; echo DONE'", pty_escape.display()),
            "mode": "interactive",
            "quiet_ms": 500,
            "startup_grace_ms": 500,
        })
        .to_string(),
    )
    .unwrap();
    let open_res = shell_open_tool()
        .call(&Ctx::background(), &open_raw, Some(&pty_tc))
        .await
        .expect("shell_open");
    assert!(
        !open_res.is_error,
        "shell_open failed: {}",
        open_res.flatten()
    );
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&open_res.flatten())
        && let Some(sid) = v.get("session_id").and_then(|s| s.as_str())
    {
        let close_raw = RawValue::from_string(json!({ "session_id": sid }).to_string()).unwrap();
        let _ = shell_close_tool()
            .call(&Ctx::background(), &close_raw, Some(&pty_tc))
            .await;
    }
    assert!(
        !pty_escape.exists(),
        "PTY session must not write outside working_dir"
    );
    mgr.cleanup();
    let _ = fs::remove_dir_all(&base);
}
