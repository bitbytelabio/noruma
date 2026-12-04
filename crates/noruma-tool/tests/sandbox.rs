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
    let require_sandbox = std::env::var_os("NORUMA_REQUIRE_OS_SANDBOX").is_some();
    let Some(home) = dirs::home_dir() else {
        assert!(!require_sandbox, "home_dir() returned None");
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
        assert!(
            !require_sandbox,
            "failed to create test dirs under {base:?}"
        );
        return;
    }
    let secret_file = secret.join("token.txt");
    fs::write(&secret_file, "TOP_SECRET_TOKEN").unwrap();
    let nested_dir = work.join("secrets");
    let nested_sub = work.join("sub");
    fs::create_dir_all(&nested_dir).unwrap();
    fs::create_dir_all(&nested_sub).unwrap();
    let nested_secret = nested_dir.join("token.txt");
    fs::write(&nested_secret, "NESTED_WORK_SECRET").unwrap();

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
        if std::env::var_os("NORUMA_REQUIRE_OS_SANDBOX").is_some() {
            panic!("NORUMA_REQUIRE_OS_SANDBOX set, but sandbox unavailable: {probe_out}");
        }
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

    // 3b. A `deny_read_paths` entry nested inside `working_dir` stays unreadable while sibling
    // subdirs remain writable.
    let mut nested_cfg = cfg.clone();
    nested_cfg.deny_read_paths.push(nested_dir.clone());
    let nested_tc = ToolContext {
        working_dir: Some(work.clone()),
        sandbox: Some(nested_cfg),
        ..ToolContext::default()
    };
    let (err, out) = run_bash(&format!("cat '{}'", nested_secret.display()), &nested_tc).await;
    assert!(
        err || !out.contains("NESTED_WORK_SECRET"),
        "nested secret inside working_dir must not be readable: {out}"
    );
    let sibling_file = nested_sub.join("ok.txt");
    let (err, out) = run_bash(
        &format!(
            "echo sib > '{}' && cat '{}'",
            sibling_file.display(),
            sibling_file.display()
        ),
        &nested_tc,
    )
    .await;
    assert!(
        !err && out.contains("sib"),
        "sibling dir under working_dir should remain writable: {out}"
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
    let open_flat = open_res.flatten();
    assert!(!open_res.is_error, "shell_open failed: {open_flat}");
    assert!(
        open_flat.contains("DONE"),
        "PTY sandboxed shell did not run to completion: {open_flat}"
    );
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&open_flat)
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

    // 6. NetworkPolicy::Deny blocks outbound TCP (tested against a local listener so no
    // external network is needed).
    match std::net::TcpListener::bind("127.0.0.1:0") {
        Ok(listener) => {
            let port = listener.local_addr().unwrap().port();
            let net_cmd = format!(
                "exec 3<>/dev/tcp/127.0.0.1/{port} 2>/dev/null && echo CONNECTED || echo BLOCKED"
            );
            let (err, out) = run_bash(&net_cmd, &tc).await;
            assert!(
                err || !out.contains("CONNECTED"),
                "NetworkPolicy::Deny must block TCP connect to 127.0.0.1:{port}: {out}"
            );
            // With NetworkPolicy::Allow (redteam preset), TCP connect succeeds.
            let rt_tc = ToolContext {
                working_dir: Some(work.clone()),
                sandbox: Some(SandboxConfig::redteam()),
                ..ToolContext::default()
            };
            let (rt_err, rt_out) = run_bash(&net_cmd, &rt_tc).await;
            assert!(
                !rt_err && rt_out.contains("CONNECTED"),
                "SandboxConfig::redteam must allow TCP connect to 127.0.0.1:{port}: {rt_out}"
            );
            drop(listener);
        }
        Err(e) => {
            assert!(
                !require_sandbox,
                "NORUMA_REQUIRE_OS_SANDBOX set, but TcpListener::bind failed: {e}"
            );
        }
    }

    if require_sandbox {
        eprintln!(
            "OS sandbox full matrix verified (workspace_write, deny_outside, deny_read, nested_deny_read, read_only, pty_sandbox, tcp_deny_vs_redteam)"
        );
    }

    mgr.cleanup();
    let _ = fs::remove_dir_all(&base);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn linux_landlock_rejects_strict_network_fail_closed() {
    use noruma_tool::sandbox::LinuxBackend;

    let dir = temp_dir("ll-strict-net");
    let tc = ToolContext {
        working_dir: Some(dir.clone()),
        sandbox: Some(SandboxConfig {
            linux_backend: LinuxBackend::Landlock,
            network: NetworkPolicy::Deny,
            strict_network: true,
            ..SandboxConfig::workspace_write()
        }),
        ..ToolContext::default()
    };
    let (is_err, out) = run_bash("echo should-not-run", &tc).await;
    assert!(
        is_err,
        "strict_network under Landlock must fail-closed: {out}"
    );
    assert!(
        out.contains("strict_network requires bwrap"),
        "unexpected error: {out}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn linux_explicit_bwrap_backend_enforces_strict_network_or_fails_closed() {
    use noruma_tool::sandbox::LinuxBackend;

    let Some(home) = dirs::home_dir() else {
        return;
    };
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = home.join(format!(".noruma-bwrap-test-{}-{nanos}", std::process::id()));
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
    fs::write(&secret_file, "BWRAP_SECRET").unwrap();

    let tc = ToolContext {
        working_dir: Some(work.clone()),
        sandbox: Some(SandboxConfig {
            linux_backend: LinuxBackend::Bwrap,
            network: NetworkPolicy::Deny,
            strict_network: true,
            deny_read_paths: vec![secret.clone()],
            ..SandboxConfig::workspace_write()
        }),
        ..ToolContext::default()
    };

    let (probe_err, probe_out) = run_bash("echo bwrap-ok", &tc).await;
    if probe_err && probe_out.contains("bwrap is not installed") {
        assert!(
            std::env::var_os("NORUMA_REQUIRE_BWRAP").is_none(),
            "NORUMA_REQUIRE_BWRAP set, but bwrap unavailable: {probe_out}"
        );
        let _ = fs::remove_dir_all(&base);
        return;
    }
    assert!(
        !probe_err && probe_out.contains("bwrap-ok"),
        "explicit bwrap with strict_network failed: {probe_out}"
    );

    // Outside write blocked.
    let escape = outside.join("escape.txt");
    let (err, _) = run_bash(&format!("echo x > '{}'", escape.display()), &tc).await;
    assert!(err && !escape.exists(), "bwrap must block outside write");

    // Denied secret unreadable.
    let (err, out) = run_bash(&format!("cat '{}'", secret_file.display()), &tc).await;
    assert!(
        err || !out.contains("BWRAP_SECRET"),
        "bwrap must mask deny_read_paths: {out}"
    );

    // `--unshare-net` isolates network namespace (cannot reach host loopback listener).
    if let Ok(listener) = std::net::TcpListener::bind("127.0.0.1:0") {
        let port = listener.local_addr().unwrap().port();
        let net_cmd = format!(
            "exec 3<>/dev/tcp/127.0.0.1/{port} 2>/dev/null && echo CONNECTED || echo BLOCKED"
        );
        let (err, out) = run_bash(&net_cmd, &tc).await;
        assert!(
            err || !out.contains("CONNECTED"),
            "bwrap --unshare-net must isolate network: {out}"
        );
        drop(listener);
    }

    if std::env::var_os("NORUMA_REQUIRE_BWRAP").is_some() {
        eprintln!("bwrap explicit strict_network backend verified");
    }
    let _ = fs::remove_dir_all(&base);
}
