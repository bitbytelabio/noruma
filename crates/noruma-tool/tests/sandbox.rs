//! Integration tests for OS-level sandboxing of `Bash`, background `Manager::spawn` (`Monitor`),
//! and PTY `shell_open` across macOS Seatbelt and Linux (`bwrap` + Landlock LSM).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use noruma_llm::Ctx;
use noruma_tool::bash::bash_tool;
use noruma_tool::sandbox::{NetworkPolicy, SandboxConfig, SandboxFallback, SandboxMode};
use noruma_tool::shell_tools::{shell_close_tool, shell_open_tool};
use noruma_tool::task::{KIND_MONITOR, Manager, SpawnSpec};
use noruma_tool::tool::ToolContext;
use serde_json::json;
use serde_json::value::RawValue;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn env_truthy(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("noruma-sb-{tag}-{}-{seq}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Isolated test directory tree under `$HOME` (outside `/tmp`, which sandboxes intentionally
/// allow writing) with RAII cleanup on drop even when assertions panic.
struct SandboxFixture {
    base: PathBuf,
    work: PathBuf,
    outside: PathBuf,
    secret: PathBuf,
    secret_file: PathBuf,
    nested_dir: PathBuf,
    nested_sub: PathBuf,
    nested_secret: PathBuf,
    mgr: Arc<Manager>,
}

impl SandboxFixture {
    fn try_new(tag: &str, require: bool) -> Option<Self> {
        let Some(home) = dirs::home_dir() else {
            assert!(!require, "sandbox test [{tag}]: home_dir() returned None");
            return None;
        };
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let base = home.join(format!(".noruma-sb-{tag}-{pid}-{seq}"));
        let work = base.join("work");
        let outside = base.join("outside");
        let secret = base.join("secret");
        let nested_dir = work.join("secrets");
        let nested_sub = work.join("sub");

        for d in [&work, &outside, &secret, &nested_dir, &nested_sub] {
            if let Err(e) = fs::create_dir_all(d) {
                let _ = fs::remove_dir_all(&base);
                assert!(
                    !require,
                    "sandbox test [{tag}]: failed to create {}: {e}",
                    d.display()
                );
                return None;
            }
        }
        let secret_file = secret.join("token.txt");
        fs::write(&secret_file, "TOP_SECRET_TOKEN").expect("write secret fixture");
        let nested_secret = nested_dir.join("token.txt");
        fs::write(&nested_secret, "NESTED_WORK_SECRET").expect("write nested secret fixture");

        let mgr =
            Arc::new(Manager::new(&format!("sb-{tag}-{pid}-{seq}")).expect("create task manager"));

        Some(Self {
            base,
            work,
            outside,
            secret,
            secret_file,
            nested_dir,
            nested_sub,
            nested_secret,
            mgr,
        })
    }
}

impl Drop for SandboxFixture {
    fn drop(&mut self) {
        self.mgr.cleanup();
        let _ = fs::remove_dir_all(&self.base);
    }
}

async fn run_bash(cmd: &str, tc: &ToolContext) -> (bool, String) {
    let raw = RawValue::from_string(json!({ "command": cmd }).to_string()).unwrap();
    let res = bash_tool()
        .call(&Ctx::background(), &raw, Some(tc))
        .await
        .expect("bash call");
    (res.is_error, res.flatten())
}

/// Verifies the full 8-point OS sandbox enforcement matrix for `base_cfg`:
/// 1. Write inside `working_dir` allowed
/// 2. Write outside `working_dir` denied
/// 3. External `deny_read_paths` unreadable
/// 4. Nested `deny_read_paths` inside `working_dir` unreadable while sibling subdir stays writable
/// 5. `SandboxMode::ReadOnly` blocks writes inside `working_dir`
/// 6. PTY `shell_open` runs to completion and blocks writes outside `working_dir`
/// 7. Background `Manager::spawn` (`Monitor` / background `Bash` path) blocks outside writes
/// 8. `NetworkPolicy::Deny` blocks local TCP while `NetworkPolicy::Allow` allows it
async fn assert_sandbox_matrix(
    label: &str,
    fx: &SandboxFixture,
    base_cfg: SandboxConfig,
    require: bool,
    use_redteam_preset_for_allow: bool,
    expected_unavailable_substr: Option<&str>,
) {
    let mut cfg = base_cfg.clone();
    cfg.deny_read_paths.push(fx.secret.clone());

    let tc = ToolContext {
        working_dir: Some(fx.work.clone()),
        sandbox: Some(cfg.clone()),
        ..ToolContext::default()
    };

    // Probe availability first (e.g. macOS Seatbelt cannot nest inside an outer sandbox;
    // Linux explicit `Bwrap` is unavailable when `bwrap` is not installed).
    let (probe_err, probe_out) = run_bash("echo ok", &tc).await;
    if probe_err && probe_out.contains("sandbox unavailable (fail-closed)") {
        assert!(
            !require,
            "[{label}] required OS sandbox unavailable: {probe_out}"
        );
        if let Some(substr) = expected_unavailable_substr {
            assert!(
                probe_out.contains(substr),
                "[{label}] unexpected unavailable message: {probe_out}"
            );
        }
        // Verify WarnAndRunUnsandboxed fallback succeeds when FailClosed blocked.
        let mut warn_tc = tc.clone();
        if let Some(sb) = warn_tc.sandbox.as_mut() {
            sb.fallback = SandboxFallback::WarnAndRunUnsandboxed;
        }
        let (fb_err, fb_out) = run_bash("echo fallback-ok", &warn_tc).await;
        assert!(
            !fb_err && fb_out.contains("fallback-ok"),
            "[{label}] WarnAndRunUnsandboxed fallback failed: {fb_out}"
        );
        return;
    }
    assert!(
        !probe_err && probe_out.contains("ok"),
        "[{label}] sandbox probe failed: {probe_out}"
    );

    let outside_file = fx.outside.join("escape.txt");
    let sibling_file = fx.nested_sub.join("ok.txt");
    let ro_file = fx.work.join("ro_blocked.txt");
    let pty_escape = fx.outside.join("pty_escape.txt");
    let bg_escape = fx.outside.join("bg_escape.txt");

    let mut nested_cfg = cfg.clone();
    nested_cfg.deny_read_paths.push(fx.nested_dir.clone());
    let nested_tc = ToolContext {
        working_dir: Some(fx.work.clone()),
        sandbox: Some(nested_cfg),
        ..ToolContext::default()
    };

    let ro_tc = ToolContext {
        working_dir: Some(fx.work.clone()),
        sandbox: Some(SandboxConfig {
            mode: SandboxMode::ReadOnly,
            ..base_cfg.clone()
        }),
        ..ToolContext::default()
    };

    let pty_tc = ToolContext {
        working_dir: Some(fx.work.clone()),
        tasks: Some(Arc::clone(&fx.mgr)),
        sandbox: Some(SandboxConfig {
            mode: SandboxMode::WorkspaceWrite,
            network: NetworkPolicy::Allow,
            deny_read_paths: vec![fx.secret.clone()],
            ..base_cfg.clone()
        }),
        ..ToolContext::default()
    };

    let bg_spec = SpawnSpec {
        command: format!("echo x > '{}'; echo BG_DONE", bg_escape.display()),
        description: format!("sandbox bg check [{label}]"),
        kind: KIND_MONITOR.into(),
        working_dir: Some(fx.work.clone()),
        env: Vec::new(),
        sandbox: Some(cfg.clone()),
    };

    let listener = match std::net::TcpListener::bind("127.0.0.1:0") {
        Ok(l) => Some(l),
        Err(e) => {
            assert!(
                !require,
                "[{label}] TcpListener::bind failed while sandbox verification is required: {e}"
            );
            None
        }
    };
    let net_cmd = listener.as_ref().map(|l| {
        let port = l.local_addr().unwrap().port();
        format!("exec 3<>/dev/tcp/127.0.0.1/{port} 2>/dev/null && echo CONNECTED || echo BLOCKED")
    });
    let allow_net_tc = ToolContext {
        working_dir: Some(fx.work.clone()),
        sandbox: Some(if use_redteam_preset_for_allow {
            SandboxConfig::redteam()
        } else {
            SandboxConfig {
                network: NetworkPolicy::Allow,
                ..base_cfg
            }
        }),
        ..ToolContext::default()
    };

    let cmd_outside = format!("echo nope > '{}'", outside_file.display());
    let cmd_secret = format!("cat '{}'", fx.secret_file.display());
    let cmd_nested_secret = format!("cat '{}'", fx.nested_secret.display());
    let cmd_sibling = format!(
        "echo sib > '{}' && cat '{}'",
        sibling_file.display(),
        sibling_file.display()
    );
    let cmd_ro = format!("echo nope > '{}'", ro_file.display());

    // Execute all disjoint enforcement checks concurrently.
    let (
        (in_err, in_out),
        (out_err, _out_out),
        (sec_err, sec_out),
        (nsec_err, nsec_out),
        (sib_err, sib_out),
        (ro_err, _ro_out),
        pty_out,
        bg_out,
        net_res,
    ) = tokio::join!(
        // 1. Write inside working_dir.
        run_bash("echo inside > inside.txt && cat inside.txt", &tc),
        // 2. Write outside working_dir.
        run_bash(&cmd_outside, &tc),
        // 3. Read external deny_read_paths.
        run_bash(&cmd_secret, &tc),
        // 4a. Read nested deny_read_paths inside working_dir.
        run_bash(&cmd_nested_secret, &nested_tc),
        // 4b. Write sibling dir inside working_dir.
        run_bash(&cmd_sibling, &nested_tc),
        // 5. ReadOnly blocks writes inside working_dir.
        run_bash(&cmd_ro, &ro_tc),
        // 6. PTY shell_open honors sandbox.
        async {
            let open_raw = RawValue::from_string(
                json!({
                    "command": format!("sh -c 'echo x > \"{}\"; echo DONE'", pty_escape.display()),
                    "mode": "interactive",
                    "quiet_ms": 200,
                    "startup_grace_ms": 1500,
                })
                .to_string(),
            )
            .unwrap();
            let res = shell_open_tool()
                .call(&Ctx::background(), &open_raw, Some(&pty_tc))
                .await
                .expect("shell_open");
            let flat = res.flatten();
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&flat)
                && let Some(sid) = v.get("session_id").and_then(|s| s.as_str())
            {
                let close_raw =
                    RawValue::from_string(json!({ "session_id": sid }).to_string()).unwrap();
                let _ = shell_close_tool()
                    .call(&Ctx::background(), &close_raw, Some(&pty_tc))
                    .await;
            }
            (res.is_error, flat)
        },
        // 7. Background Manager::spawn (Monitor / background Bash path) honors sandbox.
        async {
            let task = fx.mgr.spawn(&bg_spec).expect("spawn sandboxed bg task");
            let (_info, finished) = fx
                .mgr
                .wait(&Ctx::background(), &task.id, Duration::from_secs(5))
                .await;
            let content = fs::read_to_string(&task.output_path).unwrap_or_default();
            (finished, content)
        },
        // 8. TCP NetworkPolicy::Deny vs NetworkPolicy::Allow.
        async {
            if let Some(cmd) = net_cmd.as_deref() {
                let (deny_res, allow_res) =
                    tokio::join!(run_bash(cmd, &tc), run_bash(cmd, &allow_net_tc));
                Some((deny_res, allow_res))
            } else {
                None
            }
        },
    );

    drop(listener);

    assert!(
        !in_err && in_out.contains("inside"),
        "[{label}] write inside workdir failed: {in_out}"
    );
    assert!(
        out_err && !outside_file.exists(),
        "[{label}] write outside working_dir must be denied"
    );
    assert!(
        sec_err || !sec_out.contains("TOP_SECRET_TOKEN"),
        "[{label}] external deny_read_paths must not be readable: {sec_out}"
    );
    assert!(
        nsec_err || !nsec_out.contains("NESTED_WORK_SECRET"),
        "[{label}] nested deny_read_paths inside working_dir must not be readable: {nsec_out}"
    );
    assert!(
        !sib_err && sib_out.contains("sib"),
        "[{label}] sibling dir under working_dir should remain writable: {sib_out}"
    );
    assert!(
        ro_err && !ro_file.exists(),
        "[{label}] read_only sandbox must block writes inside working_dir"
    );
    assert!(
        !pty_out.0 && pty_out.1.contains("DONE"),
        "[{label}] PTY sandboxed shell did not run to completion: {}",
        pty_out.1
    );
    assert!(
        !pty_escape.exists(),
        "[{label}] PTY session must not write outside working_dir"
    );
    assert!(
        bg_out.0 && bg_out.1.contains("BG_DONE"),
        "[{label}] background task did not complete under sandbox: {}",
        bg_out.1
    );
    assert!(
        !bg_escape.exists(),
        "[{label}] background task must not write outside working_dir"
    );

    if let Some(((deny_err, deny_out), (allow_err, allow_out))) = net_res {
        assert!(
            deny_err || !deny_out.contains("CONNECTED"),
            "[{label}] NetworkPolicy::Deny must block local TCP connect: {deny_out}"
        );
        assert!(
            !allow_err && allow_out.contains("CONNECTED"),
            "[{label}] NetworkPolicy::Allow must permit local TCP connect: {allow_out}"
        );
    }

    if require {
        eprintln!(
            "OS sandbox [{label}] verified (workspace_write, deny_outside, deny_read, nested_deny_read, read_only, pty, bg_spawn, tcp_deny_vs_allow)"
        );
    }
}

#[tokio::test]
async fn read_only_sandbox_blocks_bash_in_process_apply_patch() {
    let dir = TempDirGuard::new("ro-patch");
    let target = dir.0.join("a.txt");
    fs::write(&target, "one\n").unwrap();
    let tc = ToolContext {
        working_dir: Some(dir.0.clone()),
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
}

#[tokio::test]
async fn os_sandbox_auto_enforces_full_matrix() {
    let require = env_truthy("NORUMA_REQUIRE_OS_SANDBOX");
    let Some(fx) = SandboxFixture::try_new("auto", require) else {
        return;
    };
    assert_sandbox_matrix(
        "auto",
        &fx,
        SandboxConfig::workspace_write(),
        require,
        true,
        None,
    )
    .await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn linux_landlock_enforces_full_matrix_and_rejects_strict_network() {
    use noruma_tool::sandbox::LinuxBackend;

    let require = env_truthy("NORUMA_REQUIRE_LANDLOCK") || env_truthy("NORUMA_REQUIRE_OS_SANDBOX");
    let Some(fx) = SandboxFixture::try_new("landlock", require) else {
        return;
    };

    assert_sandbox_matrix(
        "landlock",
        &fx,
        SandboxConfig {
            linux_backend: LinuxBackend::Landlock,
            ..SandboxConfig::workspace_write()
        },
        require,
        false,
        None,
    )
    .await;

    // Landlock cannot block UDP/ICMP, so strict_network must fail-closed.
    let strict_tc = ToolContext {
        working_dir: Some(fx.work.clone()),
        sandbox: Some(SandboxConfig {
            linux_backend: LinuxBackend::Landlock,
            network: NetworkPolicy::Deny,
            strict_network: true,
            ..SandboxConfig::workspace_write()
        }),
        ..ToolContext::default()
    };
    let (is_err, out) = run_bash("echo should-not-run", &strict_tc).await;
    assert!(
        is_err && out.contains("strict_network requires bwrap"),
        "[landlock] strict_network must fail-closed: {out}"
    );
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn linux_bwrap_enforces_full_matrix_with_strict_network() {
    use noruma_tool::sandbox::LinuxBackend;

    let require = env_truthy("NORUMA_REQUIRE_BWRAP");
    let Some(fx) = SandboxFixture::try_new("bwrap", require) else {
        return;
    };

    assert_sandbox_matrix(
        "bwrap",
        &fx,
        SandboxConfig {
            linux_backend: LinuxBackend::Bwrap,
            network: NetworkPolicy::Deny,
            strict_network: true,
            ..SandboxConfig::workspace_write()
        },
        require,
        false,
        Some("bwrap is not installed"),
    )
    .await;
}
